// nvcc -O3 -arch=sm_75 -DCONTEGGI=2 -o identificazione_B5_warp modulo_B/B5_identificazione.cu
// float: nvcc -O3 -arch=sm_75 -DCONTEGGI=2 -DUSE_FLOAT -o identificazione_B5_warp_float modulo_B/B5_identificazione.cu
// (Makefile: identificazione_B5_{host,atomic,warp,blocco}[_float])
// B5: come B3 (un thread per serie, trasposta sulla GPU, memoria pinned, grid-stride uniforme) con i conteggi di registra()
// in quattro varianti, scelte con -DCONTEGGI:
//   0 = host:   come B3, copia D->H di out e d_hat (circa 3.7 MB in double con M = 10^4) e registra() sull'host, cronometrato;
//   1 = atomic: atomicAdd in memoria globale, un atomic per contatore e per serie;
//   2 = warp:   warp aggregation (__match_any_sync, __ballot_sync, __popc; cooperative groups per err_somma), un atomic
//               per gruppo di lane con la stessa chiave;
//   3 = blocco: block aggregation, istogramma in shared memory per blocco, poi un atomic per cella non nulla del blocco.
// Nelle varianti 1-3 si copiano H->D i meta (p, d, phi veri, 48 B per serie) e D->H solo gli Accumulatori (circa 3 KB).
// Teoria e confronto: docs/06_identificazione.md (conteggi sulla GPU).
// Tappe di identificazione e stima di Box-Jenkins su molte serie corte.
// Per ogni serie, sulla GPU:
//   1. test ADF (adf.h)               -> d_hat: quante differenze servono per rendere la serie stazionaria;
//   2. identifica (identificazione.h) -> autocovarianze, Durbin-Levinson, scelta di p con AIC e BIC,
//                                        coefficienti di Yule-Walker dell'ordine scelto.
//   3. conteggi (varianti 1-3): confronto con il modello vero (meta): p_hat == p? errore sui coefficienti phi.
// Sull'host, dopo le ripetizioni (fuori dal tempo misurato):
//   4. validazione contro identifica in double sulla CPU (validazione_gpu.h) e confronto degli Accumulatori della GPU
//      con quelli di registra() sull'host (conteggi identici, err_somma entro TOL_ERR: l'ordine delle somme atomiche cambia).
// Solo d stimato (d_hat): il calcolo con il d vero e' una variante da misurare (docs/06_identificazione.md, §12.1).
// Uso: ./identificazione_B5_warp [M]   (M serie da elaborare, predefinito 10 000; replica in memoria se M > 10 000)
// Va lanciato da prove_progetto/; le cartelle risultati_tempi/ e conteggi_p/ devono esistere.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include "../comuni/generazione_serie.h"
#include "../comuni/adf.h"
#include "../comuni/salvataggio_tempi.h"
#include "../comuni/identificazione.h"
#include "../comuni/cuda_check.h"
#include "../comuni/validazione_gpu.h"    // tipo real (double, o float con -DUSE_FLOAT) e validazione contro la CPU
#include "../comuni/trasposta_gpu.h"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

#define M_FILE 10000        // serie per file su disco
#define CRIT (-2.86)        // valore critico asintotico al 5% del test ADF (con costante)
#define NCSV 20             // serie per n salvate per il confronto con R
#define LIMITE_BYTE (2048UL * 1024 * 1024)    // 2 GiB per buffer: RAM di WSL (7 GB) e GPU (4 GB)
#define NumThPerBlock 256
#define TOL 1e-9            // tolleranza su gamma (relativa a gamma0), PACF e phi in double (FMA: ultime cifre diverse)
#define TOL_ERR 1e-9        // tolleranza relativa su err_somma (somme atomiche in ordine diverso dall'host)

// variante dei conteggi: 0 = host (registra), 1 = atomicAdd globali, 2 = warp aggregation, 3 = block aggregation
#ifndef CONTEGGI
#define CONTEGGI 1          // se non si passa -DCONTEGGI=...
#endif
#if CONTEGGI < 0 || CONTEGGI > 3
#error "CONTEGGI deve essere 0, 1, 2 o 3"
#endif
// suffisso nei nomi dei file e delle righe dei tempi: le varianti non si sovrascrivono
#if   CONTEGGI == 0
#define SUF_CONTEGGI "_host"
#elif CONTEGGI == 1
#define SUF_CONTEGGI "_atomic"
#elif CONTEGGI == 2
#define SUF_CONTEGGI "_warp"
#else
#define SUF_CONTEGGI "_blocco"
#endif

// Come registra() di identificazione.h, con atomicAdd (atomicAdd su double: compute capability >= 6.0)
__device__ void registra_atomic(Accumulatori *a, const Identifica<real> *id, int du, const Meta *mt) {
    if (id->N < 0) { 
        atomicAdd(&a->costanti,1); return; 
    }
    const int p_hat[NCRIT] = {id->p_aic, id->p_bic};
    const real  *phi[NCRIT]   = {id->phi_aic, id->phi_bic};
    for (int c = 0; c < NCRIT; c++) {
        const int cl = IDX_C(du, c, mt->p, mt->d);
        atomicAdd(&a->conteggi[cl * NPHAT + p_hat[c]],1);
        if (p_hat[c] == mt->p && mt->p >= 1) {
            double e = 0;
            for (int j = 1; j <= mt->p; j++) 
                e += fabs((double)phi[c][j] - mt->phi[j - 1]);  // mt->phi[0] = phi_1
            atomicAdd(&a->corrette[cl],1);
            atomicAdd(&a->err_somma[cl], e / mt->p);
        }
    }
}

// Warp aggregation: chiamata da TUTTI i 32 lane del warp (grid-stride uniforme nel kernel, nessun if attorno), quindi
// le primitive usano la maschera piena. Per ogni contatore:
//   - chiave = indice del contatore, -1 se il lane non ha niente da contare (nessuna serie, d_hat escluso, ...);
//   - __match_any_sync: maschera dei lane con la mia stessa chiave;
//   - leader = lane piu' basso del gruppo (__ffs(maschera) - 1): fa UN atomicAdd con __popc(maschera) = lane del gruppo.
// Contatori singoli (dhat_esclusi, costanti): __ballot_sync (maschera dei lane con la condizione vera) + __popc, atomic del lane 0.
// err_somma e' una somma di double: si somma nel gruppo con cooperative groups (labeled_partition + reduce sul warp intero).
#define TUTTI 0xffffffffu
__device__ void registra_warp(Accumulatori *a, bool analizzata, bool esclusa, const Identifica<real> *id, int du,
                              const Meta *mt) {
    const int lane = threadIdx.x % 32;

    int k = __popc(__ballot_sync(TUTTI, esclusa));                 // d_hat = -1 o 2, si contano i bit a 1 deti thread attivi con valore non nullo del predicato
    if (lane == 0 && k > 0) atomicAdd(&a->dhat_esclusi, k);
    const bool costante = analizzata && id->N < 0;
    k = __popc(__ballot_sync(TUTTI, costante));                    // gamma0 <= 0
    if (lane == 0 && k > 0) atomicAdd(&a->costanti, k);

    const bool conta = analizzata && id->N >= 0;
    const int p_hat[NCRIT] = {id->p_aic, id->p_bic};
    const real *phi[NCRIT] = {id->phi_aic, id->phi_bic};
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(cg::this_thread_block());
    for (int c = 0; c < NCRIT; c++) {                              // stesso numero di giri in tutti i lane
        const int cl = IDX_C(du, c, mt->p, mt->d);

        // conteggi[classe][p_hat]
        const int chiave = conta ? cl * NPHAT + p_hat[c] : -1;
        const unsigned gruppo = __match_any_sync(TUTTI, chiave);
        if (chiave >= 0 && lane == __ffs(gruppo) - 1) atomicAdd(&a->conteggi[chiave], __popc(gruppo));

        // corrette ed err_somma: solo se p_hat == p vero (p >= 1)
        const bool giusto = conta && p_hat[c] == mt->p && mt->p >= 1;
        double e = 0;
        if (giusto) {
            for (int j = 1; j <= mt->p; j++) e += fabs((double)phi[c][j] - mt->phi[j - 1]);   // mt->phi[0] = phi_1
            e /= mt->p;
        }
        const int chiave_c = giusto ? cl : -1;
        cg::coalesced_group gc = cg::labeled_partition(warp, chiave_c);   // come __match_any_sync, ma come gruppo
        const double tot = cg::reduce(gc, e, cg::plus<double>());        // somma degli errori del gruppo
        if (chiave_c >= 0 && gc.thread_rank() == 0) {
            atomicAdd(&a->corrette[chiave_c], (int)gc.size());
            atomicAdd(&a->err_somma[chiave_c], tot);
        }
    }
}

// Ogni thread analizza una serie: ADF -> d_hat -> identifica -> conteggi sugli accumulatori globali (variante CONTEGGI).
// Grid-stride UNIFORME: si scorre per base di blocco (base uguale in tutto il blocco), cosi' tutti i lane di un warp fanno
// lo stesso numero di giri e arrivano insieme alle primitive di warp; i lane senza serie (i >= m) partecipano con
// "niente da contare".
// __launch_bounds__(NumThPerBlock, 2): al massimo 128 registri per thread, cosi' restano 2 blocchi per SM come B3
// (senza, la variante warp sale a 133 registri e scende a 1 blocco per SM: kernel fino all'11% piu' lento; nessuno spill)
__global__ void __launch_bounds__(NumThPerBlock, 2) kernel_identificazione(const real *dati, int m, int n, int *d_hat, Identifica<real> *out,
                                       const Meta *meta, Accumulatori *acc) {
#if CONTEGGI == 3
    // block aggregation: un istogramma per blocco in shared memory (circa 2.7 KB), riversato in globale alla fine
    __shared__ Accumulatori acc_sh;
    // 1. AZZERAMENTO cooperativo: i thread del blocco si dividono le celle
    for(int j=threadIdx.x; j<NCLASSI_C * NPHAT; j += blockDim.x){
        acc_sh.conteggi[j] = 0;
    }
    for(int j=threadIdx.x; j<NCLASSI_C; j += blockDim.x){
        acc_sh.corrette[j] = 0;
        acc_sh.err_somma[j] = 0;
    }
    if(threadIdx.x == 0){
        acc_sh.dhat_esclusi = 0;  acc_sh.costanti = 0;
    }
    __syncthreads();                             // nessuno conta prima che l'azzeramento sia finito
#endif
    for (int base = blockIdx.x * blockDim.x; base < m; base += blockDim.x * gridDim.x) {
        const int i = base + threadIdx.x;
        const bool attiva = (i < m);
        int dh = -1;
        Identifica<real> id;
        id.N = -1; id.p_aic = id.p_bic = -1;
#if CONTEGGI != 0
        Meta mt = {};                                    // copia locale (vuota per i lane senza serie)
#endif
        if (attiva) {
            const real *xi = &dati[i];                   // layout [t][serie]
            dh = scelta_d(adf_tau_trasp(xi, n, m), CRIT);
            d_hat[i] = dh;
#if CONTEGGI != 0
            mt = meta[i];
#endif
            if (dh == 0 || dh == 1) {
                id = identifica(xi, n, dh, m);           // passo m: accessi coalesced
                out[i] = id;                             // serve solo alla validazione (copiata fuori dal tempo)
            } else {                                     // d_hat escluso (-1 o 2), come nel seriale
                out[i].N = -1;
                out[i].p_aic = out[i].p_bic = -1;
            }
        }
#if CONTEGGI != 0
        const bool analizzata = attiva && (dh == 0 || dh == 1);
        const bool esclusa    = attiva && !(dh == 0 || dh == 1);
#endif
#if CONTEGGI == 1
        if (analizzata) registra_atomic(acc, &id, 0, &mt);
        if (esclusa)    atomicAdd(&acc->dhat_esclusi, 1);
#elif CONTEGGI == 2
        registra_warp(acc, analizzata, esclusa, &id, 0, &mt);   // tutti i lane, fuori dagli if
#elif CONTEGGI == 3
        // 2. conteggi con atomics in SHARED (stessa funzione della variante 1: atomicAdd vale anche per la shared)
        if (analizzata) registra_atomic(&acc_sh, &id, 0, &mt);
        if (esclusa)    atomicAdd(&acc_sh.dhat_esclusi, 1);
#endif
    }
#if CONTEGGI == 3
    __syncthreads();                             // tutti i thread del blocco hanno finito di contare
    // 3. RIVERSAMENTO nell'accumulatore globale: un atomic per cella NON NULLA del blocco (non per serie)
    for(int j=threadIdx.x; j<NCLASSI_C * NPHAT; j += blockDim.x){
        if(acc_sh.conteggi[j] != 0){
            atomicAdd(&acc->conteggi[j], acc_sh.conteggi[j]);
        }
    }
    for(int j=threadIdx.x; j<NCLASSI_C; j += blockDim.x){
        if(acc_sh.corrette[j] != 0){
            atomicAdd(&acc->corrette[j],  acc_sh.corrette[j]);
            atomicAdd(&acc->err_somma[j], acc_sh.err_somma[j]);
        }
    }
    if(threadIdx.x == 0){
        if(acc_sh.dhat_esclusi != 0) atomicAdd(&acc->dhat_esclusi, acc_sh.dhat_esclusi);
        if(acc_sh.costanti != 0)      atomicAdd(&acc->costanti, acc_sh.costanti);
    }
#endif
}

// Confronto degli accumulatori della GPU con quelli dell'host: 0 se uguali (conteggi identici, err_somma entro TOL_ERR)
static int confronta_acc(const Accumulatori *g, const Accumulatori *c) {
    int diversi = (g->dhat_esclusi != c->dhat_esclusi) + (g->costanti != c->costanti);
    for (int k = 0; k < NCLASSI_C * NPHAT; k++) diversi += (g->conteggi[k] != c->conteggi[k]);
    for (int k = 0; k < NCLASSI_C; k++) {
        diversi += (g->corrette[k] != c->corrette[k]);
        if (fabs(g->err_somma[k] - c->err_somma[k]) > TOL_ERR * fmax(1.0, fabs(c->err_somma[k]))) diversi++;
    }
    return diversi;
}

int main(int argc, char **argv) {
    const int m = (argc > 1) ? atoi(argv[1]) : M_FILE;        // serie da elaborare (con replica se > M_FILE)
    if (m <= 0) { fprintf(stderr, "Richiesto valore maggiore di zero per M. Rilevato %s\n", argv[1]); return 1; }

    const int lunghezze[7] = {128, 256, 512, 1024, 2048, 4096, 8192};

    // eventi in sequenza sullo stesso stream: ogni parte e' la differenza fra due eventi consecutivi
    cudaEvent_t e_tot0, e_h2d, e_trasp, e_ker, e_tot1;
    HANDLE_ERROR(cudaEventCreate(&e_tot0));
    HANDLE_ERROR(cudaEventCreate(&e_h2d));
    HANDLE_ERROR(cudaEventCreate(&e_trasp));
    HANDLE_ERROR(cudaEventCreate(&e_ker));
    HANDLE_ERROR(cudaEventCreate(&e_tot1));

    // warm-up: crea il contesto CUDA prima di qualunque misura (la prima chiamata CUDA costa decine di ms)
    HANDLE_ERROR(cudaFree(0));

    // accumulatori sull'host: acc_gpu = copiati dalla GPU (pinned), acc_cpu = registra() sull'host per il confronto
    Accumulatori *acc_gpu, *acc_cpu = (Accumulatori *)malloc(sizeof(Accumulatori));
    if (!acc_cpu) { fprintf(stderr, "allocazione fallita (accumulatori)\n"); return 1; }
    HANDLE_ERROR(cudaHostAlloc((void**)&acc_gpu, sizeof(Accumulatori), cudaHostAllocDefault));

    // i CSV si riscrivono a ogni lancio (contengono tutte le lunghezze)
    char file_tabella[128], file_errore[128], file_ident[128], file_tempi[128], file_val[128];
    snprintf(file_tabella, sizeof file_tabella, "conteggi_p/tabella_p_B5" SUFFISSO_TIPO SUF_CONTEGGI "_M%d.csv", m);
    snprintf(file_errore,  sizeof file_errore,  "conteggi_p/errore_phi_B5" SUFFISSO_TIPO SUF_CONTEGGI "_M%d.csv", m);
    snprintf(file_ident,   sizeof file_ident,   "conteggi_p/identificazione_B5" SUFFISSO_TIPO SUF_CONTEGGI "_M%d.csv", m);
    snprintf(file_val,     sizeof file_val,     "conteggi_p/validazione_B5" SUFFISSO_TIPO SUF_CONTEGGI "_M%d.csv", m);
    snprintf(file_tempi,   sizeof file_tempi,   "risultati_tempi/B5_identificazione" SUFFISSO_TIPO SUF_CONTEGGI "_M%d.csv", m);
    remove(file_tabella); remove(file_errore); remove(file_ident); remove(file_val); remove(file_tempi);

    int num_sm, blocchi_per_sm;
    HANDLE_ERROR(cudaDeviceGetAttribute(&num_sm, cudaDevAttrMultiProcessorCount, 0));
    HANDLE_ERROR(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocchi_per_sm, kernel_identificazione, NumThPerBlock, 0));
    // occupancy del kernel di identificazione (non dipende da n): blocchi da NumThPerBlock thread attivi insieme su un SM
    const int blocchi_max = num_sm * blocchi_per_sm;
    printf("kernel identificazione: %d SM x %d blocchi attivi per SM = al massimo %d blocchi da %d thread\n",
           num_sm, blocchi_per_sm, blocchi_max, NumThPerBlock);

    int errori = 0;
    for (int k = 0; k < 7; k++) {
        if ((size_t)m * lunghezze[k] * sizeof(real) > LIMITE_BYTE) {
            printf("n = %d saltata: %d serie occupano %.1f GB (limite %.1f GB)\n", lunghezze[k], m,
                   (double)m * lunghezze[k] * sizeof(real) / 1e9, LIMITE_BYTE / 1e9);
            continue;
        }

        // lettura dei dati (memoria paginabile; si copiano in memoria pinned piu' sotto)
        char fd[128], fm[128];
        snprintf(fd, sizeof fd, "dataset_serie_generate/ar_M%d_n%d.bin",  M_FILE, lunghezze[k]);
        snprintf(fm, sizeof fm, "dataset_serie_generate/ar_M%d_n%d.meta", M_FILE, lunghezze[k]);
        Header h;
        double *dati_file = lettura_file(fd, &h);
        Meta   *meta = lettura_meta(fm, h.m);
        const int m_file = (int)h.m, n = (int)h.n;
        RifIdentifica *ref = riferimento_identifica(dati_file, m_file, n, CRIT);  // in double sulla CPU, prima di convertire
        real *dati = converti_reale(dati_file, (size_t)m_file * n);              // nel tipo della GPU (in double nessuna copia)
        dati = (real *)replica(dati, (size_t)n * sizeof(real), m_file, m);
        meta = (Meta *)replica(meta, sizeof(Meta), m_file, m);

        const size_t byte_dati = (size_t)m * n * sizeof(real);
        const size_t byte_out  = (size_t)m * sizeof(Identifica<real>);
        const size_t byte_dhat = (size_t)m * sizeof(int);
        const size_t byte_meta = (size_t)m * sizeof(Meta);

        // sulla GPU servono due buffer di dati (file + trasposta), i meta, i risultati e gli accumulatori
        size_t libera, totale;
        HANDLE_ERROR(cudaMemGetInfo(&libera, &totale));
        const size_t serve = 2 * byte_dati + byte_meta + byte_out + byte_dhat + sizeof(Accumulatori);
        if (serve > libera * 0.9) {                               // margine del 10%
            printf("n = %d saltata: servono %.2f GB sulla GPU, liberi %.2f GB\n", n, serve / 1e9, libera / 1e9);
            free(dati); free(meta); free(ref);                    // ancora in memoria paginabile
            continue;
        }

        // memoria host PINNED: dati e meta (copiati dai buffer paginabili) e risultati. Costo misurato una volta per n
        real *dati_pin; Meta *meta_pin; Identifica<real> *out; int *d_hat;
        const double t_alloc0 = now_sec();
        HANDLE_ERROR(cudaHostAlloc((void**)&dati_pin, byte_dati, cudaHostAllocDefault));
        HANDLE_ERROR(cudaHostAlloc((void**)&meta_pin, byte_meta, cudaHostAllocDefault));
        HANDLE_ERROR(cudaHostAlloc((void**)&out, byte_out, cudaHostAllocDefault));
        HANDLE_ERROR(cudaHostAlloc((void**)&d_hat, byte_dhat, cudaHostAllocDefault));
        memcpy(dati_pin, dati, byte_dati);
        memcpy(meta_pin, meta, byte_meta);
        const double t_alloc1 = now_sec();
        free(dati); free(meta);
        dati = dati_pin; meta = meta_pin;

        // allocazione su device (una volta per n, fuori dal tempo misurato)
        real *dati_dev, *dati_trasp; Meta *meta_dev; Identifica<real> *out_dev; int *d_hat_dev; Accumulatori *acc_dev;
        HANDLE_ERROR(cudaMalloc((void**)&dati_dev, byte_dati));      // layout del file [serie][t]
        HANDLE_ERROR(cudaMalloc((void**)&dati_trasp, byte_dati));    // dopo la trasposta [t][serie]
        HANDLE_ERROR(cudaMalloc((void**)&meta_dev, byte_meta));
        HANDLE_ERROR(cudaMalloc((void**)&out_dev, byte_out));
        HANDLE_ERROR(cudaMalloc((void**)&d_hat_dev, byte_dhat));
        HANDLE_ERROR(cudaMalloc((void**)&acc_dev, sizeof(Accumulatori)));

        const int num_blocks = min((m + NumThPerBlock - 1) / NumThPerBlock, blocchi_max);
        dim3 gridSize(min((n + TILE_DIM - 1) / TILE_DIM, GX), min((m + TILE_DIM - 1) / TILE_DIM, GY));   // mai piu' blocchi che tile
        dim3 blockSize(TILE_DIM, BLOCK_ROWS);     // 256 thread
        const int blocchi_trasp = gridSize.x * gridSize.y;
        salva_tempo_cuda(file_tempi, "B5" SUFFISSO_TIPO SUF_CONTEGGI "_alloc_pinned", m, n, 0, 0, 0, t_alloc1 - t_alloc0);   // una volta per n, rep = 0

        for (int rep = 0; rep < REP; rep++) {     // la ripetizione 0 si scarta in analisi (cache e TLB freddi)
            // CONTEGGI 1-3: e_tot0 | H->D dati e meta, azzeramento acc | e_h2d | trasposta | e_trasp | kernel | e_ker | D->H acc | e_tot1
            // CONTEGGI 0:   e_tot0 | H->D dati | e_h2d | trasposta | e_trasp | kernel | e_ker | D->H out e d_hat | e_tot1 | registra host
            HANDLE_ERROR(cudaEventRecord(e_tot0));
            HANDLE_ERROR(cudaMemcpy(dati_dev, dati, byte_dati, cudaMemcpyHostToDevice));
#if CONTEGGI != 0
            HANDLE_ERROR(cudaMemcpy(meta_dev, meta, byte_meta, cudaMemcpyHostToDevice));
            HANDLE_ERROR(cudaMemset(acc_dev, 0, sizeof(Accumulatori)));   // gli atomics sommano: si riparte da zero
#endif
            HANDLE_ERROR(cudaEventRecord(e_h2d));

            trasposta_loop<<<gridSize, blockSize>>>(dati_dev, dati_trasp, m, n);
            checkCUDAError("lancio di trasposta_loop");
            HANDLE_ERROR(cudaEventRecord(e_trasp));

            kernel_identificazione<<<num_blocks, NumThPerBlock>>>(dati_trasp, m, n, d_hat_dev, out_dev, meta_dev, acc_dev);
            checkCUDAError("lancio kernel identificazione");
            HANDLE_ERROR(cudaEventRecord(e_ker));

#if CONTEGGI == 0
            // device -> host: risultati di tutte le serie, poi registra() sull'host (cronometrato con l'orologio a muro)
            HANDLE_ERROR(cudaMemcpy(out, out_dev, byte_out, cudaMemcpyDeviceToHost));
            HANDLE_ERROR(cudaMemcpy(d_hat, d_hat_dev, byte_dhat, cudaMemcpyDeviceToHost));
            HANDLE_ERROR(cudaEventRecord(e_tot1));
            HANDLE_ERROR(cudaEventSynchronize(e_tot1));
            const double t_reg0 = now_sec();
            memset(acc_gpu, 0, sizeof *acc_gpu);
            for (int i = 0; i < m; i++) {
                if (d_hat[i] == 0 || d_hat[i] == 1) registra(acc_gpu, &out[i], 0, &meta[i]);
                else                                acc_gpu->dhat_esclusi++;
            }
            const double t_reg = now_sec() - t_reg0;
#else
            // device -> host: solo gli accumulatori (out e d_hat servono alla validazione: copiati dopo, fuori dal tempo)
            HANDLE_ERROR(cudaMemcpy(acc_gpu, acc_dev, sizeof(Accumulatori), cudaMemcpyDeviceToHost));
            HANDLE_ERROR(cudaEventRecord(e_tot1));
            HANDLE_ERROR(cudaEventSynchronize(e_tot1));
            const double t_reg = 0;               // i conteggi sono gia' nel kernel
#endif

            // elapsed restituisce millisecondi, il CSV vuole secondi
            salva_tempo_cuda(file_tempi, "B5" SUFFISSO_TIPO SUF_CONTEGGI "_h2d",    m, n, 0, 0, rep, elapsed(e_tot0, e_h2d) / 1e3);
            salva_tempo_cuda(file_tempi, "B5" SUFFISSO_TIPO SUF_CONTEGGI "_trasp",  m, n, TILE_DIM * BLOCK_ROWS, blocchi_trasp, rep, elapsed(e_h2d, e_trasp) / 1e3);
            salva_tempo_cuda(file_tempi, "B5" SUFFISSO_TIPO SUF_CONTEGGI "_kernel", m, n, NumThPerBlock, num_blocks, rep, elapsed(e_trasp, e_ker) / 1e3);
            salva_tempo_cuda(file_tempi, "B5" SUFFISSO_TIPO SUF_CONTEGGI "_d2h",    m, n, 0, 0, rep, elapsed(e_ker, e_tot1) / 1e3);
#if CONTEGGI == 0
            salva_tempo_cuda(file_tempi, "B5" SUFFISSO_TIPO SUF_CONTEGGI "_registra", m, n, 0, 0, rep, t_reg);
#endif
            // totale = fino agli accumulatori pronti sull'host (per la variante 0 comprende registra sull'host)
            salva_tempo_cuda(file_tempi, "B5" SUFFISSO_TIPO SUF_CONTEGGI "_totale", m, n, NumThPerBlock, num_blocks, rep, elapsed(e_tot0, e_tot1) / 1e3 + t_reg);
        }

        // fuori dal tempo: risultati per serie dell'ultima ripetizione, per la validazione e il CSV per R
        HANDLE_ERROR(cudaMemcpy(out, out_dev, byte_out, cudaMemcpyDeviceToHost));
        HANDLE_ERROR(cudaMemcpy(d_hat, d_hat_dev, byte_dhat, cudaMemcpyDeviceToHost));

        // registra() sull'host sugli stessi risultati: riferimento per gli accumulatori della GPU; prime serie per R
        memset(acc_cpu, 0, sizeof *acc_cpu);
        RigaCsv<real> csv[NCSV];
        int ncsv = 0;
        for (int i = 0; i < m; i++) {
            const bool ok = (d_hat[i] == 0 || d_hat[i] == 1);
            if (ok) registra(acc_cpu, &out[i], 0, &meta[i]);
            else    acc_cpu->dhat_esclusi++;
            if (i < NCSV && ok)
                csv[ncsv++] = (RigaCsv<real>){i, meta[i].p, meta[i].d, d_hat[i], out[i]};
        }
        const int acc_diversi = confronta_acc(acc_gpu, acc_cpu);

        // validazione: d_hat, p_hat e coefficienti della GPU contro identifica in double sulla CPU
        // in double: d_hat e p_hat identici, errori entro TOL; in float si riporta quanto cambia, senza fallire
        ValidazioneId v = valida_identifica(d_hat, out, m, ref, m_file);
        printf("n = %4d: d_hat diversi %d, p_aic diversi %d, p_bic diversi %d, errore max gamma %.1e, PACF %.1e, phi %.1e, "
               "accumulatori GPU/host diversi %d\n",
               n, v.dhat_diversi, v.p_aic_diversi, v.p_bic_diversi, v.err_gamma, v.err_pacf, v.err_phi, acc_diversi);
        scrivi_validazione_id(file_val, n, m, v);
        if (acc_diversi) errori++;                // in double e in float: stessi out, quindi stessi conteggi
#ifndef USE_FLOAT
        if (v.dhat_diversi || v.p_aic_diversi || v.p_bic_diversi || v.err_gamma > TOL || v.err_pacf > TOL || v.err_phi > TOL)
            errori++;
#endif

        scrivi_tabella_p(acc_gpu, n, file_tabella);   // tabelle dagli accumulatori della GPU
        scrivi_errore_phi(acc_gpu, n, file_errore);
        scrivi_identificazione(csv, ncsv, n, file_ident);

        // liberazione della memoria
        HANDLE_ERROR(cudaFree(dati_dev));
        HANDLE_ERROR(cudaFree(dati_trasp));
        HANDLE_ERROR(cudaFree(meta_dev));
        HANDLE_ERROR(cudaFree(out_dev));
        HANDLE_ERROR(cudaFree(d_hat_dev));
        HANDLE_ERROR(cudaFree(acc_dev));
        HANDLE_ERROR(cudaFreeHost(dati));
        HANDLE_ERROR(cudaFreeHost(meta));
        HANDLE_ERROR(cudaFreeHost(out));
        HANDLE_ERROR(cudaFreeHost(d_hat));
        free(ref);
    }

    HANDLE_ERROR(cudaEventDestroy(e_tot0)); HANDLE_ERROR(cudaEventDestroy(e_h2d)); HANDLE_ERROR(cudaEventDestroy(e_trasp));
    HANDLE_ERROR(cudaEventDestroy(e_ker));  HANDLE_ERROR(cudaEventDestroy(e_tot1));

    HANDLE_ERROR(cudaFreeHost(acc_gpu));
    free(acc_cpu);
    if (errori) { fprintf(stderr, "VALIDAZIONE FALLITA per %d lunghezze\n", errori); return 1; }
    return 0;
}
