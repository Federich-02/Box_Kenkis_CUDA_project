// nvcc -O3 -arch=sm_75 -o identificazione_B7 modulo_B/B7_identificazione.cu
// float: aggiungere -DUSE_FLOAT; con gli stream di B6 al posto del grafo (confronto): -DGRAFO=0; altri stream: -DNSTREAM=...
// B7: come B6 (blocchi di B serie su NSTREAM stream, conteggi con gli atomics), ma una ripetizione intera (azzeramento degli
// accumulatori, tutti i blocchi, copia degli accumulatori) e' un CUDA Graph, lanciato con una sola chiamata.
//   - iterazioni(): le operazioni di una ripetizione, sottomesse agli stream. Con GRAFO=0 si chiama a ogni ripetizione (= B6);
//     con GRAFO=1 si chiama una volta per n durante la cattura (registrata, non eseguita);
//   - la cattura parte su stream[0]: gli altri stream entrano con un evento (fork) e si ricollegano alla fine (join);
//   - nel grafo puntatori e dimensioni sono fissi, quindi se ne costruisce uno per ogni n.
// Tempi: _totale (fino agli accumulatori sommati sull'host), _lancio (solo la sottomissione da parte dell'host), _cattura (cattura
// + istanza, una volta per n, rep = 0). La passata di validazione (rep == REP, non cronometrata) usa sempre gli stream e copia
// anche out e d_hat: confronto con identifica in double sulla CPU e accumulatori contro registra(). Viene dopo il grafo, quindi
// gli accumulatori calcolati dal grafo si confrontano con quelli della validazione.
// Uso: ./identificazione_B7 [M] [B]   M = serie da elaborare (predefinito 10 000)
//      B = serie per blocco (predefinito B_PREDEFINITO, divisore di 10 000; si dimezza per gli n in cui i buffer non stanno sulla GPU)
// Va lanciato da prove_progetto/; le cartelle risultati_tempi/ e conteggi_p/ devono esistere.
// Uscite con _graph o _stream e _S{NSTREAM}_M{M}_B{B} nel nome.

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

#define M_FILE 10000        // serie per file su disco
#define CRIT (-2.86)        // valore critico asintotico al 5% del test ADF (con costante)
#define NCSV 20             // serie per n salvate per il confronto con R
#define NumThPerBlock 256
#define TOL 1e-9            // tolleranza su gamma (relativa a gamma0), PACF e phi in double (FMA: ultime cifre diverse)
#define TOL_ERR 1e-9        // tolleranza relativa su err_somma (somme atomiche in ordine diverso dall'host)

#ifndef NSTREAM
#define NSTREAM 3           // stream che si alternano sui blocchi di serie (-DNSTREAM=1 per il riferimento)
#endif
#define B_PREDEFINITO 2500  // serie per blocco se non si passa il secondo argomento (deve dividere M_FILE)
#ifndef GRAFO
#define GRAFO 1            // 1 = CUDA Graph, 0 = stream come B6 (-DGRAFO=0)
#endif
#if GRAFO == 1
#define SUF_CONTEGGI "_atomic_graph"
#else
#define SUF_CONTEGGI "_atomic_stream"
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

__global__ void  kernel_identificazione(const real *dati, int m, int n, int *d_hat, Identifica<real> *out,
                                       const Meta *meta, Accumulatori *acc) {

    for (int base = blockIdx.x * blockDim.x; base < m; base += blockDim.x * gridDim.x) {
        const int i = base + threadIdx.x;
        const bool attiva = (i < m);
        int dh = -1;
        Identifica<real> id;
        id.N = -1; id.p_aic = id.p_bic = -1;
        Meta mt = {};                                    // copia locale (vuota per i lane senza serie)
        if (attiva) {
            const real *xi = &dati[i];                   // layout [t][serie]
            dh = scelta_d(adf_tau_trasp(xi, n, m), CRIT);
            d_hat[i] = dh;
            mt = meta[i];
            if (dh == 0 || dh == 1) {
                id = identifica(xi, n, dh, m);           // passo m: accessi coalesced
                out[i] = id;                             // serve solo alla validazione (copiata fuori dal tempo)
            } else {                                     // d_hat escluso (-1 o 2), come nel seriale
                out[i].N = -1;
                out[i].p_aic = out[i].p_bic = -1;
            }
        }

        const bool analizzata = attiva && (dh == 0 || dh == 1);
        const bool esclusa    = attiva && !(dh == 0 || dh == 1);

        if (analizzata) registra_atomic(acc, &id, 0, &mt);
        if (esclusa)    atomicAdd(&acc->dhat_esclusi, 1);
    }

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

// somma l'accumulatore di uno stream in quello totale (sull'host)
static void somma_acc(Accumulatori *tot, const Accumulatori *a) {
    for (int k = 0; k < NCLASSI_C * NPHAT; k++) tot->conteggi[k] += a->conteggi[k];
    for (int k = 0; k < NCLASSI_C; k++) { tot->corrette[k] += a->corrette[k]; tot->err_somma[k] += a->err_somma[k]; }
    tot->dhat_esclusi += a->dhat_esclusi;
    tot->costanti     += a->costanti;
}

static void iterazioni(Accumulatori *acc_dev[],Accumulatori *acc_str,int n_blocchi, int B_eff, int m, int m_file, cudaStream_t stream[], dim3 gridSize, dim3 blockSize,
                                int num_blocks, bool valida, Meta *meta_dev[], real *dati_trasp[], real *dati_dev[], real *dati, int *d_hat_dev[], 
                                Identifica<real> *out_dev[], int n, Meta *meta, int *d_hat, Identifica<real> *out){
    for(int s=0; s<NSTREAM; s++)
        HANDLE_ERROR(cudaMemsetAsync(acc_dev[s], 0, sizeof(Accumulatori), stream[s]));   // gli atomics sommano: si riparte da zero

        for(int b = 0; b < n_blocchi; b++){
            const int s  = b % NSTREAM;
            const int s0 = b * B_eff;                                // prima serie del blocco
            const int nb = min(B_eff, m - s0);                       // serie del blocco (l'ultimo puo' essere corto)
            const int sf = s0 % m_file;      // serie del file da cui parte il blocco
            HANDLE_ERROR(cudaMemcpyAsync(dati_dev[s], dati + (size_t)sf * n, (size_t)nb * n * sizeof(real), cudaMemcpyHostToDevice, stream[s]));
            HANDLE_ERROR(cudaMemcpyAsync(meta_dev[s], meta + sf, (size_t)nb * sizeof(Meta), cudaMemcpyHostToDevice, stream[s]));
            
            trasposta_loop<<<gridSize, blockSize, 0, stream[s]>>>(dati_dev[s], dati_trasp[s], nb, n);
            checkCUDAError("lancio trasposta identificazione tramite stream");
            kernel_identificazione<<<num_blocks, NumThPerBlock, 0, stream[s]>>>(dati_trasp[s], nb, n, d_hat_dev[s], out_dev[s], meta_dev[s], acc_dev[s]);
            checkCUDAError("lancio kernel identificazione tramite stream");
            if (valida) { // risultati per serie solo nella passata di validazione
                HANDLE_ERROR(cudaMemcpyAsync(out + s0,   out_dev[s],   (size_t)nb * sizeof(Identifica<real>), cudaMemcpyDeviceToHost, stream[s]));
                HANDLE_ERROR(cudaMemcpyAsync(d_hat + s0, d_hat_dev[s], (size_t)nb * sizeof(int), cudaMemcpyDeviceToHost, stream[s]));
            }
        }
        for (int s = 0; s < NSTREAM; s++)
            HANDLE_ERROR(cudaMemcpyAsync(&acc_str[s], acc_dev[s], sizeof(Accumulatori), cudaMemcpyDeviceToHost, stream[s]));
}

int main(int argc, char **argv) {
    const int m = (argc > 1) ? atoi(argv[1]) : M_FILE;        // serie da elaborare 
    if (m <= 0) { fprintf(stderr, "Richiesto valore maggiore di zero per M. Rilevato %s\n", argv[1]); return 1; }
    // serie per blocco richieste. Deve dividere M_FILE: cosi' un blocco non scavalca mai la fine del file e le sue serie
    // sono contigue nel buffer del file (serie globale s -> serie s % M_FILE del file). Per ogni n puo' essere ridotto
    // (dimezzato) se i buffer dei NSTREAM stream non stanno sulla GPU: vedi B_eff nel ciclo su n.
    const int B_rich = (argc > 2) ? atoi(argv[2]) : B_PREDEFINITO;
    if (B_rich <= 0 || M_FILE % B_rich != 0) {
        fprintf(stderr, "Serie per blocco = %d non valido: deve essere > 0 e dividere %d (es. 625, 1250, 2500, 5000, 10000)\n",
                B_rich, M_FILE);
        return 1;
    }

    const int lunghezze[7] = {128, 256, 512, 1024, 2048, 4096, 8192};

    // stream
    cudaStream_t stream[NSTREAM]; 
    cudaEvent_t ev_inizio, ev_fine[NSTREAM];
    cudaGraph_t grafo = NULL;
    cudaGraphExec_t grafo_exec = NULL;
    (void)grafo;                                              // non usato con GRAFO=0
    // warm-up: crea il contesto CUDA prima di qualunque misura (la prima chiamata CUDA costa decine di ms)
    HANDLE_ERROR(cudaFree(0));

    // accumulatori sull'host: acc_gpu = copiati dalla GPU (pinned), acc_cpu = registra() sull'host per il confronto
    Accumulatori *acc_gpu, *acc_cpu = (Accumulatori *)malloc(sizeof(Accumulatori));
    Accumulatori *acc_rep = (Accumulatori *)malloc(sizeof(Accumulatori));   // ultima ripetizione misurata (grafo o stream)
    if (!acc_cpu || !acc_rep) { fprintf(stderr, "allocazione fallita (accumulatori)\n"); return 1; }
    HANDLE_ERROR(cudaHostAlloc((void**)&acc_gpu, sizeof(Accumulatori), cudaHostAllocDefault));

    // i CSV si riscrivono a ogni lancio (contengono tutte le lunghezze)
    char file_tabella[128], file_errore[128], file_ident[128], file_tempi[128], file_val[128];
    snprintf(file_tabella, sizeof file_tabella, "conteggi_p/tabella_p_B7" SUFFISSO_TIPO SUF_CONTEGGI "_S%d_M%d_B%d.csv", NSTREAM, m, B_rich);
    snprintf(file_errore,  sizeof file_errore,  "conteggi_p/errore_phi_B7" SUFFISSO_TIPO SUF_CONTEGGI "_S%d_M%d_B%d.csv", NSTREAM, m, B_rich);
    snprintf(file_ident,   sizeof file_ident,   "conteggi_p/identificazione_B7" SUFFISSO_TIPO SUF_CONTEGGI "_S%d_M%d_B%d.csv", NSTREAM, m, B_rich);
    snprintf(file_val,     sizeof file_val,     "conteggi_p/validazione_B7" SUFFISSO_TIPO SUF_CONTEGGI "_S%d_M%d_B%d.csv", NSTREAM, m, B_rich);
    snprintf(file_tempi,   sizeof file_tempi,   "risultati_tempi/B7_identificazione" SUFFISSO_TIPO SUF_CONTEGGI "_S%d_M%d_B%d.csv", NSTREAM, m, B_rich);
    remove(file_tabella); remove(file_errore); remove(file_ident); remove(file_val); remove(file_tempi);

    int num_sm, blocchi_per_sm;
    HANDLE_ERROR(cudaDeviceGetAttribute(&num_sm, cudaDevAttrMultiProcessorCount, 0));
    HANDLE_ERROR(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocchi_per_sm, kernel_identificazione, NumThPerBlock, 0));
    // occupancy del kernel di identificazione (non dipende da n): blocchi da NumThPerBlock thread attivi insieme su un SM
    const int blocchi_max = num_sm * blocchi_per_sm;
    printf("kernel identificazione: %d SM x %d blocchi attivi per SM = al massimo %d blocchi da %d thread\n",
           num_sm, blocchi_per_sm, blocchi_max, NumThPerBlock);

    int errori = 0;

    for(int s=0; s<NSTREAM; s++){
        //creazione degli stream
        HANDLE_ERROR(cudaStreamCreateWithFlags(&stream[s], cudaStreamNonBlocking));
        HANDLE_ERROR(cudaEventCreate(&ev_fine[s]));
    }
    HANDLE_ERROR(cudaEventCreate(&ev_inizio));

    Accumulatori *acc_str;   // uno per stream, sull'host
    HANDLE_ERROR(cudaHostAlloc((void**)&acc_str, NSTREAM * sizeof(Accumulatori), cudaHostAllocDefault));


    for (int k = 0; k < 7; k++) {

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

        // ---- dimensione dei blocchi per questo n ----
        // Memoria GPU di UNO stream per un blocco di b serie: dati [serie][t] + trasposta [t][serie] + meta + risultati
        // (out e d_hat, per la validazione) + il suo accumulatore. NON dipende da M: M serve solo a contare i blocchi.
        size_t libera, totale;
        HANDLE_ERROR(cudaMemGetInfo(&libera, &totale));
        const size_t byte_serie = 2 * (size_t)n * sizeof(real) + sizeof(Meta) + sizeof(Identifica<real>) + sizeof(int);
        int B_eff = min(B_rich, m);                               // con M piccolo basta un blocco solo (o pochi)
        while (NSTREAM * ((size_t)B_eff * byte_serie + sizeof(Accumulatori)) > libera * 0.9 && B_eff % 2 == 0)
            B_eff /= 2;                                           // B_rich divide M_FILE, quindi anche B_rich / 2^k (se intero)
        const size_t byte_blocco = (size_t)B_eff * n * sizeof(real);   // dati di un blocco (un buffer di uno stream)
        const int n_blocchi = (m + B_eff - 1) / B_eff;            // l'ultimo puo' essere parziale: nb = min(B_eff, m - s0)
        if (NSTREAM * ((size_t)B_eff * byte_serie + sizeof(Accumulatori)) > libera * 0.9) {
            printf("n = %d saltata: anche con %d serie per blocco i %d stream non stanno sulla GPU (liberi %.2f GB)\n",
                   n, B_eff, NSTREAM, libera / 1e9);
            free(dati); free(meta); free(ref);
            continue;
        }
        printf("n = %4d: %d serie per blocco (%.1f MB di dati per blocco), %d blocchi su %d stream%s\n", n, B_eff,
               byte_blocco / 1e6, n_blocchi, NSTREAM, B_eff < min(B_rich, m) ? " (ridotto per la memoria della GPU)" : "");

        const size_t byte_dati = (size_t)m_file * n * sizeof(real);
        const size_t byte_out  = (size_t)m * sizeof(Identifica<real>);
        const size_t byte_dhat = (size_t)m * sizeof(int);
        const size_t byte_meta = (size_t)m_file * sizeof(Meta);
        size_t byte_meta_stream = (size_t)B_eff * sizeof(Meta);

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
        real *dati_dev[NSTREAM], *dati_trasp[NSTREAM]; Meta *meta_dev[NSTREAM]; Identifica<real> *out_dev[NSTREAM]; int *d_hat_dev[NSTREAM]; Accumulatori *acc_dev[NSTREAM];

        //per ogni stream s
        for(int s=0; s<NSTREAM; s++){
            //allocazione device
            HANDLE_ERROR(cudaMalloc((void**)&dati_dev[s], byte_blocco));      // layout del file [serie][t]
            HANDLE_ERROR(cudaMalloc((void**)&dati_trasp[s], byte_blocco));    // dopo la trasposta [t][serie]
            HANDLE_ERROR(cudaMalloc((void**)&meta_dev[s], byte_meta_stream));
            HANDLE_ERROR(cudaMalloc((void**)&out_dev[s], (size_t)B_eff * sizeof(Identifica<real>)));
            HANDLE_ERROR(cudaMalloc((void**)&d_hat_dev[s], (size_t)B_eff * sizeof(int)));
            HANDLE_ERROR(cudaMalloc((void**)&acc_dev[s], sizeof(Accumulatori)));
            }

        const int num_blocks = min((B_eff + NumThPerBlock - 1) / NumThPerBlock, blocchi_max);
        dim3 gridSize(min((n + TILE_DIM - 1) / TILE_DIM, GX), min((B_eff + TILE_DIM - 1) / TILE_DIM, GY));   // mai piu' blocchi che tile
        dim3 blockSize(TILE_DIM, BLOCK_ROWS);     // 256 thread
        salva_tempo_cuda(file_tempi, "B7" SUFFISSO_TIPO SUF_CONTEGGI "_alloc_pinned", m, n, 0, 0, 0, t_alloc1 - t_alloc0);   // una volta per n, rep = 0

#if GRAFO == 1
        // ---- cattura + istanza del grafo: una volta per n, la GPU non esegue nulla ----
        const double t_cattura0 = now_sec();
        HANDLE_ERROR(cudaStreamBeginCapture(stream[0], cudaStreamCaptureModeGlobal));
        // fork: gli altri stream entrano nella cattura aspettando un evento di stream[0]
        HANDLE_ERROR(cudaEventRecord(ev_inizio, stream[0]));
        for (int s = 1; s < NSTREAM; s++)
            HANDLE_ERROR(cudaStreamWaitEvent(stream[s], ev_inizio, 0));
        iterazioni(acc_dev,acc_str, n_blocchi,B_eff, m, m_file, stream, gridSize, blockSize,
                                 num_blocks, false, meta_dev, dati_trasp, dati_dev, dati, d_hat_dev, 
                                 out_dev, n, meta, d_hat, out);
        // join: stream[0] aspetta tutti gli altri prima di chiudere la cattura
        for (int s = 1; s < NSTREAM; s++) {
            HANDLE_ERROR(cudaEventRecord(ev_fine[s], stream[s]));
            HANDLE_ERROR(cudaStreamWaitEvent(stream[0], ev_fine[s], 0));
        }
        HANDLE_ERROR(cudaStreamEndCapture(stream[0], &grafo));
        HANDLE_ERROR(cudaGraphInstantiate(&grafo_exec, grafo, 0));
        salva_tempo_cuda(file_tempi, "B7" SUFFISSO_TIPO SUF_CONTEGGI "_cattura", m, n, 0, 0, 0, now_sec() - t_cattura0);   // rep = 0
#endif

        for (int rep = 0; rep <= REP; rep++){
            const bool valida = (rep == REP); // passata di validazione: non cronometrata, sempre con gli stream
            HANDLE_ERROR(cudaDeviceSynchronize());                       // la ripetizione precedente e' finita
            const double t0 = now_sec();
            if (GRAFO == 1 && !valida) {
                HANDLE_ERROR(cudaGraphLaunch(grafo_exec, stream[0]));    // tutta la ripetizione con una chiamata
            } else {
                iterazioni(acc_dev,acc_str, n_blocchi,B_eff, m, m_file, stream, gridSize, blockSize,
                                 num_blocks, valida, meta_dev, dati_trasp, dati_dev, dati, d_hat_dev, 
                                 out_dev, n, meta, d_hat, out);
            }
            const double t_lancio = now_sec();          // l'host ha finito di sottomettere (la GPU sta ancora lavorando)
            for (int s = 0; s < NSTREAM; s++) HANDLE_ERROR(cudaStreamSynchronize(stream[s]));
            memset(acc_gpu, 0, sizeof *acc_gpu);       // somma degli accumulatori dei NSTREAM stream
            for (int s = 0; s < NSTREAM; s++) somma_acc(acc_gpu, &acc_str[s]);
            const double t1 = now_sec();
            if (rep == REP - 1) *acc_rep = *acc_gpu;    // ultima ripetizione misurata: si controlla con la validazione
            if (!valida) {                              // il totale comprende la somma sull'host (fa parte del risultato)
                salva_tempo_cuda(file_tempi, "B7" SUFFISSO_TIPO SUF_CONTEGGI "_lancio", m, n, NumThPerBlock, num_blocks, rep, t_lancio - t0);
                salva_tempo_cuda(file_tempi, "B7" SUFFISSO_TIPO SUF_CONTEGGI "_totale", m, n, NumThPerBlock, num_blocks, rep, t1 - t0);
            }
        }
#if GRAFO == 1
        HANDLE_ERROR(cudaGraphExecDestroy(grafo_exec));
        HANDLE_ERROR(cudaGraphDestroy(grafo));
#endif

        // registra() sull'host sugli stessi risultati: riferimento per gli accumulatori della GPU; prime serie per R
        memset(acc_cpu, 0, sizeof *acc_cpu);
        RigaCsv<real> csv[NCSV];
        int ncsv = 0;
        for (int i = 0; i < m; i++) {
            const bool ok = (d_hat[i] == 0 || d_hat[i] == 1);
            if (ok) registra(acc_cpu, &out[i], 0, &meta[i % m_file]);
            else    acc_cpu->dhat_esclusi++;
            if (i < NCSV && ok)
                csv[ncsv++] = (RigaCsv<real>){i, meta[i % m_file].p, meta[i % m_file].d, d_hat[i], out[i]};
        }
        const int acc_diversi = confronta_acc(acc_gpu, acc_cpu) + confronta_acc(acc_rep, acc_cpu);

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

        for(int s=0; s<NSTREAM; s++){
            // liberazione della memoria device
            HANDLE_ERROR(cudaFree(dati_dev[s]));
            HANDLE_ERROR(cudaFree(dati_trasp[s]));
            HANDLE_ERROR(cudaFree(meta_dev[s]));
            HANDLE_ERROR(cudaFree(out_dev[s]));
            HANDLE_ERROR(cudaFree(d_hat_dev[s]));
            HANDLE_ERROR(cudaFree(acc_dev[s]));
        }

        HANDLE_ERROR(cudaFreeHost(dati));
        HANDLE_ERROR(cudaFreeHost(meta));
        HANDLE_ERROR(cudaFreeHost(out));
        HANDLE_ERROR(cudaFreeHost(d_hat));
        free(ref);
    }

    for(int s=0; s<NSTREAM; s++){
        //distruzione degli stream
        HANDLE_ERROR(cudaStreamDestroy(stream[s]));
        HANDLE_ERROR(cudaEventDestroy(ev_fine[s]));
    }
    HANDLE_ERROR(cudaEventDestroy(ev_inizio));
    

    HANDLE_ERROR(cudaFreeHost(acc_str));
    HANDLE_ERROR(cudaFreeHost(acc_gpu));
    free(acc_cpu); free(acc_rep);
    if (errori) { fprintf(stderr, "VALIDAZIONE FALLITA per %d lunghezze\n", errori); return 1; }
    return 0;
}
