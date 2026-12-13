// nvcc -O3 -arch=sm_75 -o identificazione_B4 modulo_B/B4_identificazione.cu
// float: nvcc -O3 -arch=sm_75 -DUSE_FLOAT -o identificazione_B4_float modulo_B/B4_identificazione.cu
// B4: (un warp per serie, layout [serie][t], accessi coalesced) memoria host pinned e grid-stride loop nei kernel.
// Tappe di identificazione e stima di Box-Jenkins su molte serie corte.
// Per ogni serie, sulla GPU:
//   1. test ADF (adf.h)               -> d_hat: quante differenze servono per rendere la serie stazionaria;
//   2. identifica (identificazione.h) -> autocovarianze, Durbin-Levinson, scelta di p con AIC e BIC,
//                                        coefficienti di Yule-Walker dell'ordine scelto.
// Sull'host, dopo il kernel:
//   3. confronto con il modello vero (.meta) con registra(): p_hat == p? errore sui coefficienti phi;
//   4. validazione contro identifica in double sulla CPU (validazione_gpu.h).
// Solo d stimato (d_hat): il calcolo con il d vero e' una variante da misurare (docs/06_identificazione.md, §12.1).
// Uso: ./identificazione_B4 [M]   (M serie da elaborare, predefinito 10 000; replica in memoria se M > 10 000)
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

#define M_FILE 10000        // serie per file su disco
#define CRIT (-2.86)        // valore critico asintotico al 5% del test ADF (con costante)
#define NCSV 20             // serie per n salvate per il confronto con R
#define LIMITE_BYTE (2048UL * 1024 * 1024)    // 2 GiB per buffer: RAM di WSL (7 GB) e GPU (4 GB)
#define NumThPerBlock 256
#define TOL 1e-9            // tolleranza su gamma (relativa a gamma0), PACF e phi in double (FMA: ultime cifre diverse)

__device__ real warpReduction_Sum(real val){
    for(int offset = warpSize/2; offset > 0; offset /= 2){
        val += __shfl_xor_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ Identifica<real> identifica_warp(const real *x, int n, int d, int lane){
    Identifica<real> id;
    for (int j = 0; j <= PMAX_ANALISI; j++) {
        id.gamma[j] = 0; id.pacf[j] = 0; id.phi_aic[j] = 0; id.phi_bic[j] = 0;
    }
    id.p_aic = id.p_bic = -1;

    // 1. autocovarianze
    const int N = n - d;
    if (N <= PMAX_ANALISI) 
        id.N = -1;
    else{
        // passata 1: media della serie (il modello e' sulla serie centrata)
        real media = 0;
        for (int t = lane; t < N; t +=warpSize) media += valore_w(x, t, d, 1);
        media = warpReduction_Sum(media);
        media /= (real)N;

        // passata 2: un ciclo per ogni lag; il ciclo su t parte da k perche' w_{t-k} deve esistere
        for (int k = 0; k <= PMAX_ANALISI; k++) {
            real s = 0;
            for (int t = k + lane; t < N; t += warpSize)
                s += (valore_w(x, t, d, 1) - media) * (valore_w(x, t - k, d, 1) - media);
            s = warpReduction_Sum(s);
            id.gamma[k] = s / (real)N;
        }
        if (id.gamma[0] > 0) id.N = N; else id.N = -1;
    }
    if (id.N < 0) return id;                           // serie costante: nessun modello da stimare

    // 2. tutti gli ordini 0..10 (phi qui contiene l'AR(10), che non serve)
    real sigma2[PMAX_ANALISI + 1], phi[PMAX_ANALISI + 1];
    durbin_levinson(id.gamma, PMAX_ANALISI, sigma2, id.pacf, phi);
    // 3. scelta dell'ordine
    scelta_p(sigma2, id.N, PMAX_ANALISI, &id.p_aic, &id.p_bic);
    // 4. coefficienti degli ordini scelti (con p = 0 la ricorsione non entra nel ciclo: nessun coefficiente)
    real sigma2_tmp[PMAX_ANALISI + 1], pacf_tmp[PMAX_ANALISI + 1];
    durbin_levinson(id.gamma, id.p_aic, sigma2_tmp, pacf_tmp, id.phi_aic);
    durbin_levinson(id.gamma, id.p_bic, sigma2_tmp, pacf_tmp, id.phi_bic);
    return id;
}

__device__ void adf_tau_warp(const real *x, int lane, int n,SommeADF<real> *s0, SommeADF<real> *s1){
    real x_past = 0, x_past_past=0,  y_0 = 0, y_1 = 0;
    //warp cicla sulla serie i-esima
    for(int t = lane + 1; t<n; t+= warpSize){
        x_past = x[t-1];
        y_0 = x[t] - x_past;
        //calcolo delle 5 somme
        s0->x += x_past; 
        s0->y += y_0;
        s0->xx += x_past * x_past;
        s0->xy += x_past * y_0;
        s0->yy += y_0 * y_0;
                if(t >= 2){
            //dopo il primo passo
            x_past_past = x_past - x[t-2];
            y_1 = x[t] - (real)2*x_past + x[t-2]; // = D[t] - D[t-1] la differenziazione
            s1->x += x_past_past; 
            s1->y += y_1;
            s1->xx += x_past_past * x_past_past;
            s1->xy += x_past_past * y_1;
            s1->yy += y_1 * y_1;
        }
    }
}


// Ogni warp analizza una serie: ADF -> d_hat -> identifica. I conteggi si fanno sull'host (registra).
__global__ void kernel_identificazione(const real *dati, int m, int n, int *d_hat, Identifica<real> *out) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x % warpSize;  // lane del warp (0..31)
    int warp = tid / warpSize;          // warp globale della griglia
    int numero_warp_totali = (gridDim.x * blockDim.x) / warpSize;  // warp totali nel grid
    
    for(int i= warp; i < m; i+= numero_warp_totali){
        const real *xi = &dati[(size_t)i * n];           // layout [serie][t]
        SommeADF<real> s0 = {}, s1 = {};
        //somma delle variabili per wapr
        adf_tau_warp(xi, lane, n, &s0, &s1);
        // non serve qui __syncwarp perchè gli _sync degli shuffle sincronizzano già il warp
        //reduction somme dei warp, ogni lane ha la somma di tutte le lane del warp
        s0.x = warpReduction_Sum(s0.x); s0.y = warpReduction_Sum(s0.y); s0.xx = warpReduction_Sum(s0.xx); s0.xy = warpReduction_Sum(s0.xy); s0.yy = warpReduction_Sum(s0.yy);
        s1.x = warpReduction_Sum(s1.x); s1.y = warpReduction_Sum(s1.y); s1.xx = warpReduction_Sum(s1.xx); s1.xy = warpReduction_Sum(s1.xy); s1.yy = warpReduction_Sum(s1.yy);
        // non serve qui __syncwarp perchè gli _sync degli shuffle sincronizzano già il warp
        AdfOut res;
        res.tau0 = tau_data_somma(s0, n-1);
        res.tau1 = tau_data_somma(s1, n-2);
        
        //inizio parte di identificazione
        const int dh = scelta_d(res, CRIT);
        if (dh == 0 || dh == 1) {
            const Identifica<real> id = identifica_warp(xi, n, dh, lane);
            if (lane == 0) { d_hat[i] = dh; out[i] = id; }
        } else if (lane == 0){                                           // d_hat escluso (-1 o 2), come nel seriale
            d_hat[i] = dh;
            out[i].N = -1;
            out[i].p_aic = out[i].p_bic = -1;
        }
    }
}

int main(int argc, char **argv) {
    const int m = (argc > 1) ? atoi(argv[1]) : M_FILE;        // serie da elaborare (con replica se > M_FILE)
    if (m <= 0) { fprintf(stderr, "Richiesto valore maggiore di zero per M. Rilevato %s\n", argv[1]); return 1; }

    const int lunghezze[7] = {128, 256, 512, 1024, 2048, 4096, 8192};

    // eventi in sequenza sullo stesso stream: ogni parte e' la differenza fra due eventi consecutivi
    cudaEvent_t e_tot0, e_h2d, e_ker, e_tot1;
    HANDLE_ERROR(cudaEventCreate(&e_tot0));
    HANDLE_ERROR(cudaEventCreate(&e_h2d));
    HANDLE_ERROR(cudaEventCreate(&e_ker));
    HANDLE_ERROR(cudaEventCreate(&e_tot1));

    // warm-up: crea il contesto CUDA prima di qualunque misura (la prima chiamata CUDA costa decine di ms)
    HANDLE_ERROR(cudaFree(0));

    // conteggi di p_hat ed errori sui coefficienti, per classe (identificazione.h)
    Accumulatori *acc = (Accumulatori *)malloc(sizeof *acc);
    if (!acc) { fprintf(stderr, "allocazione fallita (accumulatori)\n"); return 1; }

    // i CSV si riscrivono a ogni lancio (contengono tutte le lunghezze)
    char file_tabella[128], file_errore[128], file_ident[128], file_tempi[128], file_val[128];
    snprintf(file_tabella, sizeof file_tabella, "conteggi_p/tabella_p_B4" SUFFISSO_TIPO "_M%d.csv", m);
    snprintf(file_errore,  sizeof file_errore,  "conteggi_p/errore_phi_B4" SUFFISSO_TIPO "_M%d.csv", m);
    snprintf(file_ident,   sizeof file_ident,   "conteggi_p/identificazione_B4" SUFFISSO_TIPO "_M%d.csv", m);
    snprintf(file_val,     sizeof file_val,     "conteggi_p/validazione_B4" SUFFISSO_TIPO "_M%d.csv", m);
    snprintf(file_tempi,   sizeof file_tempi,   "risultati_tempi/B4_identificazione" SUFFISSO_TIPO "_M%d.csv", m);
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

        size_t libera, totale;
        HANDLE_ERROR(cudaMemGetInfo(&libera, &totale));
        const size_t serve = 1 * byte_dati + byte_out + byte_dhat;
        if (serve > libera * 0.9) {                               // margine del 10%
            printf("n = %d saltata: servono %.2f GB sulla GPU, liberi %.2f GB\n", n, serve / 1e9, libera / 1e9);
            free(dati); free(meta); free(ref);                    // ancora in memoria paginabile
            continue;
        }

        // memoria host PINNED: dati (copiati dal buffer paginabile) e risultati. Costo misurato una volta per n
        real *dati_pin; Identifica<real> *out; int *d_hat;
        const double t_alloc0 = now_sec();
        HANDLE_ERROR(cudaHostAlloc((void**)&dati_pin, byte_dati, cudaHostAllocDefault));
        HANDLE_ERROR(cudaHostAlloc((void**)&out, byte_out, cudaHostAllocDefault));
        HANDLE_ERROR(cudaHostAlloc((void**)&d_hat, byte_dhat, cudaHostAllocDefault));
        memcpy(dati_pin, dati, byte_dati);
        const double t_alloc1 = now_sec();
        free(dati);
        dati = dati_pin;

        // allocazione su device (una volta per n, fuori dal tempo misurato)
        real *dati_dev; Identifica<real> *out_dev; int *d_hat_dev;
        HANDLE_ERROR(cudaMalloc((void**)&dati_dev, byte_dati));      // layout del file [serie][t]
        HANDLE_ERROR(cudaMalloc((void**)&out_dev, byte_out));
        HANDLE_ERROR(cudaMalloc((void**)&d_hat_dev, byte_dhat));
        
        //ogni warp elabora 256/32 = 8 serie
        const int num_blocks = min((m + NumThPerBlock/32 - 1) / (NumThPerBlock/32), blocchi_max);

        salva_tempo_cuda(file_tempi, "B4" SUFFISSO_TIPO "_alloc_pinned", m, n, 0, 0, 0, t_alloc1 - t_alloc0);   // una volta per n, rep = 0

        for (int rep = 0; rep < REP; rep++) {     // la ripetizione 0 si scarta in analisi (cache e TLB freddi)
            // e_tot0 | H->D | e_h2d | kernel | e_ker | D->H | e_tot1
            HANDLE_ERROR(cudaEventRecord(e_tot0));
            HANDLE_ERROR(cudaMemcpy(dati_dev, dati, byte_dati, cudaMemcpyHostToDevice));
            HANDLE_ERROR(cudaEventRecord(e_h2d));

            kernel_identificazione<<<num_blocks, NumThPerBlock>>>(dati_dev, m, n, d_hat_dev, out_dev);
            checkCUDAError("lancio kernel identificazione");
            HANDLE_ERROR(cudaEventRecord(e_ker));

            // device -> host: tutte le m serie (destinazione, sorgente, byte)
            HANDLE_ERROR(cudaMemcpy(out, out_dev, byte_out, cudaMemcpyDeviceToHost));
            HANDLE_ERROR(cudaMemcpy(d_hat, d_hat_dev, byte_dhat, cudaMemcpyDeviceToHost));
            HANDLE_ERROR(cudaEventRecord(e_tot1));
            HANDLE_ERROR(cudaEventSynchronize(e_tot1));

            // elapsed restituisce millisecondi, il CSV vuole secondi
            salva_tempo_cuda(file_tempi, "B4" SUFFISSO_TIPO "_h2d",    m, n, 0, 0, rep, elapsed(e_tot0, e_h2d) / 1e3);
            salva_tempo_cuda(file_tempi, "B4" SUFFISSO_TIPO "_kernel", m, n, NumThPerBlock, num_blocks, rep, elapsed(e_h2d, e_ker) / 1e3);
            salva_tempo_cuda(file_tempi, "B4" SUFFISSO_TIPO "_d2h",    m, n, 0, 0, rep, elapsed(e_ker, e_tot1) / 1e3);
            salva_tempo_cuda(file_tempi, "B4" SUFFISSO_TIPO "_totale", m, n, NumThPerBlock, num_blocks, rep, elapsed(e_tot0, e_tot1) / 1e3);
        }

        // conteggi sull'host dai risultati dell'ultima ripetizione (stessa logica del seriale, solo d usato = stimato)
        memset(acc, 0, sizeof *acc);
        RigaCsv<real> csv[NCSV];                  // prime serie, per il confronto con R
        int ncsv = 0;
        for (int i = 0; i < m; i++) {
            const bool ok = (d_hat[i] == 0 || d_hat[i] == 1);
            if (ok) registra(acc, &out[i], 0, &meta[i]);   // 0 = d stimato, 1 = vero
            else    acc->dhat_esclusi++;
            if (i < NCSV && ok)
                csv[ncsv++] = (RigaCsv<real>){i, meta[i].p, meta[i].d, d_hat[i], out[i]};
        }

        // validazione: d_hat, p_hat e coefficienti della GPU contro identifica in double sulla CPU
        // in double: d_hat e p_hat identici, errori entro TOL; in float si riporta quanto cambia, senza fallire
        ValidazioneId v = valida_identifica(d_hat, out, m, ref, m_file);
        printf("n = %4d: d_hat diversi %d, p_aic diversi %d, p_bic diversi %d, errore max gamma %.1e, PACF %.1e, phi %.1e\n",
               n, v.dhat_diversi, v.p_aic_diversi, v.p_bic_diversi, v.err_gamma, v.err_pacf, v.err_phi);
        scrivi_validazione_id(file_val, n, m, v);
#ifndef USE_FLOAT
        if (v.dhat_diversi || v.p_aic_diversi || v.p_bic_diversi || v.err_gamma > TOL || v.err_pacf > TOL || v.err_phi > TOL)
            errori++;
#endif

        scrivi_tabella_p(acc, n, file_tabella);
        scrivi_errore_phi(acc, n, file_errore);
        scrivi_identificazione(csv, ncsv, n, file_ident);

        // liberazione della memoria
        HANDLE_ERROR(cudaFree(dati_dev));
        HANDLE_ERROR(cudaFree(out_dev));
        HANDLE_ERROR(cudaFree(d_hat_dev));
        HANDLE_ERROR(cudaFreeHost(dati));
        HANDLE_ERROR(cudaFreeHost(out));
        HANDLE_ERROR(cudaFreeHost(d_hat));
        free(ref); free(meta);
    }

    HANDLE_ERROR(cudaEventDestroy(e_tot0)); HANDLE_ERROR(cudaEventDestroy(e_h2d));
    HANDLE_ERROR(cudaEventDestroy(e_ker));  HANDLE_ERROR(cudaEventDestroy(e_tot1));

    free(acc);
    if (errori) { fprintf(stderr, "VALIDAZIONE FALLITA per %d lunghezze\n", errori); return 1; }
    return 0;
}
