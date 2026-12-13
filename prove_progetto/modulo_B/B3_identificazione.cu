// nvcc -O3 -arch=sm_75 -o identificazione_B3 modulo_B/B3_identificazione.cu
// float: nvcc -O3 -arch=sm_75 -DUSE_FLOAT -o identificazione_B3_float modulo_B/B3_identificazione.cu
// B3: come B2 (un thread per serie, layout [t][serie], accessi coalesced) ma con i dati copiati nel layout del file e trasposti
// sulla GPU (comuni/trasposta_gpu.h, tile in shared memory), memoria host pinned e grid-stride loop nei due kernel.
// Tappe di identificazione e stima di Box-Jenkins su molte serie corte.
// Per ogni serie, sulla GPU:
//   1. test ADF (adf.h)               -> d_hat: quante differenze servono per rendere la serie stazionaria;
//   2. identifica (identificazione.h) -> autocovarianze, Durbin-Levinson, scelta di p con AIC e BIC,
//                                        coefficienti di Yule-Walker dell'ordine scelto.
// Sull'host, dopo il kernel:
//   3. confronto con il modello vero (.meta) con registra(): p_hat == p? errore sui coefficienti phi;
//   4. validazione contro identifica in double sulla CPU (validazione_gpu.h).
// Solo d stimato (d_hat): il calcolo con il d vero e' una variante da misurare (docs/06_identificazione.md, §12.1).
// Uso: ./identificazione_B3 [M]   (M serie da elaborare, predefinito 10 000; replica in memoria se M > 10 000)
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

#define M_FILE 10000        // serie per file su disco
#define CRIT (-2.86)        // valore critico asintotico al 5% del test ADF (con costante)
#define NCSV 20             // serie per n salvate per il confronto con R
#define LIMITE_BYTE (2048UL * 1024 * 1024)    // 2 GiB per buffer: RAM di WSL (7 GB) e GPU (4 GB)
#define NumThPerBlock 256
#define TOL 1e-9            // tolleranza su gamma (relativa a gamma0), PACF e phi in double (FMA: ultime cifre diverse)

// Ogni thread analizza una serie: ADF -> d_hat -> identifica. I conteggi si fanno sull'host (registra).
__global__ void kernel_identificazione(const real *dati, int m, int n, int *d_hat, Identifica<real> *out) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for(int i= tid; i < m; i+= blockDim.x * gridDim.x){   // grid-stride: serie tid, tid + stride, ...
        const real *xi = &dati[i];                       // layout [t][serie]
        const int dh = scelta_d(adf_tau_trasp(xi, n, m), CRIT);
        d_hat[i] = dh;
        if (dh == 0 || dh == 1) {
            out[i] = identifica(xi, n, dh, m);           // passo m: per eseguire accessi coalesced
        } else {                                           // d_hat escluso (-1 o 2), come nel seriale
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
    cudaEvent_t e_tot0, e_h2d, e_trasp, e_ker, e_tot1;
    HANDLE_ERROR(cudaEventCreate(&e_tot0));
    HANDLE_ERROR(cudaEventCreate(&e_h2d));
    HANDLE_ERROR(cudaEventCreate(&e_trasp));
    HANDLE_ERROR(cudaEventCreate(&e_ker));
    HANDLE_ERROR(cudaEventCreate(&e_tot1));

    // warm-up: crea il contesto CUDA prima di qualunque misura (la prima chiamata CUDA costa decine di ms)
    HANDLE_ERROR(cudaFree(0));

    // conteggi di p_hat ed errori sui coefficienti, per classe (identificazione.h)
    Accumulatori *acc = (Accumulatori *)malloc(sizeof *acc);
    if (!acc) { fprintf(stderr, "allocazione fallita (accumulatori)\n"); return 1; }

    // i CSV si riscrivono a ogni lancio (contengono tutte le lunghezze)
    char file_tabella[128], file_errore[128], file_ident[128], file_tempi[128], file_val[128];
    snprintf(file_tabella, sizeof file_tabella, "conteggi_p/tabella_p_B3" SUFFISSO_TIPO "_M%d.csv", m);
    snprintf(file_errore,  sizeof file_errore,  "conteggi_p/errore_phi_B3" SUFFISSO_TIPO "_M%d.csv", m);
    snprintf(file_ident,   sizeof file_ident,   "conteggi_p/identificazione_B3" SUFFISSO_TIPO "_M%d.csv", m);
    snprintf(file_val,     sizeof file_val,     "conteggi_p/validazione_B3" SUFFISSO_TIPO "_M%d.csv", m);
    snprintf(file_tempi,   sizeof file_tempi,   "risultati_tempi/B3_identificazione" SUFFISSO_TIPO "_M%d.csv", m);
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

        // sulla GPU servono due buffer di dati (file + trasposta) piu' i risultati
        size_t libera, totale;
        HANDLE_ERROR(cudaMemGetInfo(&libera, &totale));
        const size_t serve = 2 * byte_dati + byte_out + byte_dhat;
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
        real *dati_dev, *dati_trasp; Identifica<real> *out_dev; int *d_hat_dev;
        HANDLE_ERROR(cudaMalloc((void**)&dati_dev, byte_dati));      // layout del file [serie][t]
        HANDLE_ERROR(cudaMalloc((void**)&dati_trasp, byte_dati));    // dopo la trasposta [t][serie]
        HANDLE_ERROR(cudaMalloc((void**)&out_dev, byte_out));
        HANDLE_ERROR(cudaMalloc((void**)&d_hat_dev, byte_dhat));

        const int num_blocks = min((m + NumThPerBlock - 1) / NumThPerBlock, blocchi_max);
        dim3 gridSize(min((n + TILE_DIM - 1) / TILE_DIM, GX), min((m + TILE_DIM - 1) / TILE_DIM, GY));   // mai piu' blocchi che tile
        dim3 blockSize(TILE_DIM, BLOCK_ROWS);     // 256 thread
        const int blocchi_trasp = gridSize.x * gridSize.y;
        salva_tempo_cuda(file_tempi, "B3" SUFFISSO_TIPO "_alloc_pinned", m, n, 0, 0, 0, t_alloc1 - t_alloc0);   // una volta per n, rep = 0

        for (int rep = 0; rep < REP; rep++) {     // la ripetizione 0 si scarta in analisi (cache e TLB freddi)
            // e_tot0 | H->D | e_h2d | trasposta | e_trasp | kernel | e_ker | D->H | e_tot1
            HANDLE_ERROR(cudaEventRecord(e_tot0));
            HANDLE_ERROR(cudaMemcpy(dati_dev, dati, byte_dati, cudaMemcpyHostToDevice));
            HANDLE_ERROR(cudaEventRecord(e_h2d));

            trasposta_loop<<<gridSize, blockSize>>>(dati_dev, dati_trasp, m, n);
            checkCUDAError("lancio di trasposta_loop");
            HANDLE_ERROR(cudaEventRecord(e_trasp));

            kernel_identificazione<<<num_blocks, NumThPerBlock>>>(dati_trasp, m, n, d_hat_dev, out_dev);   // dati trasposti
            checkCUDAError("lancio kernel identificazione");
            HANDLE_ERROR(cudaEventRecord(e_ker));

            // device -> host: tutte le m serie (destinazione, sorgente, byte)
            HANDLE_ERROR(cudaMemcpy(out, out_dev, byte_out, cudaMemcpyDeviceToHost));
            HANDLE_ERROR(cudaMemcpy(d_hat, d_hat_dev, byte_dhat, cudaMemcpyDeviceToHost));
            HANDLE_ERROR(cudaEventRecord(e_tot1));
            HANDLE_ERROR(cudaEventSynchronize(e_tot1));

            // elapsed restituisce millisecondi, il CSV vuole secondi
            salva_tempo_cuda(file_tempi, "B3" SUFFISSO_TIPO "_h2d",    m, n, 0, 0, rep, elapsed(e_tot0, e_h2d) / 1e3);
            salva_tempo_cuda(file_tempi, "B3" SUFFISSO_TIPO "_trasp",  m, n, TILE_DIM * BLOCK_ROWS, blocchi_trasp, rep, elapsed(e_h2d, e_trasp) / 1e3);
            salva_tempo_cuda(file_tempi, "B3" SUFFISSO_TIPO "_kernel", m, n, NumThPerBlock, num_blocks, rep, elapsed(e_trasp, e_ker) / 1e3);
            salva_tempo_cuda(file_tempi, "B3" SUFFISSO_TIPO "_d2h",    m, n, 0, 0, rep, elapsed(e_ker, e_tot1) / 1e3);
            salva_tempo_cuda(file_tempi, "B3" SUFFISSO_TIPO "_totale", m, n, NumThPerBlock, num_blocks, rep, elapsed(e_tot0, e_tot1) / 1e3);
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
        HANDLE_ERROR(cudaFree(dati_trasp));
        HANDLE_ERROR(cudaFree(out_dev));
        HANDLE_ERROR(cudaFree(d_hat_dev));
        HANDLE_ERROR(cudaFreeHost(dati));
        HANDLE_ERROR(cudaFreeHost(out));
        HANDLE_ERROR(cudaFreeHost(d_hat));
        free(ref); free(meta);
    }

    HANDLE_ERROR(cudaEventDestroy(e_tot0)); HANDLE_ERROR(cudaEventDestroy(e_h2d)); HANDLE_ERROR(cudaEventDestroy(e_trasp));
    HANDLE_ERROR(cudaEventDestroy(e_ker));  HANDLE_ERROR(cudaEventDestroy(e_tot1));

    free(acc);
    if (errori) { fprintf(stderr, "VALIDAZIONE FALLITA per %d lunghezze\n", errori); return 1; }
    return 0;
}
