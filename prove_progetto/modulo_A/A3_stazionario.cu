// nvcc -O3 -arch=sm_75 -o analisi_adf_A3 modulo_A/A3_stazionario.cu   (oppure: make analisi_adf_A3)
// float: nvcc -O3 -arch=sm_75 -DUSE_FLOAT -o analisi_adf_A3_float modulo_A/A3_stazionario.cu   (oppure: make analisi_adf_A3_float)
// A3: un thread per serie, layout [t][serie] (dati trasposti sull'host: i thread di un warp leggono double consecutivi, accessi coalesced).
// La GPU calcola solo tau0 e tau1; d_hat, conteggi e CSV si fanno sull'host, come nel seriale.
// Va lanciato da prove_progetto/; le cartelle risultati_tempi/ e conteggi_adf/ devono esistere.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include "../comuni/generazione_serie.h"
#include "../comuni/adf.h"
#include "../comuni/salvataggio_tempi.h"
#include "../comuni/cuda_check.h"
#include "../comuni/validazione_gpu.h"    // tipo real (double, o float con -DUSE_FLOAT) e validazione contro la CPU

#define M_FILE 10000        //serie per file, usato solo per comporre il nome
#define CRIT (-2.86)        //valore critico asintotico al 5% (con costante)
#define NCSV 20              //numero di serie di cui si salvano tau0 e tau1 nel CSV
#define NumThPerBlock   256
#define TOL_REL 1e-9   //tolleranza relativa GPU contro CPU (nvcc fonde moltiplicazioni e somme: FMA); in float si riporta l'errore senza fallire
#define TOL_ABS 1e-12  //tolleranza assoluta, per tau vicini a 0
#define LIMITE_BYTE (2048UL * 1024 * 1024)    // 2 GiB per buffer: RAM di WSL (7 GB) e GPU (4 GB)

//dimensioni di conteggi: p = 0..5 (si indicizza direttamente con p; p = 0 resta vuoto finche' non ci sono random walk)
#define NP     (PMAX_VERO + 1)
#define ND     2       //d vero: 0, 1
#define NDHAT  3       //d stimato: 0, 1, 2 (= almeno 2)
#define IDX(i, j, k) (((i) * ND + (j)) * NDHAT + (k))

#define TILE_DIM 32
#define BLOCK_ROWS 8
//salva in append gli stessi conteggi della tabella, su tutte le serie: una riga per classe (p, d) presente.
//Serve per il report in R e come riferimento per le versioni OpenMP e CUDA (devono dare gli stessi numeri)
static void scrivi_tabella(const int *conteggi, int n, const char *percorso) {
    FILE *f = fopen(percorso, "a");
    if (!f) { perror(percorso); exit(1); }
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0)
        fprintf(f, "n,p,d,serie,dhat0,dhat1,dhat2\n");
    for (int p = 0; p < NP; p++) {
        for (int d = 0; d < ND; d++) {
            const int *c = &conteggi[IDX(p, d, 0)];
            int tot = c[0] + c[1] + c[2];
            if (tot > 0)
                fprintf(f, "%d,%d,%d,%d,%d,%d,%d\n", n, p, d, tot, c[0], c[1], c[2]);
        }
    }
    fclose(f);
}

// m e n passati per valore: sono interi, non serve copiarli in memoria globale
__global__ void mio_kernel(const real *dati, int m, int n, real *tau0, real *tau1){
    //ogni thread calcola una serie
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < m) {                                // l'ultimo blocco ha thread in piu' (m non e' multiplo di 256)
        AdfOut r = adf_tau_trasp(&dati[tid], n, m);
        tau0[tid] = r.tau0;
        tau1[tid] = r.tau1;
    }
}

// dati: m righe (serie) x n colonne (t), layout [serie][t]  ->  dati_trasp: n righe (t) x m colonne (serie), layout [t][serie]
// blocco 32 x 8: ogni thread copia 4 elementi della tile 32 x 32
__global__ void trasposta_dati_gpu(const real *dati, real *dati_trasp, int m, int n){
    __shared__ real tile[TILE_DIM][TILE_DIM + 1];       // colonna di padding: bank diversi lungo le colonne
    int x = blockIdx.x * TILE_DIM + threadIdx.x;        // colonna in ingresso = t
    int y = blockIdx.y * TILE_DIM + threadIdx.y;        // riga in ingresso = serie
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS)
        if (x < n && y + j < m)
            tile[threadIdx.y + j][threadIdx.x] = dati[(size_t)(y + j) * n + x];
    __syncthreads();                                    // fuori dagli if: tutti i thread del blocco ci arrivano
    x = blockIdx.y * TILE_DIM + threadIdx.x;            // colonna in uscita = serie
    y = blockIdx.x * TILE_DIM + threadIdx.y;            // riga in uscita = t
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS)
        if (x < m && y + j < n) //ruoli dei bordi invertiti in scrittura
            dati_trasp[(size_t)(y + j) * m + x] = tile[threadIdx.x][threadIdx.y + j];
}
// lancio: trasposta_dati_gpu<<<gridSize, blockSize>>>(dati_dev, dati_trasp, m, n);  con blockSize(TILE_DIM, BLOCK_ROWS)

int main(int argc, char **argv){
    const int m = (argc > 1) ? atoi(argv[1]) : M_FILE;        // serie da elaborare (con replica se > M_FILE)
    if (m <= 0) { fprintf(stderr, "Richiesto valore maggiore di zero per M. Rilevato %s \n", argv[1]); return 1; }


    int lunghezze[7] = {128, 256, 512, 1024, 2048, 4096, 8192};

    // eventi: inizio e fine del totale (con trasferimenti), inizio e fine del solo kernel
    cudaEvent_t e_tot0, e_ker0, e_ker1, e_tot1, e_trasp0, e_trasp1;
    //inizializziamo gli eventiCUDA
    HANDLE_ERROR(cudaEventCreate(&e_tot0));
    HANDLE_ERROR(cudaEventCreate(&e_ker0));
    HANDLE_ERROR(cudaEventCreate(&e_ker1));
    HANDLE_ERROR(cudaEventCreate(&e_trasp0));
    HANDLE_ERROR(cudaEventCreate(&e_trasp1));
    HANDLE_ERROR(cudaEventCreate(&e_tot1));

    // warm-up: crea il contesto CUDA prima di qualunque misura (la prima chiamata CUDA costa decine di ms)
    HANDLE_ERROR(cudaFree(0));

    //conteggi[p][d][d_hat]: quanto bene il test ADF con k = 0 ritrova il d vero
    int *conteggi = (int *)malloc((size_t)NP * ND * NDHAT * sizeof *conteggi);
    if (!conteggi) { fprintf(stderr, "allocazione fallita (conteggi lato host)\n"); return 1; }

    //i tre CSV si riscrivono a ogni lancio (contengono tutte le lunghezze)
    char file_tabella[128]; char file_tau[128]; char file_tempi[128];
    snprintf(file_tabella, sizeof file_tabella, "conteggi_adf/tabella_d_A3" SUFFISSO_TIPO "_M%d.csv", m);
    snprintf(file_tau, sizeof file_tau, "conteggi_adf/conteggi_staz_A3" SUFFISSO_TIPO "_M%d.csv", m);
    snprintf(file_tempi, sizeof file_tempi, "risultati_tempi/A3_stazionario" SUFFISSO_TIPO "_M%d.csv", m);
    char file_val[128];                           // errori GPU contro CPU in double, una riga per n
    snprintf(file_val, sizeof file_val, "conteggi_adf/validazione_A3" SUFFISSO_TIPO "_M%d.csv", m);

    remove(file_tau);
    remove(file_tabella);
    remove(file_tempi);
    remove(file_val);

    int errori = 0;
    for(int k=0; k<7; k++){                       //ciclo sulle lunghezze: ogni file si legge una volta sola
        if ((size_t)m * lunghezze[k] * sizeof(real) > LIMITE_BYTE) {
            printf("n = %d saltata: %d serie occupano %.1f GB (limite %.1f GB)\n", lunghezze[k], m,
                   (double)m * lunghezze[k] * sizeof(real) / 1e9, LIMITE_BYTE / 1e9);
            continue;
        }

        //lettura dei dati e memoria host PAGEABLE (malloc)
        char fd[128], fm[128];
        snprintf(fd, sizeof fd, "dataset_serie_generate/ar_M%d_n%d.bin",  M_FILE, lunghezze[k]);
        snprintf(fm, sizeof fm, "dataset_serie_generate/ar_M%d_n%d.meta", M_FILE, lunghezze[k]);
        Header h;
        double *dati_file = lettura_file(fd, &h);
        Meta   *meta = lettura_meta(fm, h.m);
        const int m_file = (int)h.m, n = (int)h.n;
        AdfOut *ref = riferimento_cpu(dati_file, m_file, n);            // tau in double sulla CPU, prima di convertire
        real *dati = converti_reale(dati_file, (size_t)m_file * n);     // nel tipo della GPU (in double nessuna copia)
        dati = (real *)replica(dati, (size_t)n * sizeof(real), m_file, m);
        meta = (Meta *)replica(meta, sizeof(Meta), m_file, m);

        const size_t byte_dati = (size_t)m * n * sizeof(real);
        const size_t byte_tau  = (size_t)m * sizeof(real);

        size_t libera, totale;
        HANDLE_ERROR(cudaMemGetInfo(&libera, &totale));
        const size_t serve = 2 * byte_dati + 2 * byte_tau;        // originale + trasposta + tau0 + tau1
        if (serve > libera * 0.9) {                               // margine del 10%
            printf("n = %d saltata: servono %.2f GB sulla GPU, liberi %.2f GB\n", n, serve / 1e9, libera / 1e9);
            free(dati); free(meta); free(ref);                    // gia' letti: liberarli prima di continue
            continue;
        }

        real *tau0 = (real *)malloc(byte_tau);    // risultati della GPU, copiati sull'host
        real *tau1 = (real *)malloc(byte_tau);
        if (!tau0 || !tau1) { fprintf(stderr, "allocazione fallita (tau lato host)\n"); return 1; }

        //allocazione su device (una volta per n, fuori dal tempo misurato)
        real *dati_dev, *dati_trasp, *tau0_dev, *tau1_dev;
        HANDLE_ERROR(cudaMalloc((void**)&dati_dev, byte_dati));
        HANDLE_ERROR(cudaMalloc((void**)&dati_trasp, byte_dati));
        HANDLE_ERROR(cudaMalloc((void**)&tau0_dev, byte_tau));
        HANDLE_ERROR(cudaMalloc((void**)&tau1_dev, byte_tau));

        const int num_blocks = (m + NumThPerBlock -1) / NumThPerBlock;
        dim3 gridSize((n + TILE_DIM - 1) / TILE_DIM, (m + TILE_DIM - 1) / TILE_DIM);
        dim3 blockSize(TILE_DIM, BLOCK_ROWS); //256 thread 

        for(int rep=0; rep<REP; rep++){           //la ripetizione 0 si scarta in analisi (cache e TLB freddi)
            HANDLE_ERROR(cudaEventRecord(e_tot0));
            //host -> device. copia dei dati
            HANDLE_ERROR(cudaMemcpy(dati_dev, dati, byte_dati, cudaMemcpyHostToDevice));

            //lancio del kernel + misurazione dei tempi
            //trasposizione dei dati
            HANDLE_ERROR(cudaEventRecord(e_trasp0));
            trasposta_dati_gpu<<<gridSize, blockSize>>>(dati_dev, dati_trasp, m, n);
            HANDLE_ERROR(cudaEventRecord(e_trasp1));
            HANDLE_ERROR(cudaEventRecord(e_ker0));
            mio_kernel<<<num_blocks, NumThPerBlock>>>(dati_trasp, m, n, tau0_dev, tau1_dev);
            HANDLE_ERROR(cudaEventRecord(e_ker1));
            checkCUDAError("lancio di mio_kernel + trasposizione dati");

            // device -> host. copia dei dati
            HANDLE_ERROR(cudaMemcpy(tau0, tau0_dev, byte_tau, cudaMemcpyDeviceToHost));
            HANDLE_ERROR(cudaMemcpy(tau1, tau1_dev, byte_tau, cudaMemcpyDeviceToHost));
            HANDLE_ERROR(cudaEventRecord(e_tot1));
            HANDLE_ERROR(cudaEventSynchronize(e_tot1));

            salva_tempo_cuda(file_tempi, "A3" SUFFISSO_TIPO "_kernel", m, n, NumThPerBlock, num_blocks, rep, elapsed(e_ker0, e_ker1) / 1e3);
            salva_tempo_cuda(file_tempi, "A3" SUFFISSO_TIPO "_trasp", m, n, NumThPerBlock, num_blocks, rep, elapsed(e_trasp0, e_trasp1) / 1e3);
            salva_tempo_cuda(file_tempi, "A3" SUFFISSO_TIPO "_totale", m, n, NumThPerBlock, num_blocks, rep, elapsed(e_tot0, e_tot1) / 1e3);
        }

        //d_hat e conteggi sull'host, dai tau dell'ultima ripetizione (stessa logica del seriale)
        memset(conteggi, 0, (size_t)NP * ND * NDHAT * sizeof *conteggi);
        const int ncsv = (m < NCSV) ? m : NCSV;
        csv_adf csv_data[NCSV];                   //prime NCSV serie
        int non_definite = 0;                     //serie con tau NaN
        for (int i = 0; i < m; i++) {
            AdfOut r = {(double)tau0[i], (double)tau1[i]};
            int diff = scelta_d(r, CRIT);
            if (diff < 0) non_definite++;
            else conteggi[IDX(meta[i].p, meta[i].d, diff)]++;
            if (i < ncsv)                         //salva (tau0, tau1, p, d, d_hat, i) per il CSV
                csv_data[i] = (csv_adf){r, meta[i].p, meta[i].d, diff, i};
        }

        //validazione lato host: tau della GPU contro adf_tau in double sulla CPU (serie i -> serie i % m_file del file)
        //in double deve stare entro TOL_REL; in float si misura quanto si sbaglia e quanti d_hat cambiano, senza fallire
        Validazione v = valida_gpu(tau0, tau1, m, ref, m_file, CRIT, TOL_REL, TOL_ABS);
        printf("n = %4d: errore relativo GPU/CPU max %.1e mediano %.1e, fuori tolleranza %d, d_hat diversi %d, tau non definiti %d\n",
               n, v.err_max, v.err_mediano, v.fuori_tol, v.dhat_diversi, non_definite);
        scrivi_validazione(file_val, n, m, v);
#ifndef USE_FLOAT
        if (v.fuori_tol > 0 || v.dhat_diversi > 0) errori++;
#endif

        //salvataggio dei conteggi
        scrivi_tabella(conteggi, n, file_tabella);
        scritture_adf(csv_data, ncsv, n, file_tau);

        //liberazione delle risorse
        free(dati); free(meta); free(tau0); free(tau1); free(ref);
        HANDLE_ERROR(cudaFree(dati_dev));
        HANDLE_ERROR(cudaFree(dati_trasp));
        HANDLE_ERROR(cudaFree(tau0_dev));
        HANDLE_ERROR(cudaFree(tau1_dev));
    }

    HANDLE_ERROR(cudaEventDestroy(e_tot0)); HANDLE_ERROR(cudaEventDestroy(e_ker0)); HANDLE_ERROR(cudaEventDestroy(e_trasp1));
    HANDLE_ERROR(cudaEventDestroy(e_ker1)); HANDLE_ERROR(cudaEventDestroy(e_tot1)); HANDLE_ERROR(cudaEventDestroy(e_trasp0));
    free(conteggi);
    if (errori) { fprintf(stderr, "VALIDAZIONE FALLITA per %d lunghezze\n", errori); return 1; }
    return 0;
}
