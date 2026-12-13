// g++ -O2 -std=c++17 -Wall -Wextra -fopenmp -o analisi_adf_openmp modulo_A/A0_stazionario_openmp.cpp   (oppure: make analisi_adf_openmp)

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "../comuni/generazione_serie.h"
#include "../comuni/adf.h"
#include "../comuni/salvataggio_tempi.h"
#include <omp.h>

#define M_FILE 10000        //serie per file
#define CRIT (-2.86)        //valore critico asintotico al 5% (con costante)
#define NCSV 20             //numero di serie di cui si salvano tau0 e tau1 nel CSV
#define LIMITE_BYTE (2048UL * 1024 * 1024)    // 2 GiB per buffer: RAM di WSL (7 GB) e GPU (4 GB)

//dimensioni di conteggi: p = 0..5 (si indicizza direttamente con p; p = 0 resta vuoto finche' non ci sono random walk)
#define NP     (PMAX_VERO + 1)
#define ND     2       //d vero: 0, 1
#define NDHAT  3       //d stimato: 0, 1, 2 (= almeno 2)
#define IDX(i, j, k) (((i) * ND + (j)) * NDHAT + (k))

//tabella per classe (p, d): numero di serie, frazione con d_hat == d, frazioni di d_hat = 0, 1, 2
static void stampa_tabella(const int *conteggi, int n, int non_definite) {
    printf("\nn = %d (tau non definiti: %d)\n", n, non_definite);
    printf(" p  d  serie  corrette   d_hat=0  d_hat=1  d_hat=2\n");
    for (int p = 0; p < NP; p++) {
        for (int d = 0; d < ND; d++) {
            const int *c = &conteggi[IDX(p, d, 0)];
            int tot = c[0] + c[1] + c[2];
            if (tot == 0) continue;
            printf("%2d %2d %6d    %6.4f    %6.4f   %6.4f   %6.4f\n", p, d, tot,
                   (double)c[d] / tot, (double)c[0] / tot, (double)c[1] / tot, (double)c[2] / tot);
        }
    }
}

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

int main(int argc, char **argv){
    const int m = (argc > 1) ? atoi(argv[1]) : M_FILE;        // serie da elaborare (con replica se > M_FILE)
    if (m <= 0) { fprintf(stderr, "Richiesto valore maggiore di zero per M. Rilevato %s \n", argv[1]); return 1; }

    int lunghezze[7] = {128, 256, 512, 1024, 2048, 4096, 8192};
    const int soglia_T[] = {1, 2, 4, 6, 8, 12};
    int soglia = 5;
    if(omp_get_max_threads() == 12){
        soglia = 6;
    }
    // misurazione dei tre schedule in un solo lancio
    const struct { omp_sched_t tipo; const char *nome; } schedules[3] = {
    {omp_sched_static, "static"}, {omp_sched_dynamic, "dynamic"}, {omp_sched_guided, "guided"}};

    //conteggi[p][d][d_hat]: quanto bene il test ADF con k = 0 ritrova il d vero
    int *conteggi = (int *)malloc((size_t)NP * ND * NDHAT * sizeof *conteggi);
    if (!conteggi) { fprintf(stderr, "allocazione fallita (conteggi)\n"); return 1; }

    //i tre CSV si riscrivono a ogni lancio (contengono tutte le lunghezze)
    char file_tabella[128]; char file_tau[128]; char file_tempi[128];
    snprintf(file_tabella, sizeof file_tabella, "conteggi_adf/tabella_d_openmp_M%d.csv", m);
    snprintf(file_tau, sizeof file_tau, "conteggi_adf/conteggi_staz_openmp_M%d.csv", m);
    snprintf(file_tempi, sizeof file_tempi, "risultati_tempi/A0_stazionario_openmp_M%d.csv", m);

    remove(file_tau);
    remove(file_tabella);
    remove(file_tempi);

    for(int k=0; k<7; k++){                       //ciclo sulle lunghezze: ogni file si legge una volta sola
        if ((size_t)m * lunghezze[k] * sizeof(double) > LIMITE_BYTE) {
            printf("n = %d saltata: %d serie occupano %.1f GB (limite %.1f GB)\n", lunghezze[k], m,
                   (double)m * lunghezze[k] * sizeof(double) / 1e9, LIMITE_BYTE / 1e9);
            continue;
        }
        
        //lettura dei dati e dei parametri veri
        char fd[128], fm[128];
        snprintf(fd, sizeof fd, "dataset_serie_generate/ar_M%d_n%d.bin",  M_FILE, lunghezze[k]);
        snprintf(fm, sizeof fm, "dataset_serie_generate/ar_M%d_n%d.meta", M_FILE, lunghezze[k]);
        Header h;
        double *dati = lettura_file(fd, &h);
        Meta   *meta = lettura_meta(fm, h.m);
        const int m_file = (int)h.m, n = (int)h.n;
        dati = (double *)replica(dati, (size_t)n * sizeof(double), m_file, m);
        meta = (Meta *)replica(meta, sizeof(Meta), m_file, m);

        csv_adf csv_data[NCSV];                   //prime NCSV serie
        const int ncsv = (m < NCSV) ? m : NCSV;
        int non_definite = 0;                     //serie con tau NaN

        for (int is = 0; is < 3; is++) {          //ciclo sugli schedule
            omp_set_schedule(schedules[is].tipo, 0);   //0 = chunk predefinito
            for (int ti = 0; ti < soglia; ti++) { //ciclo sui thread
                const int T = soglia_T[ti];
                for(int rep=0; rep<REP; rep++){
                    //si azzera a ogni ripetizione (fuori dal tempo misurato): altrimenti ogni serie sarebbe contata REP volte
                    memset(conteggi, 0, (size_t)NP * ND * NDHAT * sizeof *conteggi);
                    non_definite = 0;

                    double t0 = now_sec();
                    #pragma omp parallel for schedule(runtime) num_threads(T) reduction(+:conteggi[:NP * ND * NDHAT], non_definite)
                    for(int i=0; i<m; i++){
                        AdfOut r = adf_tau(&dati[(size_t)i*n], n);
                        int diff = scelta_d(r, CRIT);
                        if (diff < 0) non_definite++;
                        else conteggi[IDX(meta[i].p, meta[i].d, diff)]++;
                        if (i < ncsv)                     //salva (tau0, tau1, p, d, d_hat, i) per il CSV
                            csv_data[i] = (csv_adf){r, meta[i].p, meta[i].d, diff, i};
                    }
                    double t1 = now_sec();                //solo il calcolo, non lettura e scrittura
                    salva_tempo(file_tempi, "openmp", m, n, T, schedules[is].nome, rep, t1 - t0);
                }
            }
        }
        //una volta per n: i conteggi sono quelli dell'ultima configurazione (guided, T massimo)
        //stampa_tabella(conteggi, n, non_definite);
        scrivi_tabella(conteggi, n, file_tabella);
        scritture_adf(csv_data, ncsv, n, file_tau);

        free(dati); free(meta);
    }

    free(conteggi);
    return 0;
}
