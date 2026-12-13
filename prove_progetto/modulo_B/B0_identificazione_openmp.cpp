// g++ -O2 -std=c++17 -Wall -Wextra -fopenmp -o identificazione_openmp modulo_B/B0_identificazione_openmp.cpp
//
// B0: versione seriale (riferimento) delle tappe di identificazione e stima di Box-Jenkins su molte serie corte.
// Per ogni serie:
//   1. test ADF (adf.h)               -> d_hat: quante differenze servono per rendere la serie stazionaria;
//   2. identifica (identificazione.h) -> autocovarianze, Durbin-Levinson, scelta di p con AIC e BIC,
//                                        coefficienti di Yule-Walker dell'ordine scelto;
//   3. confronto con il modello vero (.meta): p_hat == p? errore sui coefficienti phi.
// Ogni serie si analizza con due d:
//   - d stimato (d_hat): la pipeline reale, in cui un errore dell'ADF si propaga alla scelta di p;
//   - d vero del .meta: isola la qualita' del solo passo su p. Il secondo calcolo si fa solo se d_hat != d vero,
//     altrimenti il risultato e' lo stesso.
// Uso: ./identificazione_seriale [M]   (M serie da elaborare, predefinito 10 000; replica in memoria se M > 10 000)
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
#include <omp.h>

#define M_FILE 10000        // serie per file su disco
#define CRIT (-2.86)        // valore critico asintotico al 5% del test ADF (con costante)
#define NCSV 20             // serie per n salvate per il confronto con R
#define LIMITE_BYTE (2048UL * 1024 * 1024)    // 2 GiB per buffer: RAM di WSL (7 GB)

int main(int argc, char **argv) {
    const int m = (argc > 1) ? atoi(argv[1]) : M_FILE;        // serie da elaborare (con replica se > M_FILE)
    if (m <= 0) { fprintf(stderr, "Richiesto valore maggiore di zero per M. Rilevato %s\n", argv[1]); return 1; }

    const int lunghezze[7] = {128, 256, 512, 1024, 2048, 4096, 8192};
    const int soglia_T[] = {1, 2, 4, 6, 8, 12};
    int soglia = 5;
    if(omp_get_max_threads() == 12){
        soglia = 6;
    }
    // misurazione dei tre schedule in un solo lancio
    const struct { omp_sched_t tipo; const char *nome; } schedules[3] = {
    {omp_sched_static, "static"}, {omp_sched_dynamic, "dynamic"}, {omp_sched_guided, "guided"}};

    // conteggi di p_hat ed errori sui coefficienti, per classe (identificazione.h)
    Accumulatori *acc = (Accumulatori *)malloc(sizeof *acc);
    if (!acc) { fprintf(stderr, "allocazione fallita (accumulatori)\n"); return 1; }

    // i CSV si riscrivono a ogni lancio (contengono tutte le lunghezze)
    char file_tabella[128], file_errore[128], file_ident[128], file_tempi[128];
    snprintf(file_tabella, sizeof file_tabella, "conteggi_p/tabella_p_openmp_M%d.csv", m);
    snprintf(file_errore,  sizeof file_errore,  "conteggi_p/errore_phi_openmp_M%d.csv", m);
    snprintf(file_ident,   sizeof file_ident,   "conteggi_p/identificazione_openmp_M%d.csv", m);
    snprintf(file_tempi,   sizeof file_tempi,   "risultati_tempi/B0_identificazione_openmp_M%d.csv", m);
    remove(file_tabella); remove(file_errore); remove(file_ident); remove(file_tempi);

    for (int k = 0; k < 7; k++) {
        if ((size_t)m * lunghezze[k] * sizeof(double) > LIMITE_BYTE) {
            printf("n = %d saltata: %d serie occupano %.1f GB (limite %.1f GB)\n", lunghezze[k], m,
                   (double)m * lunghezze[k] * sizeof(double) / 1e9, LIMITE_BYTE / 1e9);
            continue;
        }

        // lettura delle serie e dei parametri veri (p, d, phi), replica fino a m serie
        char fd[128], fm[128];
        snprintf(fd, sizeof fd, "dataset_serie_generate/ar_M%d_n%d.bin",  M_FILE, lunghezze[k]);
        snprintf(fm, sizeof fm, "dataset_serie_generate/ar_M%d_n%d.meta", M_FILE, lunghezze[k]);
        Header h;
        double *dati = lettura_file(fd, &h);
        Meta   *meta = lettura_meta(fm, h.m);
        const int m_file = (int)h.m, n = (int)h.n;
        dati = (double *)replica(dati, (size_t)n * sizeof(double), m_file, m);
        meta = (Meta *)replica(meta, sizeof(Meta), m_file, m);

        RigaCsv<double> csv[NCSV];               // prime serie, per il confronto con R
        bool csv_valida[NCSV];
        int ncsv = 0;
        
        for (int is = 0; is < 3; is++) {          //ciclo sugli schedule
            omp_set_schedule(schedules[is].tipo, 0);   //0 = chunk predefinito
            for (int ti = 0; ti < soglia; ti++) { //ciclo sui thread
                const int T = soglia_T[ti];
                for (int rep = 0; rep < REP; rep++) {
                    // si azzera a ogni ripetizione (fuori dal tempo misurato): altrimenti ogni serie sarebbe contata REP volte
                    memset(acc, 0, sizeof *acc);
                    memset(csv_valida, 0, sizeof csv_valida);

                    double t0 = now_sec();
                    #pragma omp parallel num_threads(T) 
                    {
                        Accumulatori loc;                 // privato per thread
                        memset(&loc, 0, sizeof loc);

                        #pragma omp for schedule(runtime) nowait
                        for (int i = 0; i < m; i++) {
                            const double *xi = &dati[(size_t)i * n];
                            const Meta   *mt = &meta[i];

                            // passo 1 (identificazione di d): test ADF con k = 0 ritardi sulla serie e sulla differenza prima
                            const AdfOut r  = adf_tau(xi, n);
                            const int    dh = scelta_d(r, CRIT);
                            const bool   ok = (dh == 0 || dh == 1);   // d_hat = -1 (tau non definito) o 2: niente analisi con d stimato

                            // passo 2 (identificazione di p e stima di phi) con il d stimato
                            Identifica<double> id_st, id_ve;
                            if (ok) {
                                id_st = identifica(xi, n, dh);
                                registra(&loc, &id_st, 0, mt);          // passo 3: confronto con p e phi veri
                            } else {
                                loc.dhat_esclusi++;
                            }

                            // stessa analisi con il d vero: se coincide con d_hat il risultato e' gia' calcolato
                            const Identifica<double> *pv = &id_st;
                            if (!ok || dh != mt->d) { id_ve = identifica(xi, n, mt->d); pv = &id_ve; }
                            registra(&loc, pv, 1, mt);

                            if (i < NCSV && ok){
                                csv[i] = (RigaCsv<double>){i, mt->p, mt->d, dh, id_st};
                                csv_valida[i] = true;   
                            }
                        }
                        
                        #pragma omp critical
                        somma_contatori(acc, &loc);
                        //barriera implicita che garantisce acc sia completo prima di t1
                    }
                    double t1 = now_sec();                 // solo il calcolo, non lettura e scrittura
                    salva_tempo(file_tempi, "openmp", m, n, T, schedules[is].nome, rep, t1 - t0);

                }
            }
        }

        ncsv = 0;
        for (int i = 0; i < NCSV && i < m; i++)
            if (csv_valida[i]) csv[ncsv++] = csv[i];

        // risultati dell'ultima ripetizione (identici in tutte)
        //stampa_riepilogo(acc, n);
        scrivi_tabella_p(acc, n, file_tabella);
        scrivi_errore_phi(acc, n, file_errore);
        scrivi_identificazione(csv, ncsv, n, file_ident);

        free(dati); free(meta);
    }

    free(acc);
    return 0;
}
