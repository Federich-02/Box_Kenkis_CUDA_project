//g++ -O2 -std=c++17 -Wall -Wextra -o gen_seriale generazione/generazione_serie_temporali_seriale.cpp
//gcc -Wall -Wextra --> per vedere formati sbagliati
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "../comuni/salvataggio_tempi.h"
#include "../comuni/generazione_serie.h"

#define M  10000 // serie nel file su disco

int main(void) {
    int lunghezze[7] = {128, 256, 512, 1024, 2048, 4096, 8192};
    const uint64_t seed_base = SEED_BASE;

    for (int i = 0; i < 7; i++) {
        int n = lunghezze[i];
        double *dati = (double *)malloc((size_t)M * n * sizeof(double));
        Meta   *meta = (Meta *)malloc((size_t)M * sizeof(Meta));
        if (!dati || !meta) { fprintf(stderr, "allocazione fallita (n=%d)\n", n); return 1; }

        for(int rep=0; rep<REP;rep++){          //preleviamo 10 misurazioni di tempo
            double t0 = now_sec();
            for (int k = 0; k < M; k++)           
                generazione_serie(n, k, seed_base, &dati[(size_t)k * n], &meta[k]);
            double t1 = now_sec();
            salva_tempo("risultati_tempi/tempi_generazione_seriale.csv", "seriale", M, n, 1, "-", rep, t1 - t0);


            for (int k = 0; k < 5; k++)
                printf("Serie %d: p=%d d=%d phi1=%.4f\n", k, meta[k].p, meta[k].d, meta[k].phi[0]);
            
            //Scrittura dei file
            char fd[128], fm[128];
            snprintf(fd, sizeof fd, "dataset_serie_generate/ar_M%d_n%d.bin",  M, n);
            snprintf(fm, sizeof fm, "dataset_serie_generate/ar_M%d_n%d.meta", M, n);
            scrittura_file(n, seed_base, fd, dati, fm, meta, M);
        }
        free(dati); free(meta);
    }
    
    return 0;
}