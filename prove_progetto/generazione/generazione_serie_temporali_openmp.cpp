// g++ -O2 -std=c++17 -Wall -Wextra -fopenmp -o gen_omp generazione/generazione_serie_temporali_openmp.cpp
//-Wall -Wextra --> per vedere formati sbagliati
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "../comuni/salvataggio_tempi.h"
#include "../comuni/generazione_serie.h"
#include <omp.h>

#define M  10000

int main(void) {
    int lunghezze[7] = {128, 256, 512, 1024, 2048, 4096, 8192};
    const uint64_t seed_base = SEED_BASE;
    const int soglia_T[] = {1, 2, 4, 6, 8, 12};
    int soglia = 5;
    if(omp_get_max_threads() == 12){
        soglia = 6;
    }
    //printf("Utilizzo di %d thread", soglia_T[soglia]);

    for (int ti = 0; ti < soglia; ti++) { //ciclo sui thread
        int T = soglia_T[ti];
        for (int i = 0; i < 7; i++) { //ciclo sulla lunghezza della serie 
            int n = lunghezze[i];
            double *dati = (double *)malloc((size_t)M * n * sizeof(double));
            Meta   *meta = (Meta *)malloc((size_t)M * sizeof(Meta));
            if (!dati || !meta) { fprintf(stderr, "allocazione fallita (n=%d)\n", n); return 1; }

            for(int rep=0; rep<REP;rep++){ //preleviamo 10 misurazioni di tempo
                double t0 = omp_get_wtime();
                #pragma omp parallel for num_threads(T) schedule(dynamic)
                for (int k = 0; k < M; k++)           
                    generazione_serie(n, k, seed_base, &dati[(size_t)k * n], &meta[k]);
                double t1 = omp_get_wtime();
                salva_tempo("risultati_tempi/tempi_generazione_dynamic.csv", "openmp", M, n, T, "dynamic", rep, t1 - t0);
                for (int k = 0; k < 5; k++)
                    printf("Serie %d: p=%d d=%d phi1=%.4f\n", k, meta[k].p, meta[k].d, meta[k].phi[0]);
                
                //Scrittura file
                char fd[128], fm[128];
                snprintf(fd, sizeof fd, "dataset_serie_generate_openmp/ar_M%d_n%d.bin",  M, n);
                snprintf(fm, sizeof fm, "dataset_serie_generate_openmp/ar_M%d_n%d.meta", M, n);
                scrittura_file(n, seed_base, fd, dati, fm, meta, M);
                
            }
            
            free(dati); free(meta);
        }
    }
    return 0;
}