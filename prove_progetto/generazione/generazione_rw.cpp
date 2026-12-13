// g++ -O2 -std=c++17 -Wall -Wextra -fopenmp -o gen_rw generazione/generazione_rw.cpp
#include "../comuni/generazione_serie.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <omp.h>

int main(int argc, char **argv) {
    const int lunghezze[7] = {128, 256, 512, 1024, 2048, 4096, 8192};
    const int m = (argc > 1) ? atoi(argv[1]) : 10000;
    if (m <= 0) { fprintf(stderr, "uso: %s [M > 0]\n", argv[0]); return 1; }

    for (int i = 0; i < 7; i++) {
        const int n = lunghezze[i];
        const uint64_t seed_rw = ((uint64_t)n << 32) + SEED_BASE;

        double *dati = (double *)malloc((size_t)m * n * sizeof(double));
        Meta   *meta = (Meta *)malloc((size_t)m * sizeof(Meta));
        if (!dati || !meta) { fprintf(stderr, "allocazione fallita (n=%d)\n", n); return 1; }

        #pragma omp parallel for schedule(static) num_threads(omp_get_max_threads())
        for (int k = 0; k < m; k++)
            generazione_rw(n, k, seed_rw, &dati[(size_t)k * n], &meta[k]);

        char fd[128], fm[128];
        snprintf(fd, sizeof fd, "dataset_serie_generate_rw/rw_M%d_n%d.bin",  m, n);
        snprintf(fm, sizeof fm, "dataset_serie_generate_rw/rw_M%d_n%d.meta", m, n);
        scrittura_file(n, seed_rw, fd, dati, fm, meta, m);

        free(dati); free(meta);
    }
    return 0;
}