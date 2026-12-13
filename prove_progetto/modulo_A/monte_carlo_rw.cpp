// g++ -O2 -std=c++17 -Wall -Wextra -fopenmp -o monte_carlo_rw modulo_A/monte_carlo_rw.cpp
#include "../comuni/generazione_serie.h"
#include "../comuni/adf.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

#define FILE_RW "../conteggi_adf/quantili_rw.csv"
#define CRIT (-2.86)  

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);          // non (int)(x - y): tronca a 0
}

// v ordinato, K elementi: statistica d'ordine ceil(p*K)
static double quantile(const double *v, int K, double p) {
    int j = (int)ceil(p * K - 1e-9) - 1;   // -1e-9: evita arrotondamenti in su
    if (j < 0) j = 0;
    return v[j];
}

int main(int argc, char **argv) {
    const int lunghezze[7] = {128, 256, 512, 1024, 2048, 4096, 8192};
    const int m = (argc > 1) ? atoi(argv[1]) : 10000;
    if (m <= 0) { fprintf(stderr, "uso: %s [M > 0]\n", argv[0]); return 1; }

    remove(FILE_RW);

    for (int i = 0; i < 7; i++) {

        char fd[128];
        snprintf(fd, sizeof fd, "dataset_serie_generate_rw/rw_M%d_n%d.bin",  m, lunghezze[i]);
        Header h;
        double *dati = lettura_file(fd, &h);
        if ((int)h.m != m) { fprintf(stderr, "%s: m=%u, atteso %d\n", fd, h.m, m); return 1; }
        const int n = (int)h.n;
        
        double *tau = (double *)malloc(m * sizeof(double));  // tau0 validi (tau1 non serve per random walk)
        if (!tau) { fprintf(stderr, "allocazione fallita (tau)\n"); return 1; }

        int K = 0, dhat[3] = {0, 0, 0};           // K = tau validi
        for (int t = 0; t < m; t++) {
            AdfOut r = adf_tau(&dati[(size_t)t * n], n);
            int d = scelta_d(r, CRIT);
            if (d < 0) continue;                  // NaN: mai dentro qsort
            tau[K++] = r.tau0;
            dhat[d]++;
        }
        if (K < 100) { fprintf(stderr, "n=%d: solo %d tau validi\n", n, K); return 1; }
        
        qsort(tau, K, sizeof(double), cmp_double);
        double f_hat    = 0.02 / (quantile(tau, K, 0.06) - quantile(tau, K, 0.04));  // densità in q05
        double se_q05   = sqrt(0.05 * 0.95 / K) / f_hat;
        double tasso    = (double)dhat[0] / K;
        double se_tasso = sqrt(tasso * (1 - tasso) / K);

        scritture_quantili(n, m, m-K, quantile(tau, K, 0.01), quantile(tau, K, 0.05), quantile(tau, K, 0.10), se_q05, CRIT, tasso, se_tasso, (double)dhat[1] / K, FILE_RW);

        free(dati); free(tau);
    }
    return 0;
}