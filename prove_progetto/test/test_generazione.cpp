#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
#include <string.h>
#include "../comuni/generazione_serie.h"

static bool test_ricorsione(void) {
    double pacf[PMAX_VERO + 1] = {0.0, 0.5, 0.4};   // indice 0 inutilizzato
    double phi[PMAX_VERO + 1]  = {0.0};
    pacf_to_phi(2, pacf, phi);
    printf("p=2: phi1=%.6f (atteso 0.3), phi2=%.6f (atteso 0.4)\n", phi[1], phi[2]);
    if (fabs(phi[1] - 0.3) < 1e-12 && fabs(phi[2] - 0.4) < 1e-12){
        printf("Test ricorsione: OK\n");
        return 1;
    }else{
        printf("Test ricorsione: ERRORE\n");
        return 0;
    }
}

static bool controllo_rng(bool normale, uint64_t seed_base, long dim = 100000000L){
    double *vett = (double *)malloc((size_t)dim * sizeof(double));
    if (!vett) { fprintf(stderr, "allocazione fallita (dim=%ld)\n", dim); return false; }

    double min_val = INFINITY, max_val = -INFINITY;
    double somma = 0, somma_q = 0;

    #pragma omp parallel num_threads(omp_get_num_procs())
    {
        Rng r;
        rng_init(&r, seed_base + omp_get_thread_num());     // un flusso per thread

        #pragma omp for schedule(static) reduction(min:min_val) reduction(max:max_val) reduction(+:somma)
        for (long i = 0; i < dim; i++) {
            double x = normale ? rng_normale(&r) : rng_uniforme(&r, -0.7, 0.7);
            vett[i] = x;
            if (x > max_val) max_val = x;
            if (x < min_val) min_val = x;
            somma += x;
        }
        // barriera implicita: 'somma' è completa
        const double media_loc = somma / dim;

        #pragma omp for schedule(static) reduction(+:somma_q)
        for (long i = 0; i < dim; i++) {
            double dlt = vett[i] - media_loc;
            somma_q += dlt * dlt;
        }
    }
    free(vett);                                             // liberato prima di ogni return

    const double media    = somma / dim;
    const double varianza = somma_q / dim;

    // valori teorici e tolleranze (5 errori standard)
    const double var_teo  = normale ? 1.0 : (1.4 * 1.4) / 12.0;
    const double se_media = sqrt(var_teo / dim);
    const double se_var   = normale ? sqrt(2.0 / dim) : var_teo * sqrt(0.8 / dim);
    const double K = 5.0;

    const bool ok_media = fabs(media) < K * se_media;
    const bool ok_var   = fabs(varianza - var_teo) < K * se_var;
    bool ok_estremi;
    if (normale) {
        ok_estremi = (min_val < -4.0 && min_val > -8.0 && max_val > 4.0 && max_val < 8.0);
    } else {
        const double eps = 20.0 * 1.4 / dim;                // distanza attesa dai bordi: circa 1.4/dim
        ok_estremi = (min_val >= -0.7 - 1e-12 && min_val < -0.7 + eps &&
                      max_val <=  0.7 + 1e-12 && max_val >  0.7 - eps);
    }
    const bool ok = ok_media && ok_var && ok_estremi;

    printf("%s (dim=%ld): min %.9f, max %.9f, media %.6f (tol %.1e), varianza %.6f (teorica %.6f, tol %.1e)"
           " -> estremi %s, media %s, varianza %s => %s\n",
           normale ? "normale" : "uniforme", dim, min_val, max_val, media, K * se_media,
           varianza, var_teo, K * se_var,
           ok_estremi ? "ok" : "KO", ok_media ? "ok" : "KO", ok_var ? "ok" : "KO", ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_rw_inizio_e_meta(int m, int n, double *dati, Meta *meta){
    for(int k=0; k<m; k++){
        if(dati[(size_t)k*n] != 0.0) return false;
        //meta[k].p == 0, meta[k].d == 1, tutti i phi a 0
        if(meta[k].p != 0 || meta[k].d != 1) return false;
        for(int j=0; j<PMAX_VERO; j++){
            if(meta[k].phi[j] != 0.0) return false;
        }
    } 
    return true;
}

// genera m random walk lunghi n con nthread thread
static void genera_rw(int m, int n, int nthread, double *dati, Meta *meta) {
    const uint64_t seed_rw = ((uint64_t)n << 32) + SEED_BASE;
    #pragma omp parallel for schedule(static) num_threads(nthread)
    for (int k = 0; k < m; k++)
        generazione_rw(n, k, seed_rw, &dati[(size_t)k * n], &meta[k]);
}

// incrementi N(0,1): media e varianza entro 5 errori standard
static bool test_rw_incrementi(int m, int n, const double *dati) {
    const size_t N = (size_t)m * (n - 1);
    double somma = 0, somma_q = 0;
    for (int k = 0; k < m; k++) {
        const double *x = &dati[(size_t)k * n];
        for (int t = 1; t < n; t++) {
            const double inc = x[t] - x[t - 1];
            somma   += inc;
            somma_q += inc * inc;
        }
    }
    const double media     = somma / N;
    const double varianza  = somma_q / N - media * media;
    const double tol_media = 5.0 * sqrt(1.0 / N);
    const double tol_var   = 5.0 * sqrt(2.0 / N);
    printf("rw: media %.6f (tol %.1e), varianza %.6f (teorica 1, tol %.1e)\n", media, tol_media, varianza, tol_var);
    return fabs(media) < tol_media && fabs(varianza - 1.0) < tol_var;
}

// dati e meta (generati con 1 thread) devono coincidere byte per byte con quelli generati con 8
static bool test_rw_thread(int m, int n, const double *dati, const Meta *meta) {
    const size_t byte_dati = (size_t)m * n * sizeof(double);
    const size_t byte_meta = (size_t)m * sizeof(Meta);
    double *dati8 = (double *)malloc(byte_dati);
    Meta   *meta8 = (Meta *)malloc(byte_meta);
    bool ok = false;
    if (dati8 && meta8) {
        genera_rw(m, n, 8, dati8, meta8);
        ok = memcmp(dati, dati8, byte_dati) == 0 &&     // 0 = uguali
             memcmp(meta, meta8, byte_meta) == 0;
    } else fprintf(stderr, "allocazione fallita (test_rw_thread)\n");
    free(dati8); free(meta8);
    return ok;
}

// serie diverse devono usare numeri casuali diversi. Si confronta da t = 1: x[0] = 0 per tutte
static bool test_rw_seed(void) {
    double a[2 * 128], b[2 * 256];                      // 2 serie con n = 128 e 2 con n = 256
    Meta ma[2], mb[2];
    genera_rw(2, 128, 1, a, ma);
    genera_rw(2, 256, 1, b, mb);
    for (int t = 1; t < 128; t++) {
        if (a[t] == a[128 + t]) return false;           // stesso n, k = 0 e k = 1
        if (a[t] == b[t]) return false;                 // stesso k = 0, n = 128 e n = 256
    }
    return true;
}

static int esegui(const char *nome, bool ok) {
    printf("[%s] %s\n", ok ? "OK" : "ERRORE", nome);
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    int errori = esegui("ricorsione PACF -> phi", test_ricorsione());
    
    // sezione random walk, partono insieme al comando make test, prima di --lenti
    int m = 1000, n = 512;
    double* dati = (double *)malloc((size_t)m * n * sizeof(double));
    Meta *meta = (Meta *)malloc((size_t)m * sizeof(Meta));
    if (!dati || !meta) { fprintf(stderr, "allocazione fallita (test rw)\n"); return 1; }
    memset(meta, 0xFF, (size_t)m * sizeof(Meta)); //byte non nulli: deve essere generazione_rw ad azzerare meta
    genera_rw(m, n, 1, &dati[0], meta);
    
    errori += esegui("rw: x[0] = 0 e meta",     test_rw_inizio_e_meta(m ,n, dati, meta));
    errori += esegui("rw: incrementi N(0,1)",   test_rw_incrementi(m, n, dati));
    errori += esegui("rw: 1 thread = 8 thread", test_rw_thread(m, n, dati, meta));
    errori += esegui("rw: seed distinti",       test_rw_seed());
    free(dati); free(meta);

    if (argc > 1 && strcmp(argv[1], "--lenti") == 0) {
        errori += esegui("rng normale",  controllo_rng(true, SEED_BASE));
        errori += esegui("rng uniforme", controllo_rng(false, SEED_BASE));

    }
    return errori ? 1 : 0;
}