#pragma once
// Parte host comune alle versioni CUDA (modulo A: A1, A2; modulo B: B1, B2):
//  - tipo reale della GPU: double, oppure float se si compila con -DUSE_FLOAT;
//  - conversione dei dati letti (double) nel tipo della GPU;
//  - validazione dei tau della GPU contro adf_tau in double sulla CPU (modulo A);
//  - validazione di d_hat, p_hat e coefficienti contro identifica in double sulla CPU (modulo B, in fondo al file).
// Il riferimento in double si calcola sulle m_file serie del file: con la replica la serie i e' la serie i % m_file.

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <vector>
#include <algorithm>
#include "adf.h"

#ifdef USE_FLOAT
typedef float real;
#define SUFFISSO_TIPO "_float"     // entra nei nomi dei CSV e nelle etichette dei tempi
#else
typedef double real;
#define SUFFISSO_TIPO ""
#endif

// Converte in real un buffer di count double e libera quello di ingresso. Con real = double lo restituisce cosi' com'e'.
static inline real *converti_reale(double *d, size_t count) {
#ifdef USE_FLOAT
    real *r = (real *)malloc(count * sizeof(real));
    if (!r) { fprintf(stderr, "allocazione fallita (conversione in float)\n"); exit(1); }
    for (size_t i = 0; i < count; i++) r[i] = (real)d[i];
    free(d);
    return r;
#else
    (void)count;
    return d;
#endif
}

// tau di riferimento: adf_tau in double sulla CPU, per le m_file serie del file (layout [serie][t], prima di ogni conversione)
static inline AdfOut *riferimento_cpu(const double *dati, int m_file, int n) {
    AdfOut *ref = (AdfOut *)malloc((size_t)m_file * sizeof(AdfOut));
    if (!ref) { fprintf(stderr, "allocazione fallita (riferimento CPU)\n"); exit(1); }
    for (int i = 0; i < m_file; i++) ref[i] = adf_tau(&dati[(size_t)i * n], n);
    return ref;
}

typedef struct {
    double err_max, err_mediano;   // errore relativo |tau_gpu - tau_cpu| / |tau_cpu| su tau0 e tau1 (solo dove entrambi definiti)
    int fuori_tol;                 // tau oltre tol_rel*|tau_cpu| + tol_abs, oppure NaN da una sola parte
    int dhat_diversi;              // serie con d_hat diverso da quello in double
    int nan_gpu;                   // serie con almeno un tau non definito sulla GPU
} Validazione;

// Confronta i tau della GPU (m serie) con il riferimento in double (serie i -> riferimento i % m_file).
static inline Validazione valida_gpu(const real *tau0, const real *tau1, int m, const AdfOut *ref, int m_file,
                                     double crit, double tol_rel, double tol_abs) {
    Validazione v = {0.0, 0.0, 0, 0, 0};
    std::vector<double> err;
    err.reserve((size_t)2 * m);
    for (int i = 0; i < m; i++) {
        const AdfOut c = ref[i % m_file];
        const double g[2] = {(double)tau0[i], (double)tau1[i]}, r[2] = {c.tau0, c.tau1};
        if (isnan(g[0]) || isnan(g[1])) v.nan_gpu++;
        for (int j = 0; j < 2; j++) {
            if (isnan(g[j]) || isnan(r[j])) { if (isnan(g[j]) != isnan(r[j])) v.fuori_tol++; continue; }
            const double e = fabs(g[j] - r[j]);
            if (e > tol_rel * fabs(r[j]) + tol_abs) v.fuori_tol++;
            if (r[j] != 0.0) err.push_back(e / fabs(r[j]));
        }
        AdfOut gg = {g[0], g[1]};
        if (scelta_d(gg, crit) != scelta_d(c, crit)) v.dhat_diversi++;
    }
    if (!err.empty()) {
        v.err_max = *std::max_element(err.begin(), err.end());
        std::nth_element(err.begin(), err.begin() + err.size() / 2, err.end());
        v.err_mediano = err[err.size() / 2];
    }
    return v;
}

// Una riga per n in append: n, M, errori relativi, tau fuori tolleranza, d_hat diversi, NaN sulla GPU.
static inline void scrivi_validazione(const char *percorso, int n, int m, Validazione v) {
    FILE *f = fopen(percorso, "a");
    if (!f) { perror(percorso); exit(1); }
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0)
        fprintf(f, "n,M,err_rel_max,err_rel_mediano,fuori_tol,dhat_diversi,nan_gpu\n");
    fprintf(f, "%d,%d,%.3e,%.3e,%d,%d,%d\n", n, m, v.err_max, v.err_mediano, v.fuori_tol, v.dhat_diversi, v.nan_gpu);
    fclose(f);
}

// Validazione dell'identificazione (modulo B: B1, B2): d_hat, p_hat e coefficienti della GPU contro identifica in double
// sulla CPU. Stesso schema dell'ADF: riferimento sulle m_file serie del file, serie i -> riferimento i % m_file.
#include "identificazione.h"

// riferimento per una serie: d_hat e risultato di identifica con quel d_hat (N = -1 se d_hat escluso)
typedef struct { int d_hat; Identifica<double> id; } RifIdentifica;

static inline RifIdentifica *riferimento_identifica(const double *dati, int m_file, int n, double crit) {
    RifIdentifica *ref = (RifIdentifica *)malloc((size_t)m_file * sizeof(RifIdentifica));
    if (!ref) { fprintf(stderr, "allocazione fallita (riferimento identificazione)\n"); exit(1); }
    for (int i = 0; i < m_file; i++) {
        const double *x = &dati[(size_t)i * n];
        ref[i].d_hat = scelta_d(adf_tau(x, n), crit);
        if (ref[i].d_hat == 0 || ref[i].d_hat == 1) ref[i].id = identifica(x, n, ref[i].d_hat);
        else { ref[i].id.N = -1; ref[i].id.p_aic = ref[i].id.p_bic = -1; }
    }
    return ref;
}

typedef struct {
    int dhat_diversi;                  // serie con d_hat diverso (il resto non si confronta)
    int p_aic_diversi, p_bic_diversi;  // serie con stesso d_hat ma ordine scelto diverso
    double err_gamma;                  // max_k |gamma_gpu - gamma_cpu| / gamma0_cpu
    double err_pacf;                   // max |pacf_gpu - pacf_cpu|
    double err_phi;                    // max |phi_gpu - phi_cpu| sulle serie con lo stesso p (AIC e BIC)
} ValidazioneId;

// Confronta i risultati della GPU (m serie) con il riferimento in double
template<typename T>
static inline ValidazioneId valida_identifica(const int *d_hat, const Identifica<T> *out, int m,
                                              const RifIdentifica *ref, int m_file) {
    ValidazioneId v = {0, 0, 0, 0.0, 0.0, 0.0};
    for (int i = 0; i < m; i++) {
        const RifIdentifica *r = &ref[i % m_file];
        if (d_hat[i] != r->d_hat) { v.dhat_diversi++; continue; }
        if (r->id.N < 0) continue;                                  // escluse da entrambe le parti
        const Identifica<T> *g = &out[i];
        for (int k = 0; k <= PMAX_ANALISI; k++)
            v.err_gamma = fmax(v.err_gamma, fabs((double)g->gamma[k] - r->id.gamma[k]) / r->id.gamma[0]);
        for (int k = 1; k <= PMAX_ANALISI; k++)
            v.err_pacf = fmax(v.err_pacf, fabs((double)g->pacf[k] - r->id.pacf[k]));
        if (g->p_aic != r->id.p_aic) v.p_aic_diversi++;
        else for (int j = 1; j <= g->p_aic; j++) v.err_phi = fmax(v.err_phi, fabs((double)g->phi_aic[j] - r->id.phi_aic[j]));
        if (g->p_bic != r->id.p_bic) v.p_bic_diversi++;
        else for (int j = 1; j <= g->p_bic; j++) v.err_phi = fmax(v.err_phi, fabs((double)g->phi_bic[j] - r->id.phi_bic[j]));
    }
    return v;
}

// Una riga per n in append
static inline void scrivi_validazione_id(const char *percorso, int n, int m, ValidazioneId v) {
    FILE *f = fopen(percorso, "a");
    if (!f) { perror(percorso); exit(1); }
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0)
        fprintf(f, "n,M,dhat_diversi,p_aic_diversi,p_bic_diversi,err_gamma_max,err_pacf_max,err_phi_max\n");
    fprintf(f, "%d,%d,%d,%d,%d,%.3e,%.3e,%.3e\n", n, m, v.dhat_diversi, v.p_aic_diversi, v.p_bic_diversi,
            v.err_gamma, v.err_pacf, v.err_phi);
    fclose(f);
}
