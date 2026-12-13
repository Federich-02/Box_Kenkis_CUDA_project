#pragma once
// Tappa Box-Jenkins: identificazione dell'ordine p e stima dei coefficienti di un AR(p) con Yule-Walker.
//
// Catena di calcolo per una serie (funzione identifica, in fondo alla parte "calcolo"):
//   x --(differenza d volte)--> w --(autocovarianze)--> gamma_0..gamma_10
//     --(Durbin-Levinson)--> sigma2_k e PACF per k = 0..10 --(AIC, BIC)--> p_aic, p_bic
//     --(Durbin-Levinson fino a p)--> coefficienti phi_1..phi_p
//
// Il file ha due parti:
//   - calcolo (HD: compila per CPU e, con nvcc, anche per GPU): autocovarianze, durbin_levinson, scelta_p, identifica;
//   - raccolta e scrittura dei risultati (solo CPU): accumulatori, registra, CSV, riepilogo a video.
//     Sono comuni a tutte le versioni (seriale, OpenMP, CUDA): i CSV devono risultare identici fra le versioni.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "generazione_serie.h"      // Meta (p, d e phi veri di ogni serie), PMAX_VERO

#ifndef HD
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
#endif

// Ordini candidati k = 0..PMAX_ANALISI (come order.max = 10 di R ar).
#define PMAX_ANALISI 10

// Risultato della pipeline per una serie. Gli array si indicizzano come in teoria: phi[j] e' phi_j (j = 1..p),
// pacf[k] e' phi_kk (k = 1..10); il posto 0 resta inutilizzato, tranne gamma[0] (la varianza).
template<typename T>
struct Identifica {
    int N;                          // osservazioni su cui si stima (n - d); -1 se la serie (differenziata) e' costante
    int p_aic, p_bic;               // ordini scelti dai due criteri; -1 se N < 0
    T gamma[PMAX_ANALISI + 1];      // autocovarianze campionarie gamma_0..gamma_10
    T pacf[PMAX_ANALISI + 1];       // autocorrelazioni parziali phi_11..phi_10,10
    T phi_aic[PMAX_ANALISI + 1];    // coefficienti dell'AR(p_aic): phi_aic[1..p_aic], il resto a 0
    T phi_bic[PMAX_ANALISI + 1];    // coefficienti dell'AR(p_bic): phi_bic[1..p_bic], il resto a 0
};

// PARTE 1: CALCOLO (CPU e GPU)

// ---- Passo 0: rendere la serie stazionaria -------------------------------------------------------------------------
// Se l'ADF ha dato d = 1, il modello AR si stima sulla serie delle differenze w_t = x_{t+1} - x_t (N = n - 1 valori);
// con d = 0 si usa x cosi' com'e'. w non viene salvato in un array: ogni valore si ricalcola quando serve.
template<typename T>
static inline HD T valore_w(const T* x, int t, int d, int passo = 1) {
    return (d == 0) ? x[(size_t)passo*t] : x[(size_t)passo*(t + 1)] - x[(size_t)passo*t];
}

// ---- Passo 1: autocovarianze campionarie ---------------------------------------------------------------------------
// L'autocovarianza al lag k misura quanto la serie e' legata a se stessa k istanti prima: gamma(k) = Cov(w_t, w_{t-k})
// Per un AR(p) tutte le informazioni necessarie alla stima stanno in gamma(0..p) (equazioni di Yule-Walker, passo 2).
// Stimatore (come R acf e le slide):
//     media    = (1/N) sum_{t=0}^{N-1} w_t
//     gamma[k] = (1/N) sum_{t=k}^{N-1} (w_t - media)(w_{t-k} - media),     k = 0..h
//
// x: serie originale (n valori); d in {0, 1}; h: lag massimo, gamma: h + 1 posti in uscita.
// Ritorna N = n - d, oppure -1 se la serie e' costante (gamma[0] <= 0: niente da stimare) o troppo corta (N <= h).
template<typename T>
static inline HD int autocovarianze(const T* x, int n, int d, int h, T* gamma, int passo = 1) {
    const int N = n - d;
    if (N <= h) return -1;

    // passata 1: media della serie (il modello e' sulla serie centrata)
    T media = 0;
    for (int t = 0; t < N; t ++) media += valore_w(x, t, d, passo);
    media /= (T)N;

    // passata 2: un ciclo per ogni lag; il ciclo su t parte da k perche' w_{t-k} deve esistere
    for (int k = 0; k <= h; k++) {
        T s = 0;
        for (int t = k; t < N; t ++)
            s += (valore_w(x, t, d, passo) - media) * (valore_w(x, t - k, d, passo) - media);
        gamma[k] = s / (T)N;
    }
    return (gamma[0] > 0) ? N : -1;
}

// ---- Passo 2: equazioni di Yule-Walker risolte con Durbin-Levinson -------------------------------------------------
// gamma[0..kmax] -> sigma2[0..kmax], pacf[1..kmax], phi[1..kmax] = coefficienti dell'AR(kmax).
// Richiede kmax <= PMAX_ANALISI (dimensione di tmp) e gamma calcolato almeno fino a kmax. Con kmax = 0 imposta
// solo sigma2[0].
template<typename T>
static inline HD void durbin_levinson(const T* gamma, int kmax, T* sigma2, T* pacf, T* phi) {
    T tmp[PMAX_ANALISI + 1];
    sigma2[0] = gamma[0];                               // AR(0): la serie e' solo rumore, varianza = gamma(0)
    for (int k = 1; k <= kmax; k++) {
        T num = gamma[k];
        for (int j = 1; j < k; j++) num -= phi[j] * gamma[k - j];
        const T a = num / sigma2[k - 1];                // phi_kk = PACF al lag k

        // nuovi coefficienti in un vettore a parte: ogni phi_kj usa due valori vecchi (phi_{k-1,j} e phi_{k-1,k-j})
        for (int j = 1; j < k; j++) tmp[j] = phi[j] - a * phi[k - j];
        tmp[k] = a;
        for (int j = 1; j <= k; j++) phi[j] = tmp[j];

        pacf[k]   = a;
        sigma2[k] = sigma2[k - 1] * (1 - a * a);        // la varianza residua scende quando si aggiunge un ritardo
    }
}

// ---- Passo 3: scelta dell'ordine p con i criteri d'informazione AIC e BIC-------------------------------------------
template<typename T>
static inline HD void scelta_p(const T* sigma2, int N, int kmax, int* p_aic, int* p_bic) {
    const T logN = log((T)N);
    T min_aic = 0, min_bic = 0;
    for (int k = 0; k <= kmax; k++) {
        const T base = (T)N * log(sigma2[k]);
        const T aic = base + (T)(2 * k);
        const T bic = base + (T)k * logN;
        if (k == 0 || aic < min_aic) { min_aic = aic; *p_aic = k; }
        if (k == 0 || bic < min_bic) { min_bic = bic; *p_bic = k; }
    }
}

// ---- Pipeline completa per una serie, con d fissato -----------------------------------------------------------------
// 1. autocovarianze gamma_0..gamma_10 della serie differenziata d volte;
// 2. Durbin-Levinson fino a 10: sigma2_k e PACF per tutti gli ordini candidati;
// 3. AIC e BIC -> p_aic, p_bic;
// 4. stima di Yule-Walker dei coefficienti degli ordini scelti: si rifa' Durbin-Levinson fino a p (costo O(p^2)),
//    invece di conservare la matrice 11 x 11 di tutti i phi_kj (troppi registri per thread sulla GPU).
template<typename T>
static inline HD Identifica<T> identifica(const T* x, int n, int d, int passo = 1) {
    Identifica<T> id;
    for (int j = 0; j <= PMAX_ANALISI; j++) {
        id.gamma[j] = 0; id.pacf[j] = 0; id.phi_aic[j] = 0; id.phi_bic[j] = 0;
    }
    id.p_aic = id.p_bic = -1;

    // 1. autocovarianze
    id.N = autocovarianze(x, n, d, PMAX_ANALISI, id.gamma, passo);
    if (id.N < 0) return id;                           // serie costante: nessun modello da stimare

    // 2. tutti gli ordini 0..10 (phi qui contiene l'AR(10), che non serve)
    T sigma2[PMAX_ANALISI + 1], phi[PMAX_ANALISI + 1];
    durbin_levinson(id.gamma, PMAX_ANALISI, sigma2, id.pacf, phi);

    // 3. scelta dell'ordine
    scelta_p(sigma2, id.N, PMAX_ANALISI, &id.p_aic, &id.p_bic);

    // 4. coefficienti degli ordini scelti (con p = 0 la ricorsione non entra nel ciclo: nessun coefficiente)
    T sigma2_tmp[PMAX_ANALISI + 1], pacf_tmp[PMAX_ANALISI + 1];
    durbin_levinson(id.gamma, id.p_aic, sigma2_tmp, pacf_tmp, id.phi_aic);
    durbin_levinson(id.gamma, id.p_bic, sigma2_tmp, pacf_tmp, id.phi_bic);
    return id;
}

// =====================================================================================================================
// PARTE 2: RACCOLTA E SCRITTURA DEI RISULTATI (solo CPU)
// Si misura quanto spesso la pipeline ritrova il modello vero (p e phi del .meta), separando:
//   - d usato: "stimato" = d_hat dell'ADF (pipeline reale), "vero" = d del .meta (effetto del solo passo su p);
//   - criterio: AIC, BIC;
//   - classe della serie: p vero, d vero.
#define NDU    2                    // d usato: 0 = stimato (d_hat), 1 = vero
#define NCRIT  2                    // criterio: 0 = AIC, 1 = BIC
#define NP     (PMAX_VERO + 1)      // p vero: 0..5 (p = 0 solo nei random walk)
#define ND     2                    // d vero: 0, 1
#define NPHAT  (PMAX_ANALISI + 1)   // p stimato: 0..10
#define IDX_C(du, c, p, d) ((((du) * NCRIT + (c)) * NP + (p)) * ND + (d))   // indice di una classe (senza p_hat)
#define NCLASSI_C (NDU * NCRIT * NP * ND)

static const char *NOME_DU[NDU]     = {"stimato", "vero"};
static const char *NOME_CRIT[NCRIT] = {"AIC", "BIC"};

// Accumulatori per una lunghezza n
typedef struct {
    int    conteggi[NCLASSI_C * NPHAT];  // conteggi[classe][p_hat]: distribuzione di p_hat per classe
    int    corrette[NCLASSI_C];          // serie con p_hat == p vero (solo p >= 1: con p = 0 non ci sono coefficienti)
    double err_somma[NCLASSI_C];         // somma su queste serie di (1/p) sum_j |phi_hat_j - phi_j|
    int    dhat_esclusi;                 // d_hat = -1 (tau non definito) o 2: niente analisi con d stimato
    int    costanti;                     // serie con gamma0 <= 0 (attese 0)
} Accumulatori;

// Riga del CSV di confronto con R: dati della serie e risultato completo della pipeline (con d stimato).
// Non si riusa csv_adf di adf.h: non ha posto per gamma, PACF e phi.
template<typename T>
struct RigaCsv { int serie, p, d, d_hat; Identifica<T> id; };

// Registra il risultato di una serie (entrambi i criteri) per il d usato du:
//   - conteggio di p_hat nella classe (p vero, d vero) -> tabella_p;
//   - se p_hat == p vero, errore medio assoluto dei coefficienti rispetto ai phi veri -> errore_phi
//     (bonta' della stima di Yule-Walker quando l'ordine e' giusto).
template<typename T>
static inline void registra(Accumulatori *a, const Identifica<T> *id, int du, const Meta *mt) {
    if (id->N < 0) { a->costanti++; return; }
    const int p_hat[NCRIT] = {id->p_aic, id->p_bic};
    const T  *phi[NCRIT]   = {id->phi_aic, id->phi_bic};
    for (int c = 0; c < NCRIT; c++) {
        const int cl = IDX_C(du, c, mt->p, mt->d);
        a->conteggi[cl * NPHAT + p_hat[c]]++;
        if (p_hat[c] == mt->p && mt->p >= 1) {
            double e = 0;
            for (int j = 1; j <= mt->p; j++) e += fabs((double)phi[c][j] - mt->phi[j - 1]);  // mt->phi[0] = phi_1
            a->corrette[cl]++;
            a->err_somma[cl] += e / mt->p;
        }
    }
}

// Distribuzione di p_hat per classe, in append: n,p,d,d_usato,criterio,serie,p0..p10
// (riferimento per le versioni OpenMP e CUDA: devono dare gli stessi numeri)
static inline void scrivi_tabella_p(const Accumulatori *a, int n, const char *percorso) {
    FILE *f = fopen(percorso, "a");
    if (!f) { perror(percorso); exit(1); }
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0) {
        fprintf(f, "n,p,d,d_usato,criterio,serie");
        for (int k = 0; k < NPHAT; k++) fprintf(f, ",p%d", k);
        fprintf(f, "\n");
    }
    for (int du = 0; du < NDU; du++)
        for (int c = 0; c < NCRIT; c++)
            for (int p = 0; p < NP; p++)
                for (int d = 0; d < ND; d++) {
                    const int *v = &a->conteggi[IDX_C(du, c, p, d) * NPHAT];
                    int tot = 0;
                    for (int k = 0; k < NPHAT; k++) tot += v[k];
                    if (tot == 0) continue;                 // classe assente (es. p = 0 senza random walk)
                    fprintf(f, "%d,%d,%d,%s,%s,%d", n, p, d, NOME_DU[du], NOME_CRIT[c], tot);
                    for (int k = 0; k < NPHAT; k++) fprintf(f, ",%d", v[k]);
                    fprintf(f, "\n");
                }
    fclose(f);
}

// Errore medio dei coefficienti sulle serie con p_hat == p, in append: n,p,d,d_usato,criterio,corrette,err_medio
// (solo p >= 1; NA se nessuna serie della classe ha p_hat corretto)
static inline void scrivi_errore_phi(const Accumulatori *a, int n, const char *percorso) {
    FILE *f = fopen(percorso, "a");
    if (!f) { perror(percorso); exit(1); }
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0) fprintf(f, "n,p,d,d_usato,criterio,corrette,err_medio\n");
    for (int du = 0; du < NDU; du++)
        for (int c = 0; c < NCRIT; c++)
            for (int p = 1; p < NP; p++)
                for (int d = 0; d < ND; d++) {
                    const int cl = IDX_C(du, c, p, d);
                    const int corr = a->corrette[cl];
                    fprintf(f, "%d,%d,%d,%s,%s,%d,", n, p, d, NOME_DU[du], NOME_CRIT[c], corr);
                    if (corr > 0) fprintf(f, "%.6g\n", a->err_somma[cl] / corr);
                    else          fprintf(f, "NA\n");
                }
    fclose(f);
}

// Prime serie di ogni n con tutti i risultati intermedi (%.17g: il double si rilegge identico),
// per il confronto con R acf e ar(method = "yule-walker") in report_statistici/confronto-identificazione.Rmd
template<typename T>
static inline void scrivi_identificazione(const RigaCsv<T> *r, int nr, int n, const char *percorso) {
    FILE *f = fopen(percorso, "a");
    if (!f) { perror(percorso); exit(1); }
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0) {
        fprintf(f, "n,serie,p,d,d_hat,N");
        for (int k = 0; k <= PMAX_ANALISI; k++) fprintf(f, ",gamma%d", k);
        for (int k = 1; k <= PMAX_ANALISI; k++) fprintf(f, ",pacf%d", k);
        fprintf(f, ",p_aic,p_bic");
        for (int k = 1; k <= PMAX_ANALISI; k++) fprintf(f, ",phi_aic%d", k);
        for (int k = 1; k <= PMAX_ANALISI; k++) fprintf(f, ",phi_bic%d", k);
        fprintf(f, "\n");
    }
    for (int i = 0; i < nr; i++) {
        const Identifica<T> *id = &r[i].id;
        fprintf(f, "%d,%d,%d,%d,%d,%d", n, r[i].serie, r[i].p, r[i].d, r[i].d_hat, id->N);
        for (int k = 0; k <= PMAX_ANALISI; k++) fprintf(f, ",%.17g", (double)id->gamma[k]);
        for (int k = 1; k <= PMAX_ANALISI; k++) fprintf(f, ",%.17g", (double)id->pacf[k]);
        fprintf(f, ",%d,%d", id->p_aic, id->p_bic);
        for (int k = 1; k <= PMAX_ANALISI; k++) fprintf(f, ",%.17g", (double)id->phi_aic[k]);
        for (int k = 1; k <= PMAX_ANALISI; k++) fprintf(f, ",%.17g", (double)id->phi_bic[k]);
        fprintf(f, "\n");
    }
    fclose(f);
}

// Riepilogo a video: per ogni classe (p, d) la frazione di serie con p_hat == p vero,
// con d stimato e con d vero, per AIC e BIC
static inline void stampa_riepilogo(const Accumulatori *a, int n) {
    printf("\nn = %d (d_hat esclusi: %d, serie costanti: %d)\n", n, a->dhat_esclusi, a->costanti);
    printf(" p  d   AIC(d_hat)  BIC(d_hat)  AIC(d)  BIC(d)\n");
    for (int p = 0; p < NP; p++)
        for (int d = 0; d < ND; d++) {
            double fr[NDU * NCRIT];
            int presente = 0;
            for (int du = 0; du < NDU; du++)
                for (int c = 0; c < NCRIT; c++) {
                    const int *v = &a->conteggi[IDX_C(du, c, p, d) * NPHAT];
                    int tot = 0;
                    for (int k = 0; k < NPHAT; k++) tot += v[k];
                    fr[du * NCRIT + c] = tot ? (double)v[p] / tot : NAN;
                    presente |= tot > 0;
                }
            if (presente)
                printf("%2d %2d   %8.4f    %8.4f   %6.4f  %6.4f\n", p, d, fr[0], fr[1], fr[2], fr[3]);
        }
}

static inline void somma_contatori(Accumulatori *acc, const Accumulatori *loc){
    for(int i=0; i<NCLASSI_C * NPHAT; i++) acc->conteggi[i] += loc->conteggi[i];
    for(int i=0; i<NCLASSI_C; i++){
        acc->corrette[i] += loc->corrette[i];
        acc->err_somma[i] += loc->err_somma[i];
    } 
    acc->dhat_esclusi += loc->dhat_esclusi;
    acc->costanti += loc->costanti;
}