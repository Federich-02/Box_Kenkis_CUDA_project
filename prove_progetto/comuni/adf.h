#pragma once
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

typedef struct {
    double tau0;   // livello 0: test sulla serie X
    double tau1;   // livello 1: test sulla serie differenziata
} AdfOut;

// le 5 somme della regressione y = c + g*x, nel tipo T dei dati (double sulla CPU, double o float sulla GPU)
template<typename T>
struct SommeADF {
    T x, y, xx, xy, yy;
};

typedef struct {
    AdfOut r;
    int p, d, diff;   // p e d veri, diff = d stimato (d_hat)
    int serie;        // indice della serie nel file
} csv_adf;

// tutti i calcoli nel tipo T: con T = float anche la regressione finale e' in float (il risultato si restituisce come double)
template<typename T>
static inline HD double tau_data_somma(SommeADF<T> S, int n){
    //n: numero di osservazioni della regressione (non la lunghezza della serie)
    const T N = (T)n;
    T Sxx = S.xx - S.x*S.x / N;
    T Sxy = S.xy - S.x*S.y / N;
    T Syy = S.yy - S.y*S.y / N;
    if(!(Sxx > 0)) return NAN;                // x costante: regressione non definita
    T g   = Sxy / Sxx ;                       // stima di gamma
    T rss = Syy - g*Sxy ;
    if(!(rss > 0)) return NAN;                // residui nulli o negativi per cancellazione
    T s2  = rss / (T)(n - 2) ;
    T se  = sqrt(s2 / Sxx) ;                  // sqrt(float) in float, sqrt(double) in double
    return (double)(g / se) ;
}

template<typename T>
static inline HD AdfOut adf_tau(const T* x, int n){
    //n: lunghezza della serie (n >= 5, altrimenti il livello 1 non ha gradi di liberta')
    //x: puntatore ai valori della serie
    SommeADF<T> s0 = {}, s1 = {};
    T x_past = 0, x_past_past=0,  y_0 = 0, y_1 = 0;

    for(int t=1; t<n; t++){
        x_past = x[t-1];
        y_0 = x[t] - x_past;
        //calcolo delle 5 somme
        s0.x += x_past; 
        s0.y += y_0;
        s0.xx += x_past * x_past;
        s0.xy += x_past * y_0;
        s0.yy += y_0 * y_0;

        if(t >= 2){
            //dopo il primo passo
            x_past_past = x_past - x[t-2];
            y_1 = x[t] - (T)2*x_past + x[t-2]; // = D[t] - D[t-1] la differenziazione
            s1.x += x_past_past; 
            s1.y += y_1;
            s1.xx += x_past_past * x_past_past;
            s1.xy += x_past_past * y_1;
            s1.yy += y_1 * y_1;
        }
    }
    AdfOut res; 
    res.tau0 = tau_data_somma(s0, n-1);
    res.tau1 = tau_data_somma(s1, n-2);
    return res;
}

template<typename T>
static inline HD AdfOut adf_tau_trasp(const T* x, int n, int m){
    //n: lunghezza della serie (n >= 5, altrimenti il livello 1 non ha gradi di liberta')
    //x: puntatore ai valori della serie [t][serie] n x m
    SommeADF<T> s0 = {}, s1 = {};
    T x_past = 0, x_past_past=0,  y_0 = 0, y_1 = 0;

    for(int t=1; t<n; t++){
        x_past = x[(size_t)m*t-m];
        y_0 = x[(size_t)m*t] - x_past;
        //calcolo delle 5 somme
        s0.x += x_past; 
        s0.y += y_0;
        s0.xx += x_past * x_past;
        s0.xy += x_past * y_0;
        s0.yy += y_0 * y_0;

        if(t >= 2){
            //dopo il primo passo
            x_past_past = x_past - x[(size_t)m*t-2*m];
            y_1 = x[(size_t)m*t] - (T)2*x_past + x[(size_t)m*t-2*m]; // = D[t] - D[t-1] la differenziazione
            s1.x += x_past_past; 
            s1.y += y_1;
            s1.xx += x_past_past * x_past_past;
            s1.xy += x_past_past * y_1;
            s1.yy += y_1 * y_1;
        }
    }
    AdfOut res; 
    res.tau0 = tau_data_somma(s0, n-1);
    res.tau1 = tau_data_somma(s1, n-2);
    return res;
}

static inline HD int scelta_d(AdfOut r, double crit){
    //crit: valore critico (asintotico al 5% con costante: -2.86)
    //ritorna 0, 1, 2 (= almeno 2) oppure -1 se tau non e' definito
    //il controllo su NaN serve perche' ogni confronto con NaN e' falso: finirebbe in silenzio in d = 2
    if(isnan(r.tau0) || isnan(r.tau1)) return -1;
    if(r.tau0 < crit ) return 0;  //τ₀ < soglia (rifiuto di H₀), la serie è stazionaria e d̂ = 0;
    if(r.tau1 < crit ) return 1;  //se τ₁ < soglia, d̂ = 1, bisogna ripetere test su ΔX
    return 2; //d̂ >=2, non presente nel dataset
}

// Scrive in append le prime ncsv serie, per il confronto con R e statsmodels.
// %.17g: cifre sufficienti a riottenere lo stesso double (il confronto e' a ~1e-9)
static inline void scritture_adf(const csv_adf *data, int ncsv, int n, const char *percorso) {
    FILE *f = fopen(percorso, "a");               // "a" = append
    if (!f) { perror(percorso); exit(1); }
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0)                            // file vuoto: scrivi l'intestazione
        fprintf(f, "n,serie,p,d,tau0,tau1,d_hat\n");
    for(int i = 0; i < ncsv; i++) {
        fprintf(f, "%d,%d,%d,%d,%.17g,%.17g,%d\n", n, data[i].serie, data[i].p, data[i].d, data[i].r.tau0, data[i].r.tau1, data[i].diff);
    }
    fclose(f);
}

static inline void scritture_quantili(int n, int m, int nan, double q01, double q05, double q10, double se_q05, double crit, double tasso, double se_tasso, double frac_dhat1, const char *percorso) {
    FILE *f = fopen(percorso, "a");               // "a" = append
    if (!f) { perror(percorso); exit(1); }
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0)                            // file vuoto: scrivi l'intestazione
        fprintf(f, "n,M,nan,q01,q05,q10,se_q05,crit,tasso,se_tasso,frac_dhat1\n");
    fprintf(f, "%d,%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n", n, m, nan, q01, q05, q10, se_q05, crit, tasso, se_tasso, frac_dhat1);
    fclose(f);
}