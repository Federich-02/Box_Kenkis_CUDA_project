#pragma once
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

#define NCLASSI    10
#define BURN       500
#define PMAX_VERO  5
#define PI         3.14159265358979323846
static inline const uint64_t SEED_BASE = 133; //seme comune di generazione


typedef struct {
    char     magic[8];
    uint32_t version, m, n, bytes;
    uint64_t seed;
} Header;
static_assert (sizeof(Header) == 32, "padding inatteso in Header");

typedef struct {
    int32_t p, d;
    double  phi[PMAX_VERO];
} Meta;
static_assert (sizeof(Meta) == 48, "padding inatteso in Meta");

typedef struct { uint64_t s; double riserva; int ha_riserva; } Rng;

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static inline void rng_init(Rng *r, uint64_t seed) {
    uint64_t x = seed;
    r->s = splitmix64(&x);
    if (r->s == 0) r->s = 0x9E3779B97F4A7C15ULL;
    r->ha_riserva = 0;
}
static inline uint64_t rng_next(Rng *r) {
    uint64_t x = r->s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    r->s = x;
    return x * 0x2545F4914F6CDD1DULL;
}
static inline double rng_u01(Rng *r) {
    return ((rng_next(r) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}
static inline double rng_uniforme(Rng *r, double a, double b) {
    return a + (b - a) * rng_u01(r);
}
static inline double rng_normale(Rng *r) {          // Box-Muller con riserva
    if (r->ha_riserva) { r->ha_riserva = 0; return r->riserva; }
    double u1 = rng_u01(r), u2 = rng_u01(r);
    double R = sqrt(-2.0 * log(u1)), th = 2.0 * PI * u2;
    r->riserva = R * sin(th);
    r->ha_riserva = 1;
    return R * cos(th);
}

static inline void pacf_to_phi(int p, const double *pacf, double *phi) {
    double tmp[PMAX_VERO + 1];
    for (int k = 1; k <= p; k++) {
        for (int j = 1; j < k; j++) tmp[j] = phi[j] - pacf[k] * phi[k - j];
        tmp[k] = pacf[k];
        for (int j = 1; j <= k; j++) phi[j] = tmp[j];
    }
}

static inline void generazione_serie(int n, int indice, uint64_t seed_base, double *out, Meta *meta) {
    Rng r;
    rng_init(&r, seed_base + (uint64_t)indice);
    int cls = indice % NCLASSI;
    int p = cls / 2 + 1;                      // 1..5
    int d = cls % 2;                          // 0 oppure 1


    double pacf[PMAX_VERO + 1], phi[PMAX_VERO + 1];
    double somma;

    do {                                      // rigetto: ripete finché la serie d=0 è troppo vicina a radice unitaria
        for (int k = 1; k < p; k++) pacf[k] = rng_uniforme(&r, -0.7, 0.7);
        double segno = (rng_u01(&r) < 0.5) ? -1.0 : 1.0;
        pacf[p] = segno * rng_uniforme(&r, 0.3, 0.7);
        pacf_to_phi(p, pacf, phi);
        somma = 0.0;
        for (int j = 1; j <= p; j++) somma += phi[j];
    } while (d == 0 && somma > 0.9);

    int N = n + BURN;                         // AR(p) con burn-in
    double *x = (double *)malloc((size_t)N * sizeof(double));  //buffer x[N] che deve essere privato per ogni thread
    if (!x) { fprintf(stderr, "malloc fallita\n"); exit(1); }
    for (int t = 0; t < N; t++) {
        double s = rng_normale(&r);           // innovazione, sigma = 1
        int jmax = (p < t) ? p : t;
        for (int j = 1; j <= jmax; j++) s += phi[j] * x[t - j];
        x[t] = s;
    }
    for (int t = 0; t < n; t++) out[t] = x[t + BURN];
    free(x);

    if (d == 1)                               // integrazione
        for (int t = 1; t < n; t++) out[t] += out[t - 1];

    meta->p = p; meta->d = d;
    for (int j = 0; j < PMAX_VERO; j++) meta->phi[j] = (j < p) ? phi[j + 1] : 0.0;
    
}

static inline void scrittura_file(int n, uint64_t seed_base,
                           const char *nome_dati, const double *dati,
                           const char *nome_meta, const Meta *meta, int m_iter) {
    Header h; memset(&h, 0, sizeof h);
    memcpy(h.magic, "ARSERIE", 8);
    h.version = 1; h.m = m_iter; h.n = n; h.bytes = 8; h.seed = seed_base;

    FILE *f = fopen(nome_dati, "wb");
    if (!f) { perror("fopen dati"); exit(1); }
    size_t tot = (size_t)m_iter * n;
    if (fwrite(&h, sizeof h, 1, f) != 1) { perror("header"); exit(1); }
    if (fwrite(dati, sizeof(double), tot, f) != tot) { perror("dati"); exit(1); }
    fclose(f);

    FILE *g = fopen(nome_meta, "wb");
    if (!g) { perror("fopen meta"); exit(1); }
    if (fwrite(meta, sizeof(Meta), m_iter, g) != (size_t)m_iter) { perror("meta"); exit(1); }
    fclose(g);
}

// Legge un file .bin: riempie *h con l'intestazione e restituisce i dati, layout [serie][t].
// Il buffer va liberato con free() da chi chiama.
static inline double *lettura_file(const char *nome_dati, Header *h) {
    FILE *f = fopen(nome_dati, "rb");
    if (!f) { perror(nome_dati); exit(1); }
    if (fread(h, sizeof *h, 1, f) != 1) { fprintf(stderr, "%s: intestazione incompleta\n", nome_dati); exit(1); }

    // controllo del formato, prima di usare m e n
    if (memcmp(h->magic, "ARSERIE", 8) != 0) { fprintf(stderr, "%s: magic errato\n", nome_dati); exit(1); }
    if (h->version != 1) { fprintf(stderr, "%s: versione %u non supportata\n", nome_dati, h->version); exit(1); }
    if (h->bytes != sizeof(double)) { fprintf(stderr, "%s: elementi da %u byte, attesi 8\n", nome_dati, h->bytes); exit(1); }
    if (h->m == 0 || h->n == 0) { fprintf(stderr, "%s: m o n nullo\n", nome_dati); exit(1); }

    size_t tot = (size_t)h->m * h->n;
    double *dati = (double *)malloc(tot * sizeof(double));
    if (!dati) { fprintf(stderr, "allocazione fallita (m=%u, n=%u)\n", h->m, h->n); exit(1); }
    if (fread(dati, sizeof(double), tot, f) != tot) { fprintf(stderr, "%s: dati incompleti\n", nome_dati); exit(1); }
    if (fgetc(f) != EOF) { fprintf(stderr, "%s: file piu' lungo del previsto\n", nome_dati); exit(1); }
    fclose(f);
    return dati;
}

// Legge un file .meta: m record Meta da 48 byte, senza intestazione (m si prende da Header.m del .bin).
// Il buffer va liberato con free() da chi chiama.
static inline Meta *lettura_meta(const char *nome_meta, uint32_t m) {
    FILE *f = fopen(nome_meta, "rb");
    if (!f) { perror(nome_meta); exit(1); }

    Meta *meta = (Meta *)malloc((size_t)m * sizeof(Meta));
    if (!meta) { fprintf(stderr, "allocazione fallita (meta, m=%u)\n", m); exit(1); }

    // dimensione attesa: esattamente m * 48 byte
    if (fread(meta, sizeof(Meta), m, f) != m) { fprintf(stderr, "%s: meno di %u record\n", nome_meta, m); exit(1); }
    if (fgetc(f) != EOF) { fprintf(stderr, "%s: piu' di %u record\n", nome_meta, m); exit(1); }
    fclose(f);

    // p e d si usano come indici: controllo che siano validi (p = 0 per i random walk)
    for (uint32_t i = 0; i < m; i++) {
        if (meta[i].p < 0 || meta[i].p > PMAX_VERO || meta[i].d < 0 || meta[i].d > 1) {
            fprintf(stderr, "%s: record %u non valido (p=%d, d=%d)\n", nome_meta, i, meta[i].p, meta[i].d);
            exit(1);
        }
    }
    return meta;
}


static inline void generazione_rw(int n, int indice, uint64_t seed_base, double *out, Meta *meta) {
    Rng r;
    rng_init(&r, seed_base + (uint64_t)indice);
    out[0] = 0.0;
    for (int t = 1; t < n; t++)
        out[t] = out[t - 1] + rng_normale(&r);
    memset(meta, 0, sizeof *meta);   // p = 0, phi = 0
    meta->d = 1;
}

// Replica in memoria le m_file serie lette dal file fino ad averne m (serie k = serie k % m_file).
// Se m < m_file prende solo le prime m. Libera il buffer di ingresso e restituisce quello nuovo.
static inline void *replica(void *src, size_t byte_serie, int m_file, int m) {
    char *out = (char *)malloc((size_t)m * byte_serie);
    if (!out) { fprintf(stderr, "allocazione fallita (replica, m=%d)\n", m); exit(1); }
    for (int inizio = 0; inizio < m; inizio += m_file) {
        const int quante = (m - inizio < m_file) ? m - inizio : m_file;   // l'ultima copia puo' essere parziale
        memcpy(out + (size_t)inizio * byte_serie, src, (size_t)quante * byte_serie);
    }
    free(src);
    return out;
}