#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <unistd.h>
#include <sys/wait.h>
#include "../comuni/generazione_serie.h"
#include "../comuni/adf.h"

// ---- adf_tau ----

// valori di riferimento calcolati con una regressione ai minimi quadrati indipendente
static bool test_adf_tau(void) {
    const double x[10] = {0, 1, 0.5, 2, 1.5, 3, 2, 4, 3.5, 5};
    const double tau0_atteso = -0.8817015445463929, tau1_atteso = -18.044710504222785;
    AdfOut r = adf_tau(x, 10);
    printf("tau0=%.12f (atteso %.12f), tau1=%.12f (atteso %.12f)\n", r.tau0, tau0_atteso, r.tau1, tau1_atteso);
    return fabs(r.tau0 - tau0_atteso) < 1e-9 && fabs(r.tau1 - tau1_atteso) < 1e-9;
}

// tau1 della serie deve coincidere con tau0 della serie differenziata (una serie per classe)
static bool test_differenziazione(void) {
    const int n = 512;
    double x[n], dx[n - 1];
    for (int k = 0; k < NCLASSI; k++) {
        Meta meta;
        generazione_serie(n, k, SEED_BASE, x, &meta);
        for (int t = 1; t < n; t++) dx[t - 1] = x[t] - x[t - 1];
        double a = adf_tau(x, n).tau1, b = adf_tau(dx, n - 1).tau0;
        if (!(fabs(a - b) < 1e-9 * fabs(b))) {
            printf("classe %d: tau1=%.12f, tau0 della serie differenziata=%.12f\n", k, a, b);
            return false;
        }
    }
    return true;
}

// ---- lettura dei file ----

static const int MT = 20, NT = 64;          // dataset piccolo usato dai test
static char dir_tmp[] = "/tmp/test_adf_XXXXXX";
static char f_bin[64], f_meta[64], f_rotto[64];

static void scrivi(const char *nome, const char *b, size_t len) {
    FILE *f = fopen(nome, "wb");
    if (!f || fwrite(b, 1, len, f) != len) { perror(nome); exit(1); }
    fclose(f);
}

static bool test_lettura_valida(void) {
    double *dati = (double *)malloc((size_t)MT * NT * sizeof(double));
    Meta   *meta = (Meta *)calloc(MT, sizeof(Meta));
    if (!dati || !meta) { fprintf(stderr, "allocazione fallita\n"); exit(1); }
    for (int k = 0; k < MT; k++) generazione_serie(NT, k, SEED_BASE, &dati[(size_t)k * NT], &meta[k]);
    scrittura_file(NT, SEED_BASE, f_bin, dati, f_meta, meta, MT);

    Header h;
    double *dati2 = lettura_file(f_bin, &h);
    Meta   *meta2 = lettura_meta(f_meta, h.m);
    bool ok = h.m == (uint32_t)MT && h.n == (uint32_t)NT && h.seed == SEED_BASE
           && memcmp(dati, dati2, (size_t)MT * NT * sizeof(double)) == 0
           && memcmp(meta, meta2, MT * sizeof(Meta)) == 0;
    free(dati); free(meta); free(dati2); free(meta2);
    return ok;
}

// Le funzioni di lettura chiamano exit(1) in caso di errore: si eseguono in un processo figlio
// e si controlla che termini con codice 1.
static bool rifiuta(const char *nome, bool e_meta) {
    fflush(stdout); fflush(stderr);
    pid_t pid = fork();
    if (pid < 0) { perror("fork"); exit(1); }
    if (pid == 0) {
        if (!freopen("/dev/null", "w", stderr)) _exit(2);   // messaggi di errore attesi: non mostrarli
        Header h;
        if (e_meta) lettura_meta(nome, MT); else lettura_file(nome, &h);
        _exit(0);                                           // letto senza errori: il file non e' stato rifiutato
    }
    int stato;
    if (waitpid(pid, &stato, 0) != pid) { perror("waitpid"); exit(1); }
    return WIFEXITED(stato) && WEXITSTATUS(stato) == 1;
}

// copia il file valido, lo altera (byte in posizione pos, oppure lunghezza +delta) e verifica che sia rifiutato
static bool rifiuta_alterato(bool e_meta, long pos, char valore, int delta) {
    char b[32 + 20 * 64 * 8 + 1] = {0};
    FILE *f = fopen(e_meta ? f_meta : f_bin, "rb");
    if (!f) { perror("fopen"); exit(1); }
    size_t len = fread(b, 1, sizeof b - 1, f);
    fclose(f);
    if (pos >= 0) b[pos] = valore;
    scrivi(f_rotto, b, len + delta);
    return rifiuta(f_rotto, e_meta);
}

static int esegui(const char *nome, bool ok) {
    printf("[%s] %s\n", ok ? "OK" : "ERRORE", nome);
    return ok ? 0 : 1;
}

int main(void) {
    int errori = 0;
    errori += esegui("adf_tau sul vettore di riferimento", test_adf_tau());
    errori += esegui("tau1 = tau0 della serie differenziata", test_differenziazione());

    if (!mkdtemp(dir_tmp)) { perror("mkdtemp"); return 1; }
    snprintf(f_bin,   sizeof f_bin,   "%s/ok.bin",  dir_tmp);
    snprintf(f_meta,  sizeof f_meta,  "%s/ok.meta", dir_tmp);
    snprintf(f_rotto, sizeof f_rotto, "%s/rotto",   dir_tmp);

    errori += esegui("lettura di .bin e .meta validi",  test_lettura_valida());
    errori += esegui(".bin inesistente rifiutato",      rifiuta("/nonesiste", false));
    errori += esegui(".bin magic errato rifiutato",     rifiuta_alterato(false, 0, 'X', 0));
    errori += esegui(".bin versione errata rifiutata",  rifiuta_alterato(false, 8, 2, 0));
    errori += esegui(".bin bytes errato rifiutato",     rifiuta_alterato(false, 20, 4, 0));
    errori += esegui(".bin troncato rifiutato",         rifiuta_alterato(false, -1, 0, -1));
    errori += esegui(".bin troppo lungo rifiutato",     rifiuta_alterato(false, -1, 0, 1));
    errori += esegui(".meta inesistente rifiutato",     rifiuta("/nonesiste", true));
    errori += esegui(".meta troncato rifiutato",        rifiuta_alterato(true, -1, 0, -1));
    errori += esegui(".meta troppo lungo rifiutato",    rifiuta_alterato(true, -1, 0, 1));
    errori += esegui(".meta con p = 9 rifiutato",       rifiuta_alterato(true, 48, 9, 0));

    remove(f_bin); remove(f_meta); remove(f_rotto); rmdir(dir_tmp);
    return errori ? 1 : 0;
}
