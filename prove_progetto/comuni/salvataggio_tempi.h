#pragma once
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#define REP 10

static inline double now_sec(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static inline void salva_tempo(const char *percorso, const char *versione,
                        int m, int n, int threads, const char *schedule,
                        int rep, double sec) {
    //scrive in append sul file
    FILE *f = fopen(percorso, "a");               // "a" = append
    if (!f) { perror("fopen tempi"); exit(1); }
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0)                            // file vuoto: scrivi l'intestazione
        fprintf(f, "versione,M,n,threads,schedule,rep,tempo_s\n");
    fprintf(f, "%s,%d,%d,%d,%s,%d,%.6f\n", versione, m, n, threads, schedule, rep, sec);
    fclose(f);
}

static inline void salva_tempo_cuda(const char *percorso, const char *versione, int m, int n, int threads, int blocks,
                        int rep, double sec) {
    //scrive in append sul file
    FILE *f = fopen(percorso, "a");               // "a" = append
    if (!f) { perror("fopen tempi cuda"); exit(1); }
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0)                            // file vuoto: scrivi l'intestazione
        fprintf(f, "versione,M,n,threads,blocks,rep,tempo_s\n");
    fprintf(f, "%s,%d,%d,%d,%d,%d,%.6f\n", versione, m, n, threads, blocks, rep, sec);
    fclose(f);
}
