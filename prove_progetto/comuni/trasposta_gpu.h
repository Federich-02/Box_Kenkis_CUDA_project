// Trasposta sulla GPU da [serie][t] a [t][serie] con tile 32 x 32 in shared memory (padding 32 x 33) e grid-stride sulle tile.
// Usata da A4 e B3. Richiede il tipo real (validazione_gpu.h) e si compila solo con nvcc.
#pragma once
#include "validazione_gpu.h"

#define TILE_DIM 32
#define BLOCK_ROWS 8

// griglia massima della trasposta (in tile). Test del grid-stride (molti giri per blocco):
// nvcc -O3 -lineinfo -arch=sm_75 -DGX=2 -DGY=2 modulo_A/A4_stazionario.cu -o a4_test && compute-sanitizer --tool racecheck ./a4_test 300
#ifndef GX
#define GX 32   //dimensione x della griglia (tile lungo t)
#endif
#ifndef GY
#define GY 512  //dimensione y della griglia (tile lungo le serie)
#endif


// dati: m righe (serie) x n colonne (t), layout [serie][t]  ->  dati_trasp: n righe (t) x m colonne (serie), layout [t][serie]
// blocco 32 x 8: ogni thread copia 4 elementi della tile 32 x 32
static __device__ void trasposta_tile(const real *dati, real *dati_trasp, int m, int n, int tx, int ty){
    __shared__ real tile[TILE_DIM][TILE_DIM + 1];       // colonna di padding: bank diversi lungo le colonne
    int x = tx * TILE_DIM + threadIdx.x;        // colonna in ingresso = t
    int y = ty * TILE_DIM + threadIdx.y;        // riga in ingresso = serie
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS)
        if (x < n && y + j < m)
            tile[threadIdx.y + j][threadIdx.x] = dati[(size_t)(y + j) * n + x];
    __syncthreads();                                    // fuori dagli if: tutti i thread del blocco ci arrivano
    x = ty * TILE_DIM + threadIdx.x;            // colonna in uscita = serie
    y = tx * TILE_DIM + threadIdx.y;            // riga in uscita = t
    for (int j = 0; j < TILE_DIM; j += BLOCK_ROWS)
        if (x < m && y + j < n) //ruoli dei bordi invertiti in scrittura
            dati_trasp[(size_t)(y + j) * m + x] = tile[threadIdx.x][threadIdx.y + j];
}

static __global__ void trasposta_loop(const real *dati, real *dati_trasp, int m, int n){
    const int tile_y = (m + TILE_DIM -1) / TILE_DIM;
    const int tile_x = (n + TILE_DIM -1) / TILE_DIM;
    //grid stride loop: Ogni blocco elabora una tile, poi salta avanti di gridDim
    for (int ty = blockIdx.y; ty < tile_y; ty += gridDim.y) {
        for (int tx = blockIdx.x; tx < tile_x; tx += gridDim.x) {
            trasposta_tile(dati,dati_trasp,m,n,tx,ty);
            //lecita perchè i thread del blocco fanno lo stesso numero di iterazioni, le condizioni ty < tile_y e tx < tile_x dipendono da blockIdx, gridDim
            __syncthreads(); 
        }
    }
}
