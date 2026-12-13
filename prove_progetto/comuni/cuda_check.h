#pragma once
#include <stdio.h>
#include <chrono>
#include <stdlib.h>

static void HandleError(cudaError_t err, const char *file, int line) {
//Si usa su chiamate CUDA runtime lato host che ritornano un cudaError_t
//Quindi intercetta gli errori che avvengono durante l’esecuzione del kernel
//controlliamo l'esito delle chiamate come cudaMalloc() cudaFree() possono sempre fallire 
    if (err != cudaSuccess) {  // costante predefinita tipo cudaError_t
        printf("%s in %s at line %d\n", cudaGetErrorString(err), file, line);
        exit(EXIT_FAILURE);
    }
}

static inline void checkCUDAError(const char *msg)  {
//Rileva errori nella chiamata/configurazione/lancio di un Kernel es: troppi thread per blocco
    cudaError_t err = cudaGetLastError();
    if( cudaSuccess != err)   {
        fprintf(stderr, "ERRORE CUDA: >%s<: >%s<.  Eseguo: EXIT\n",  msg,  cudaGetErrorString(err) );
        exit(-1);
    }
}

#define HANDLE_ERROR(err) (HandleError(err, __FILE__, __LINE__))

static float elapsed(cudaEvent_t a, cudaEvent_t b) {
    //misurazione tempistiche lato device
    float ms;
    HANDLE_ERROR(cudaEventElapsedTime(&ms, a, b));
    return ms;
}

// restituisce i millisecondi trascorsi dall'istante t0 nell'host
static inline double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0).count();
}