# Modulo A (test ADF): approfondimenti

Dettagli tecnici del modulo A che non sono nella relazione. Comandi in `COMANDI.md` (sezione 5), risultati e grafici nella relazione
e in `prove_progetto/report_statistici/prestazioni-modulo-A.Rmd`.

## 1. Limite di memoria

Una lunghezza n viene **saltata** (con un messaggio) se M·n·sizeof(real) supera 2 GiB (`LIMITE_BYTE`): WSL ha circa 7 GB di RAM,
la GPU 4 GB, e A2 tiene sull'host due copie (replicata e trasposta). In double con M = 10⁵ si elaborano n ≤ 2048, con M = 2·10⁵ n ≤ 1024;
in float rientrano anche n = 4096 (M = 10⁵) e n = 2048 (M = 2·10⁵).

Da A3 in poi sulla GPU servono due buffer da M·n·sizeof(real) (dati e trasposta): prima di allocarli il programma controlla con
`cudaMemGetInfo` che ci sia spazio, altrimenti salta n. Il grid-stride di A4 non toglie questo vincolo: i dati devono stare tutti sulla GPU.

## 2. Double e float sulla GPU

Le versioni CUDA si compilano dalla stessa sorgente in double e in float (`-DUSE_FLOAT`, eseguibili `_float`).

- `comuni/adf.h`: `adf_tau`, `adf_tau_trasp`, le somme (`SommeADF<T>`) e `tau_data_somma` sono template sul tipo T. Con T = float
  **tutto** il calcolo (dati, somme, regressione) è in float; seriale e OpenMP usano sempre T = double.
- `comuni/validazione_gpu.h`: tipo `real` (double, oppure float con `USE_FLOAT`), conversione dei dati letti in `real` (sull'host, fuori dal tempo),
  riferimento `adf_tau` in double sulla CPU sulle 10 000 serie del file, confronto con la GPU
  (errore relativo massimo e mediano, τ fuori tolleranza, d̂ diversi, τ non definiti).
- In double la validazione deve passare (tolleranza 10⁻⁹ relativa + 10⁻¹² assoluta, nessun d̂ diverso), altrimenti il programma esce con codice 1.
  In float si **misura** quanto si sbaglia e quanti d̂ cambiano: il programma stampa e salva, senza fallire.
- I CSV dei τ di CPU e GPU non si confrontano con `cmp`: differiscono negli ultimi decimali (FMA di `nvcc`). Le tabelle di d̂ in double sì
  (da `prove_progetto/`, nessun output = tutto uguale):

```bash
for v in openmp A1 A2 A3 A4; do cmp conteggi_adf/tabella_d_seriale_M10000.csv conteggi_adf/tabella_d_${v}_M10000.csv; done
for M in 100000 200000; do
  for v in openmp A1 A2; do cmp conteggi_adf/tabella_d_seriale_M$M.csv conteggi_adf/tabella_d_${v}_M$M.csv; done
done
```

## 3. A4: la seconda barriera nella trasposta

In A3 ogni blocco usa la tile una volta sola e basta la barriera fra lettura e scrittura. In A4 (grid-stride) la stessa `tile` in shared memory si **riusa** al giro
successivo; senza una seconda `__syncthreads()` alla fine del corpo:

1. il warp 0 finisce di scrivere in uscita la sua parte e passa al giro dopo;
2. comincia a **scrivere nella tile** i dati della tile nuova;
3. il warp 3 sta ancora **leggendo dalla tile** i dati della tile vecchia, e legge valori sbagliati.

È un conflitto *scrittura dopo lettura* (WAR) sulla shared memory: la seconda barriera garantisce che tutti abbiano finito di leggere la tile
prima che qualcuno la riscriva.

**Perché le barriere dentro i cicli sono lecite.** `__syncthreads()` deve essere raggiunta da tutti i thread del blocco, lo stesso numero di volte.
Qui le condizioni dei cicli (`ty < tile_y`, `tx < tile_x`) dipendono solo da `blockIdx`, `gridDim`, m e n, mai da `threadIdx`: tutti i thread
del blocco fanno gli stessi giri. I controlli sui bordi (`if (x < n && ...)`) restano attorno alle sole letture e scritture, le barriere fuori dagli `if`.

**Verifica con `compute-sanitizer --tool racecheck`** (griglia forzata a 2 × 2 perché ogni blocco faccia molti giri, M = 300):

| versione | hazard |
|---|---|
| con la seconda barriera | 0 |
| senza la seconda barriera | 88 errori, tutti sulla scrittura nella tile (`tile[threadIdx.y + j][threadIdx.x] = ...`) |

Con griglia 2 × 2 e M = 10⁴ la tabella di d̂ è identica ad A3 e la validazione in double è a 0; idem con M = 10 007 (non multiplo di 32).

## 4. Come si stimano banda e uso del calcolo

Servono a capire **che cosa limita il kernel**: la memoria (si leggono i dati più lentamente di quanto si potrebbe) o il calcolo
(si fanno le operazioni più lentamente di quanto si potrebbe). Per entrambi si confronta quanto fa il kernel con il massimo teorico della GPU.
Colonne `banda_kernel` e `gflops` di `prestazioni-modulo-A.Rmd` (costanti `PICCO_BANDA`, `PICCO_FP64`, `FLOP_CAMPIONE` nel blocco di setup).

**Banda effettiva del kernel** = byte da leggere / tempo del solo kernel = `M · n · sizeof(real) / t_kernel`.

- Esempio (A2 double, n = 1024): 10⁴ · 1024 · 8 B = 81.9 MB in 4.79 ms → **17.1 GB/s**.
- Picco della memoria, da `cudaDeviceProp`: 2 (due trasferimenti per ciclo) × 6001 MHz × 128 bit / 8 = **192 GB/s**. 17.1 / 192 ≈ 9%.
- Limiti: conta i byte *utili* una volta sola (le scritture dei τ, 160 KB, sono trascurabili); non è il traffico reale della DRAM.
  In A1, con accessi non coalesced, la DRAM trasferisce settori da 32 byte usandone 8: il traffico reale è maggiore. Per misurarlo servirebbe Nsight Compute.

**Uso del calcolo in double** = operazioni al secondo del kernel / massimo della GPU in double.

1. **Operazioni per campione (21)**, contate a mano nel ciclo di `adf_tau` (`comuni/adf.h`), per ogni t:
   - livello 0: `y_0 = x[t] - x_past` (1) + 5 somme (2 addizioni + 3 moltiplicazioni con addizione = 8) → **9**;
   - livello 1: `x_past_past = x_past - x[t-2]` (1) + `y_1 = x[t] - 2*x_past + x[t-2]` (3) + 5 somme (8) → **12**;
   - totale **21**. Le operazioni fuori dal ciclo (calcolo di τ dalle somme) sono trascurabili.
2. **Operazioni al secondo del kernel** = `M · n · 21 / t_kernel`. Esempio (A2 double, n = 8192): 10⁴ · 8192 · 21 ≈ 1.72·10⁹ operazioni
   in 29.63 ms → **58 GFLOP/s**.
3. **Massimo della GPU**: 14 SM × 64 core × 2 (una FMA = moltiplicazione + addizione = 2 operazioni) × 1.515 GHz ≈ 2700 GFLOP/s in float;
   in double la GTX 1650 va a 1/32 → **circa 85 GFLOP/s**.
4. **Rapporto**: 58 / 85 ≈ **68%**. Al variare di n: 46-69% per A2, 33-58 GFLOP/s (39-68%) per A1.

Limiti della stima: il conteggio è fatto sul sorgente, non misurato; `nvcc` fonde moltiplicazioni e somme in FMA (le operazioni restano 21,
le istruzioni sono meno); il picco usa la frequenza di boost, che sotto carico può essere più bassa. La percentuale è quindi indicativa.

**Lettura (A2 in double).** Calcolo al 46-69% del massimo, memoria sotto il 12%: il collo di bottiglia più probabile è il **calcolo in double**,
non la memoria. Questo spiega perché la coalescenza (A2) non cambia il kernel fino a n = 2048.

**Perché si misura anche in float.** È la verifica dell'ipotesi: se il limite è il double, lo stesso codice in float (`-DUSE_FLOAT`,
GPU 32 volte più veloce in float) deve accelerare molto; se il limite fosse la memoria, cambierebbe al più di 2 volte (byte dimezzati).
Risultato: kernel A2 circa 10 volte più veloce in float, una sola decisione su d̂ diversa su 70 000 serie.
Ipotesi confermata, e da allora ogni versione si misura in entrambe le precisioni. In float il calcolo smette di nascondere la memoria:
A1 float non migliora e A2 float diventa circa 30 volte più veloce di A1 float (effetto pieno della coalescenza).