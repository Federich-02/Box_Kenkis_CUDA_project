# Prestazioni del modulo A (test ADF)

## 0. Come rieseguire le misure

Tutti i comandi si lanciano da `prove_progetto/`; le cartelle `conteggi_adf/` e `risultati_tempi/` devono esistere, i dataset
`dataset_serie_generate/ar_M10000_n*.bin/.meta` devono essere già generati (`01_generazione_serie.md`).

### 0.1 Numero di serie M

I quattro programmi del modulo A (`analisi_adf_seriale`, `analisi_adf_openmp`, `analisi_adf_A1`, `analisi_adf_A2`) prendono
un solo argomento facoltativo, **M = numero di serie da elaborare** (predefinito 10 000). Le lunghezze sono sempre le 7 del dataset.

- **Replica.** I file su disco contengono sempre 10 000 serie (`M_FILE`). Se M > 10 000, `replica()` (in `comuni/generazione_serie.h`)
  copia in memoria le serie del file fino ad averne M (serie k = serie k mod 10 000), in un unico buffer contiguo; se M < 10 000 prende le prime M.
  Le copie sono vere copie in memoria (indirizzi diversi), non indici in loop: altrimenti per n piccolo il file intero starebbe in cache
  e si misurerebbe la cache invece della memoria.
- **Controllo di correttezza gratuito:** con M multiplo di 10 000 la tabella di d̂ è esattamente M / 10 000 volte quella con M = 10 000.
  Le frazioni statistiche non diventano più precise: le serie distinte restano 10 000.
- **Limite di memoria.** Una lunghezza n viene **saltata** (con un messaggio) se M·n·8 byte supera 2 GiB (`LIMITE_BYTE`): WSL ha circa 7 GB di RAM,
  la GPU 4 GB, e A2 tiene sull'host due copie (replicata e trasposta). Esempi: con M = 10⁵ si elaborano n ≤ 2048, con M = 2·10⁵ n ≤ 1024.
  Le lunghezze maggiori richiedono l'elaborazione a lotti (A6).

### 0.2 Double e float sulla GPU

A1 e A2 si compilano dalla stessa sorgente in due versioni: double (`analisi_adf_A1`, `analisi_adf_A2`) e float
(`analisi_adf_A1_float`, `analisi_adf_A2_float`, compilati con `-DUSE_FLOAT`).

- `comuni/adf.h`: `adf_tau`, `adf_tau_trasp`, le somme (`SommeADF<T>`) e `tau_data_somma` sono template sul tipo T. Con T = float
  **tutto** il calcolo (dati, somme, regressione) è in float; seriale e OpenMP usano sempre T = double (risultati identici byte per byte a prima).
- `comuni/validazione_gpu.h`: tipo `real` (double, oppure float con `USE_FLOAT`), conversione dei dati letti in `real` (sull'host, fuori dal tempo),
  riferimento `adf_tau` in double sulla CPU calcolato sulle 10 000 serie del file prima della conversione, e confronto con la GPU
  (errore relativo massimo e mediano, τ fuori tolleranza, d̂ diversi, τ non definiti).
- In double la validazione deve passare (tolleranza 10⁻⁹ relativa + 10⁻¹² assoluta, nessun d̂ diverso), altrimenti il programma esce con codice 1.
  In float si **misura** quanto si sbaglia e quanti d̂ cambiano: il programma stampa e salva, senza fallire.
- Il limite di memoria usa la dimensione del tipo: in float con M = 10⁵ rientra anche n = 4096, con M = 2·10⁵ anche n = 2048.

### 0.3 Comandi

```bash
make                                    # compila tutto (g++ e nvcc), in release
./analisi_adf_seriale [M]               # riferimento; es. ./analisi_adf_seriale 100000
./analisi_adf_openmp  [M]               # 3 schedule x T = 1, 2, 4, 6, 8, 12: il piu' lungo (qualche minuto con M = 10^5)
./analisi_adf_A1      [M]               # CUDA, layout [serie][t]; stampa la validazione GPU/CPU per ogni n
./analisi_adf_A2      [M]               # CUDA, layout [t][serie]
./analisi_adf_A1_float [M]              # come A1, GPU in float: stampa e salva gli errori rispetto alla CPU in double
./analisi_adf_A2_float [M]              # come A2, GPU in float
./analisi_adf_A3[_float] [M]            # trasposta sulla GPU (tile in shared memory)
./analisi_adf_A4[_float] [M]            # A3 + memoria pinned + grid-stride loop nei due kernel

# tutte le versioni per piu' valori di M (stesso M per tutte, per poter confrontare)
for M in 10000 100000 200000; do
  ./analisi_adf_seriale $M && ./analisi_adf_openmp $M && ./analisi_adf_A1 $M && ./analisi_adf_A2 $M \
    && ./analisi_adf_A1_float $M && ./analisi_adf_A2_float $M
done

# controllo: per ogni M la tabella di d-hat deve essere identica a quella del seriale (nessun output = tutto uguale)
for M in 10000 100000 200000; do
  for v in openmp A1 A2; do cmp conteggi_adf/tabella_d_seriale_M$M.csv conteggi_adf/tabella_d_${v}_M$M.csv; done
done
```

- A1 e A2 stampano per ogni n l'errore relativo GPU/CPU (massimo e mediano) e il numero di τ fuori tolleranza e di d̂ diversi:
  in double devono essere 0, altrimenti escono con codice 1 e il `&&` ferma il ciclo. Le tabelle float non si confrontano con `cmp`:
  qualche d̂ può cambiare (sezione 5).
- Il confronto dei CSV dei τ (`conteggi_staz_…`) tra CPU e GPU non si fa con `cmp`: differiscono negli ultimi decimali (FMA di `nvcc`).
- Le misure vanno prese a macchina scarica e con il portatile collegato alla corrente. Il report R
  (`report_statistici/prestazioni-modulo-A.Rmd`) legge i CSV da `../risultati_tempi/`.

## 1. Riferimenti CPU

| n | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|---|---|
| seriale (ms) | 3.39 | 6.94 | 14.37 | 29.28 | 54.19 | 106.46 | 215.27 |
| OpenMP `guided`, T = 8 (ms) | 0.75 | 1.61 | 3.01 | 6.23 | 11.64 | 22.78 | 49.29 |

Il seriale costa circa 2.6-2.8 ns per campione (lineare in n). Scelta della configurazione OpenMP di riferimento (`guided`, T = 8):
`04_pseudocodice_adf_seriale.md`, sezione 7.

## 2. A1: un thread per serie, layout `[serie][t]`

Sorgente `prove_progetto/modulo_A/A1_stazionario.cu` (programma `analisi_adf_A1`, `make analisi_adf_A1`).

- **Kernel:** il thread i calcola `adf_tau` sulla serie i (la stessa funzione del seriale, marcata `__host__ __device__`) e scrive τ₀, τ₁.
  256 thread per blocco, 40 blocchi. d̂, conteggi e CSV sull'host.
- **Accessi:** allo stesso passo t i 32 thread di un warp leggono indirizzi distanti n·8 byte: **non coalesced**, ogni thread usa una linea di cache diversa.
- **Memoria host paginabile** (`malloc` di `lettura_file`); pinned e stream sono rimandati ad A6 per isolare il loro effetto.
- **Tempi:** con eventi CUDA, `A1_kernel` (solo kernel) e `A1_totale` (copia H→D dei dati + kernel + copia D→H dei τ). `cudaMalloc` fuori dal tempo; `cudaFree(0)` iniziale per creare il contesto.
- **Validazione:** per ogni n, `adf_tau` sulla CPU su tutte le 10 000 serie: errore relativo massimo 4.8·10⁻¹², nessun τ fuori tolleranza (10⁻⁹ relativa + 10⁻¹² assoluta),
  nessun d̂ diverso; `tabella_d_A1.csv` identica al seriale (`cmp`). Il CSV dei τ differisce negli ultimi decimali (FMA di `nvcc`): con la GPU il confronto dei τ va fatto con tolleranza.
  `compute-sanitizer` memcheck: 0 errori, 0 byte persi.

## 3. A2: layout `[t][serie]`, accessi coalesced

Sorgente `prove_progetto/modulo_A/A2_stazionario.cu` (programma `analisi_adf_A2`). Stesso kernel di A1, ma l'host traspone i dati in `[t][serie]`
prima della copia (fuori dagli eventi CUDA; dal 05/12 la trasposta si ripete a ogni ripetizione su un buffer già allocato e il suo tempo si salva
a parte come `A2_trasp_host`, vedi 6.3) e il thread i chiama `adf_tau_trasp(&dati[i], n, m)`, che legge `x[t*m]`: allo stesso passo t
i 32 thread di un warp leggono 32 double consecutivi (**coalesced**). Validazione come A1: τ entro tolleranza su tutte le serie, tabella di d̂ identica al seriale.

**Lettura.**

- **Fino a n = 2048 la coalescenza non cambia nulla** (A1/A2 = 0.97-1.01). Anche A2 legge a 15-22 GB/s, meno del 12% del picco di 192 GB/s:
  il kernel non è limitato dalla memoria. La stima del calcolo in double dà il 46-69% del picco FP64: il limite più probabile è il **calcolo
  in double** (1/32 del float sulla GTX 1650).
- **Per n = 4096 e 8192 A2 è 1.75 volte più veloce**: il salto di A1 sparisce, il costo per campione resta a 0.36 ns.
- **Il totale resta dominato dalla copia H→D** (68-79%).
- **Ipotesi poi confermata (sezione 5):** in float il calcolo costa circa 32 volte meno e la memoria torna a pesare; lì A1 contro A2 mostra
  l'effetto pieno della coalescenza.
- Il calo del costo per campione tra n = 1024 e 2048 (0.47 → 0.36 ns), presente sia in A1 sia in A2, si spiega con la GPU non piena:
  con M ≥ 10⁵ il costo è 0.34-0.36 ns per ogni n (sezione 4).

## 4. Al variare di M (double)

Un lancio per M = 10⁴, 10⁵, 2·10⁵ (tabelle e grafici: report, sezione 5). Tutte le tabelle di d̂ coincidono con il seriale.

- **Seriale e OpenMP** hanno costo per campione quasi costante in M (circa 2.5-2.8 e 0.5-0.6 ns): 10 000 iterazioni bastano già a 12 thread.
- **A2 (kernel) satura la GPU con M ≥ 10⁵**: 0.34-0.36 ns per campione per ogni n, speedup sul seriale circa 7.3-7.8.
- **A1 diventa irregolare con M grande**: in alcune combinazioni lo speedup del kernel crolla a circa 2.6 (M = 10⁵ con n = 512 e 2048,
  M = 2·10⁵ con n = 1024); A2 fino a circa 2.8 volte più veloce di A1. Causa delle singole combinazioni non verificata.
- **Con i trasferimenti** A1 e A2 restano a 1.3-2.2 volte il seriale, sotto OpenMP: la copia H→D (circa 8 GB/s) domina.
- **OpenMP con M grande preferisce T = 12** (`guided`: speedup mediano circa 5, minimo sopra 4.4): l'instabilità di T = 12 con M = 10⁴
  veniva dai tempi troppo brevi delle serie corte. Per i confronti con M grande il riferimento CPU è `guided` con T = 12.


## 5. A3: trasposta sulla GPU (shared memory, barriera, padding)

Sorgente `prove_progetto/modulo_A/A3_stazionario.cu` (programmi `analisi_adf_A3`, `analisi_adf_A3_float`). I dati si copiano sulla GPU **nel layout
del file** `[serie][t]`; un kernel li traspone in `[t][serie]` in un secondo buffer, poi il kernel ADF è quello di A2. Tre tempi per ripetizione:
`A3_trasp` (solo trasposta), `A3_kernel` (solo ADF), `A3_totale` (copia H→D + trasposta + ADF + copia D→H).
Sulla GPU servono due buffer da M·n·sizeof(real): prima di allocarli il programma controlla con `cudaMemGetInfo` che ci sia spazio, altrimenti salta n.

## 6. A4: memoria pinned e grid-stride loop

Sorgente `prove_progetto/modulo_A/A4_stazionario.cu` (programmi `analisi_adf_A4`, `analisi_adf_A4_float`). Stessi kernel di A3 con due cambiamenti:

- **memoria host pinned** (`cudaHostAlloc`) per i dati e per τ₀, τ₁: la copia H→D non passa più dal buffer intermedio del driver;
  si misura a parte con due eventi (`A4_h2d`) per avere la banda e il rapporto calcolo / copia che decide se usare gli stream;
- **grid-stride loop** in entrambi i kernel: la griglia ha una dimensione fissa e non dipende più da M.

Il grid-stride **non** toglie il controllo sulla memoria: i dati devono ancora stare tutti sulla GPU (due buffer, `cudaMemGetInfo`).
Rende però il kernel indipendente dalla griglia, ed è la base del loop sui blocchi di serie (stessa griglia per blocchi di dimensione qualsiasi).

### 6.3 La barriera interna

In A3 ogni blocco usa la tile una volta sola e basta la barriera fra lettura e scrittura. In A4 la stessa `tile` in shared memory si **riusa** al giro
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

### 7 Come si stimano banda e uso del calcolo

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
Risultato (sezione 5): kernel A2 circa 10 volte più veloce in float, una sola decisione su d̂ diversa su 70 000 serie.
Ipotesi confermata, e da allora ogni versione si misura in entrambe le precisioni. In float il calcolo smette di nascondere la memoria:
A1 float non migliora e A2 float diventa circa 30 volte più veloce di A1 float (effetto pieno della coalescenza).