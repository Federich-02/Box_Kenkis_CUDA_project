# Progetto CUDA + serie temporali: struttura e passi da svolgere

Corso: Programmazione su architetture parallele (Università di Udine, A.A. 2025/26). Riepilogo di tutte le decisioni prese finora e di ciò che resta da fare.
## 1. Hardware e ambiente

| | |
|---|---|
| GPU | NVIDIA GeForce GTX 1650 laptop: compute capability 7.5 (`sm_75`), 14 SM, 4 GB di VRAM (4 294 639 616 byte), clock 1515 MHz |
| Limiti da `querydevice` | 1024 thread per block, dimensioni block (1024, 1024, 64), warp da 32, 48 KB di shared memory per SM/block, 65 536 registri per SM, 64 KB di memoria costante, `deviceOverlap` abilitato (copie sovrapponibili al calcolo), timeout dei kernel attivo |
| CPU | Intel Core i7-10750H: 6 core fisici, 12 thread logici, L3 12 MiB |
| Sistema | Windows 11 con WSL2 Ubuntu 22.04, VS Code in modalità WSL, CUDA Toolkit 12.6 (driver NVIDIA solo su Windows) |
| Compilatori | `g++ -O2 -std=c++17` (host), `nvcc -O2 -arch=sm_75` (CUDA, con `-Xcompiler -fopenmp` per OpenMP host) |

Conseguenze della cc 7.5: niente `__reduce_add_sync` (richiede cc ≥ 8.0), si usano gli shuffle di warp; niente Tensor Core utili; il `double` è molto più lento del `float`.

### Struttura del repository

| percorso | contenuto |
|---|---|
| `prove_progetto/` | codice del progetto: `comuni/` (header), `generazione/`, `modulo_A/` (A0-A4), `modulo_B/` (B0-B7), `test/`, `report_statistici/` (R Markdown), `Makefile`, dataset e CSV (elenco in `01_generazione_serie.md`) |
| `test_cuda/` | prove CUDA |
| `docs/` | questa documentazione |
| `strumenti_supporto.md`, `guida.md`, `README.md`, `bozza_makefile` | appunti di setup (WSL, VS Code, `common.h`, `compute-sanitizer`, `nsys`), guida e bozza di Makefile |

Le versioni CUDA del progetto useranno `comuni/cuda_check.h` (copia di `common.h`) per la gestione degli errori e il Makefile con target `release` (`-O3 -lineinfo -arch=sm_75`) e `debug` (`-g -G`);
`-G` disattiva le ottimizzazioni dei kernel: mai per misurare i tempi. Flusso consigliato: `make debug` → `compute-sanitizer` → `make clean && make release` → `nsys`.

## File coinvolti (cartella `prove_progetto/`)

Tutti i programmi si compilano e si lanciano da `prove_progetto/`: i percorsi dei dati e dei CSV nel codice sono relativi a questa cartella.
I programmi di analisi (moduli A e B) prendono come argomento facoltativo il numero di serie M da elaborare (predefinito 10 000, con replica
in memoria oltre le 10 000 del file); B6 e B7 anche la dimensione dei blocchi B. Comandi completi in `COMANDI.md`.
I sorgenti includono gli header con percorsi relativi al file (`#include "../comuni/adf.h"`), quindi compilano anche singolarmente, da qualunque cartella.
Le varianti in float delle versioni CUDA si ottengono dallo stesso sorgente con `-DUSE_FLOAT` (eseguibili con suffisso `_float`).

**Header comuni (`comuni/`)**

| file | contenuto |
|---|---|
| `comuni/generazione_serie.h` | `SEED_BASE`, strutture `Header`, `Meta`, `Rng`, generatore casuale, `pacf_to_phi`, `generazione_serie`, `generazione_rw`, `scrittura_file`, `lettura_file`, `lettura_meta`, `replica` (copia in memoria le serie del file fino a M) |
| `comuni/adf.h` | template sul tipo dei dati (double o float): `adf_tau`, `adf_tau_trasp` (layout `[t][serie]`), somme `SommeADF<T>`, `tau_data_somma`; `scelta_d`, `scritture_adf`, `scritture_quantili` (vedi `04_pseudocodice_adf_seriale.md`) |
| `comuni/identificazione.h` | passi 2 e 3, `__host__ __device__`: `valore_w`, `autocovarianze` (parametro `passo` per il layout trasposto), `durbin_levinson`, `scelta_p` (AIC e BIC), `identifica`; sulla CPU `Accumulatori`, `registra`, `somma_contatori`, `scrivi_tabella_p`, `scrivi_errore_phi`, `scrivi_identificazione` (vedi `06_identificazione.md`) |
| `comuni/salvataggio_tempi.h` | `REP`, `now_sec()` (orologio a muro con `clock_gettime(CLOCK_MONOTONIC)`) e `salva_tempo()` (una riga di CSV in append) |
| `comuni/cuda_check.h` | controllo errori CUDA (`HANDLE_ERROR`, `checkCUDAError`) e `elapsed` per gli eventi: da `esercizi_classe/common.h` |
| `comuni/validazione_gpu.h` | tipo `real` (double, o float con `-DUSE_FLOAT`) e `SUFFISSO_TIPO`, `converti_reale`; riferimento in double sulla CPU e validazione della GPU: `riferimento_cpu` / `valida_gpu` (τ, modulo A), `riferimento_identifica` / `valida_identifica` (d̂, p̂, γ̂, PACF, φ̂, modulo B) |
| `comuni/trasposta_gpu.h` | trasposta `[serie][t]` → `[t][serie]` sulla GPU: tile 32 × 32 in shared memory con padding (32 × 33), griglia fissa con loop sulle tile e due `__syncthreads` (`trasposta_tile`, `trasposta_loop`); usata da A4 e da B3, B5, B6, B7 |

**Generazione del dataset (`generazione/`)**

| file | contenuto |
|---|---|
| `generazione/generazione_serie_temporali_seriale.cpp` | programma `gen_seriale`: ciclo sulle serie, misura dei tempi, scrittura dei file in `dataset_serie_generate/` |
| `generazione/generazione_serie_temporali_openmp.cpp` | programma `gen_omp`: `#pragma omp parallel for` sul ciclo delle serie e ciclo sui thread T; scrive in `dataset_serie_generate_openmp/` |
| `generazione/generazione_rw.cpp` | programma `gen_rw`: random walk (OpenMP) in `dataset_serie_generate_rw/`; argomento facoltativo M |

**Modulo A: test ADF, passo 1 (`modulo_A/`)**, dettagli in `05_prestazioni_modulo_A.md`

| file | programmi | contenuto |
|---|---|---|
| `A0_stazionario_seriale.cpp` | `analisi_adf_seriale` | τ₀, τ₁ e d̂ per ogni serie, tabella per classe, tempi: riferimento per OpenMP e CUDA |
| `A0_stazionario_openmp.cpp` | `analisi_adf_openmp` | come il seriale, con `parallel for` e `reduction` sui conteggi; tempi per schedule (static, dynamic, guided) e T = 1..12 |
| `A1_stazionario.cu` | `analisi_adf_A1[_float]` | un thread per serie, layout del file `[serie][t]` (accessi non coalesced); τ sulla GPU, d̂ e validazione sulla CPU |
| `A2_stazionario.cu` | `analisi_adf_A2[_float]` | come A1, con dati trasposti in `[t][serie]` sull'host e `adf_tau_trasp` (accessi coalesced); tempo della trasposta salvato a parte |
| `A3_stazionario.cu` | `analisi_adf_A3[_float]` | trasposta sulla GPU con tile in shared memory, poi il kernel di A2 |
| `A4_stazionario.cu` | `analisi_adf_A4[_float]` | come A3 con memoria pinned (`cudaHostAlloc`) e grid-stride loop in entrambi i kernel (`trasposta_gpu.h`); copia H→D misurata a parte |
| `monte_carlo_rw.cpp` | `monte_carlo_rw` | quantili di τ₀ e tasso di rifiuto sui random walk (vedi `04_pseudocodice_adf_seriale.md`, sezione 6) |

**Modulo B: procedura completa, passi 1-3 (`modulo_B/`)**, dettagli in `06_identificazione.md` e `report_statistici/prestazioni-modulo-B.Rmd`

| file | programmi | contenuto |
|---|---|---|
| `B0_identificazione_seriale.cpp` | `identificazione_seriale` | ADF → d̂ → autocovarianze, Durbin-Levinson, AIC/BIC, coefficienti; ripete i passi 2-3 con il d vero quando d̂ ≠ d; tabelle di p̂, errori su φ, tempi: riferimento |
| `B0_identificazione_openmp.cpp` | `identificazione_openmp` | come il seriale; `Accumulatori` privati per thread, `omp for schedule(runtime) nowait` e somma in `critical`; righe CSV a posizione fissa |
| `B1_identificazione.cu` | `identificazione_B1[_float]` | un thread per serie, layout `[serie][t]`; solo d̂; `registra` sull'host |
| `B2_identificazione.cu` | `identificazione_B2[_float]` | come B1 con layout `[t][serie]` (trasposta sull'host, `passo = M`); tempo della trasposta salvato a parte |
| `B3_identificazione.cu` | `identificazione_B3[_float]` | trasposta sulla GPU, memoria pinned, grid-stride (come A3 + A4); copie, trasposta e kernel misurati a parte |
| `B4_identificazione.cu` | `identificazione_B4[_float]` | un warp per serie sul layout del file (nessuna trasposta): somme divise fra i 32 lane e ridotte con `__shfl_xor_sync`; memoria pinned, grid-stride sui warp |
| `B4b_identificazione.cu` | `identificazione_B4b[_float]` | come B4 nelle somme; γ̂ passate in shared memory e ricorsione con un lane per serie (`__syncwarp`) |
| `B5_identificazione.cu` | `identificazione_B5_{host,atomic,warp,blocco}[_float]` | come B3, con i conteggi di `registra` scelti con `-DCONTEGGI=0..3`: sull'host, atomics globali, warp aggregation (`__match_any_sync`, cooperative groups), block aggregation (istogramma in shared memory) |
| `B6_identificazione.cu` | `identificazione_B6[_float]`, `identificazione_B6_S1[_float]` | **versione finale**: come B5 `atomic`, con le serie divise in blocchi di B assegnati a `NSTREAM` stream (`-DNSTREAM=3`; `_S1` = 1 stream, riferimento senza sovrapposizione) |
| `B6_identificazione_openmp.cpp` | `identificazione_openmp_ram` | OpenMP per M grande (riferimento di B6 e B7 con M = 10⁵): oltre il limite di 2 GiB tiene in RAM solo le 10 000 serie del file e le riusa con indice `i % 10000` |
| `B7_identificazione.cu` | `identificazione_B7[_float]`, `identificazione_B7_stream[_float]` | come B6 con 3 stream; con `-DGRAFO=1` un'intera ripetizione è catturata come CUDA Graph, con `-DGRAFO=0` lo stesso lavoro con gli stream (riferimento) |

**Test, report e altro**

| file / cartella | contenuto |
|---|---|
| `test/test_generazione.cpp` | programma di test: `test_ricorsione`, test dei random walk (`test_rw_…`), `controllo_rng` |
| `test/test_adf.cpp` | programma di test: `adf_tau`, `lettura_file`, `lettura_meta` |
| `test/test_identificazione.cpp` | programma di test: autocovarianze su un caso a mano, Durbin-Levinson su AR(1) e AR(2) teorici, coerenza con `pacf_to_phi` |
| `report_statistici/` | R Markdown e HTML: `grafici generazione serie.Rmd` (tempi della generazione), `confronto-adf-seriale.Rmd` (ADF contro R, Monte Carlo), `prestazioni-modulo-A.Rmd` (tempi A0-A4), `confronto-identificazione.Rmd` (identificazione contro R), `prestazioni-modulo-B.Rmd` (tempi B0-B7), `relazione.Rmd` (relazione finale, PDF e HTML), `stato-avanzamento-colloquio.Rmd` e `promemoria-colloquio-11dic.Rmd` (appunti per i colloqui) |
| `Makefile` | target `release` (predefinito), `debug`, `test`, `test-lenti`, `clean` e uno per programma |
| `COMANDI.md` | comandi per compilare, generare il dataset, lanciare ogni versione e rigenerare i report |

**Dati e risultati** (non vanno in git; le cartelle vanno create prima del primo lancio)

| cartella | contenuto |
|---|---|
| `dataset_serie_generate/` | file `ar_M10000_n{n}.bin` / `.meta` prodotti dalla versione seriale |
| `dataset_serie_generate_openmp/` | gli stessi file prodotti dalla versione OpenMP (per il confronto bit a bit) |
| `dataset_serie_generate_rw/` | file `rw_M…_n….bin` / `.meta` dei random walk |
| `dataset_adf20/` | prime 20 serie di ogni `.bin`, per il confronto in R; l'intestazione dichiara ancora m = 10 000, quindi `lettura_file` li rifiuta |
| `conteggi_adf/` | modulo A, per ogni versione `<v>` (`seriale`, `openmp`, `A1`…`A4`, anche `_float`) e M: `tabella_d_<v>_M{M}.csv` (conteggi di d̂ per classe), `conteggi_staz_<v>_M{M}.csv` (τ delle prime 20 serie), `validazione_<v>_M{M}.csv` (versioni CUDA: errori rispetto alla CPU in double); `quantili_rw.csv` (Monte Carlo) |
| `conteggi_p/` | modulo B, per ogni versione (`seriale`, `openmp`, `B1`…`B7` con le varianti, anche `_float`) e M: `tabella_p_…` (distribuzione di p̂ per classe), `errore_phi_…` (errore medio dei coefficienti), `identificazione_…` (γ̂, PACF, p̂, φ̂ delle prime 20 serie), `validazione_…` (versioni CUDA). Per B6 e B7 il nome contiene anche stream e B (`_S3_M{M}_B{B}`) |
| `risultati_tempi/` | CSV dei tempi, una riga per ripetizione: `tempi_generazione_{seriale,static,dynamic,guided}.csv` (in append); `A0_stazionario_{seriale,openmp}_M{M}.csv`, `A1`…`A4_stazionario[_float]_M{M}.csv` (più `pre_A0_stazionario_openmp.csv`, primo lancio OpenMP); `B0_identificazione_{seriale,openmp}_M{M}.csv`, `B1`…`B7_identificazione[_float][_variante]_M{M}[_B{B}].csv`, `B6_identificazione_openmp_M100000.csv`; `traccia_B6.csv` (traccia `nvprof` degli stream) |

Gli eseguibili (elenco nelle variabili `BINS` e `CUDA_BINS` del `Makefile`) e i dataset non vanno in git.

## 3. Cornice teorica: procedura di Box-Jenkins

| Passo | Contenuto | Nel progetto |
|---|---|---|
| 1. Stazionarietà | test ADF, differenziazione di ordine d | **parallelo** (ADF con k = 0 ritardi) |
| 2. Identificazione | ACF, PACF, scelta di p con AIC/BIC | **parallelo** (reduction per l'ACF; Durbin-Levinson con un thread per serie) |
| 3. Stima dei parametri | massima verosimiglianza | **solo AR via Yule-Walker** (Durbin-Levinson); MA/ARMA fuori perimetro |
| 4. Diagnostica | Ljung-Box sui residui | Sviluppo futuro |
| 5. Previsione | iterazione del modello, integrazione | Sviluppo futuro |

## 4. Dataset (completato)

Descritto in dettaglio in `01_generazione_serie.md`. Sintesi: M = 10 000 serie per ogni n ∈ {128, …, 8192}, 10 classi (p, d) bilanciate (`classe = indice mod 10`),
file binari `[serie][t]` in double con intestazione `ARSERIE` e file `.meta` con (p, d, φ), seed per serie `seed_base + indice` quindi file identico per qualunque numero di thread.

## 5. Moduli e versioni

### Modulo A: Monte Carlo del test di Dickey-Fuller (ADF, k = 0)

Per ogni serie: regressione `ΔX_t = c + γ·X_{t−1} + ε_t` e statistica `τ = γ̂ / SE(γ̂)`. Servono solo **5 somme per serie** (Σx, Σy, Σx², Σxy, Σy² con x = X_{t−1}, y = ΔX_t),
quindi tutto sta nei registri di un thread. Sotto H₀ (random walk) τ non è una t di Student: il quantile al 5% è circa −2.86 (con costante; circa −2.88 per n ≈ 128), da verificare per simulazione.
Il controllo del −2.86 richiede **random walk puri**, che il dataset non contiene (p ≥ 1). Si usa un file separato `rw_M…_n….bin` nello stesso formato (intestazione + `.meta` con p = 0, d = 1),
senza toccare il dataset (cambierebbe la regola `classe = indice mod 10` e invaliderebbe `cmp` e controlli già fatti). Il modulo A ha quindi due usi della stessa funzione `adf_tau`:
pipeline sul dataset (decisione su d, confronto con R) e Monte Carlo sui random walk (quantili, tasso di rifiuto vicino al 5%).
Le serie sono indipendenti e la difficoltà sta principalmente nel layout dei dati, nella generazione casuale e nella raccolta dei risultati.

| Versione | Idea | Tecnica del corso |
|---|---|---|
| A0 | CPU seriale e OpenMP | riferimento |
| A1 | serie in layout `[serie][t]`, un thread per serie | accesso non coalesced (stride n) |
| A2 | layout `[t][serie]`, un thread per serie | **coalescenza** |
| A3 | `[serie][t]` + kernel di **trasposizione** tiled con padding 32×33, poi A2 | trasposta, shared memory, bank conflict |
| A4 | A3 + **memoria pinned** + **grid-stride loop** in entrambi i kernel (seconda barriera nella trasposta) | memoria page-locked, grid-stride, `__syncthreads` |

### Modulo B: autocorrelazione (ACF) e Ljung-Box (ridotto)

`γ̂_k = (1/n) Σ_t (x_t − μ̂)(x_{t−k} − μ̂)`, `ρ̂_k = γ̂_k/γ̂_0`, `Q = n(n+2) Σ_k ρ̂_k²/(n−k)`.

Due scenari di carico, con versioni diverse (nomi cambiati il 01/12: le versioni della serie lunga erano B1-B4, il block per serie era B5).

**Molte serie corte** (il dataset, livello 2): ADF + ACF fino a p_max + Durbin-Levinson per ogni serie, parallelismo **tra le serie**
(`06_identificazione.md`).

| Versione | Idea | Tecnica del corso |
|---|---|---|
| B0 | seriale e OpenMP (`modulo_B/B0_identificazione_*.cpp`) | OpenMP, riduzione con accumulatori privati |
| B1 | un thread per serie, layout `[serie][t]` (`modulo_B/B1_identificazione.cu`) | come A1: accessi non coalesced |
| B2 | un thread per serie, layout `[t][serie]` (trasposta sull'host) (`modulo_B/B2_identificazione.cu`) | come A2: coalescenza; registri e memoria locale |
| B3 | come A3 + A4: trasposta sulla GPU, memoria pinned, grid-stride (`modulo_B/B3_identificazione.cu`) | trasposta in shared memory, page-locked, grid-stride |
| B4 | **un warp per serie**, layout `[serie][t]` senza trasposta (`modulo_B/B4_identificazione.cu`) | warp shuffle (`__shfl_xor_sync`); **fatta** il 07/12, risultati in `prestazioni-modulo-B.Rmd` §7 |
| B4b | come B4, ma la parte per ordini (Durbin-Levinson, scelta di p, Yule-Walker) con un lane per serie: ogni warp prende 32 serie e passa le $\hat\gamma$ ai lane in shared memory (`modulo_B/B4b_identificazione.cu`) | shared memory, `__syncwarp`; **fatta** il 07/12, §7.1 del report |
| B5 | come B3, con i conteggi di `registra` in 4 varianti (`-DCONTEGGI`): host, atomics globali, warp aggregation, block aggregation (`modulo_B/B5_identificazione.cu`) | atomics, `__match_any_sync`/`__ballot_sync`/`__popc`, cooperative groups, istogramma in shared; **fatta** l'08/12, teoria in `06_identificazione.md` §13, risultati nel report §8 |
| B6 | come B5 con atomics, con le serie divise in blocchi da B assegnati a turno a più stream (`modulo_B/B6_identificazione.cu`, `-DNSTREAM`) | stream, copie asincrone, sovrapposizione copia / calcolo, M oltre la memoria della GPU; **fatta** il 10/12, teoria in `06_identificazione.md` §14, risultati nel report §9 |
| B7 | come B6, con un'intera ripetizione catturata come CUDA Graph (`modulo_B/B7_identificazione.cu`, `-DGRAFO`) | CUDA Graph, eventi (fork e join degli stream); **fatta** il 10/12, teoria in `06_identificazione.md` §15, risultati nel report §10 |