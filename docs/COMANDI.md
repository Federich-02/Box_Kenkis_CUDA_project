# Compilare ed eseguire il progetto

Procedura di Box-Jenkins (ARIMA(p, d, 0)) su molte serie temporali corte, in seriale, OpenMP e CUDA. Questo file raccoglie i comandi
per compilare tutto, generare il dataset, lanciare ogni versione e rigenerare i report. **Tutti i comandi si lanciano dalla cartella
`prove_progetto/`**: i programmi usano percorsi relativi a questa cartella.

## 0. Requisiti

| | usato nel progetto | note |
|---|---|---|
| sistema | Ubuntu 22.04 in WSL2 (Windows 11) | va bene qualsiasi Linux; su Windows senza WSL non compila (`clock_gettime` e `CLOCK_MONOTONIC` sono POSIX, non esistono con MSVC) |
| compilatore C++ | `g++` con OpenMP (`-fopenmp`) | C++17 |
| CUDA | Toolkit 12.6 (`nvcc`) | |
| GPU | GTX 1650, compute capability 7.5 | con un'altra GPU cambiare `-arch=sm_75` nella variabile `NVCC_BASE` del `Makefile` (servono `atomicAdd` su double e `__match_any_sync`: cc ≥ 7.0) |
| CPU | i7-10750H, 6 core / 12 thread | le versioni OpenMP provano $T$ = 1, 2, 4, 6, 8, 12 thread |
| RAM | circa 7 GB disponibili in WSL | le lunghezze con più di 2 GiB di dati vengono saltate con un messaggio |
| disco | circa 1.3 GB per il dataset | 2.6 GB se si genera anche la copia OpenMP |
| R (facoltativo) | R con `rmarkdown`, `knitr`, `ggplot2`; `urca` facoltativo | solo per rigenerare i report |

## 1. Percorso minimo

Si consiglia la lettura di tutto questo documento prima di procedere con l'esecuzione del progetto per evitare di incappare in qualche errore. In caso si volesse eseguire una prova rapida per vedere il progetto funzionare dall'inizio alla versione finale:

```bash
cd prove_progetto
make && make test
mkdir -p dataset_serie_generate risultati_tempi conteggi_adf conteggi_p
./gen_seriale                       # dataset
./identificazione_seriale           # riferimento CPU della procedura completa
./identificazione_openmp            # OpenMP
./identificazione_B6 10000 5000     # versione finale CUDA: valida contro la CPU e misura i tempi
```


## 2. Compilazione

```bash
cd prove_progetto
make            # tutti i programmi, versione release (-O2 per g++, -O3 -lineinfo per nvcc)
make test       # compila ed esegue i test unitari (generatore, ADF, identificazione)
```

| comando | effetto |
|---|---|
| `make` (o `make release`) | compila tutti i programmi, ottimizzati: **da usare per misurare i tempi** |
| `make <nome>` | compila un solo programma, ad esempio `make identificazione_B6` |
| `make debug` | tutti i programmi con `-g -O0` e `nvcc -g -G`: solo per `gdb` e `compute-sanitizer`, **mai per i tempi** |
| `make test` | test rapidi; escono con codice 1 se qualcosa non torna |
| `make test-lenti` | anche i test statistici del generatore casuale (circa 800 MB di RAM) |
| `make clean` | cancella gli eseguibili (non i dati né i CSV) |

Passando da `debug` a `release` (o viceversa) fare prima `make clean`: `make` non vede il cambio di opzioni.

**Warning attesi.** `make` compila senza errori, ma stampa alcuni warning innocui: funzioni o variabili definite e non usate in
quella particolare compilazione. Non cambiano il comportamento dei programmi.

| warning | dove | perché |
|---|---|---|
| `stampa_tabella` defined but not used | `modulo_A/A0_stazionario_seriale.cpp`, `A0_stazionario_openmp.cpp` | funzione di stampa a video rimasta, non chiamata |
| `elapsed` defined but not used | `comuni/cuda_check.h` (nei programmi del modulo B) | funzione di utilità comune, non usata da tutti i programmi |
| `variable "grafo" was set but never used` | `modulo_B/B7_identificazione.cu` | nella compilazione senza graph (`-DGRAFO=0`, cioè `identificazione_B7_stream`) il grafo non si usa |

## 3. Cartelle e dataset

I programmi non creano le cartelle in cui scrivono. Vanno create una volta se non presenti:

```bash
mkdir -p dataset_serie_generate dataset_serie_generate_openmp dataset_serie_generate_rw \
         risultati_tempi conteggi_adf conteggi_p dataset_adf20
```

| cartella | contenuto |
|---|---|
| `dataset_serie_generate/` | il dataset: per ogni $n$ un file `ar_M10000_n{n}.bin` (10 000 serie) e un `.meta` (p, d, φ veri) |
| `dataset_serie_generate_openmp/` | lo stesso dataset generato dalla versione OpenMP (solo per il confronto bit a bit) |
| `dataset_serie_generate_rw/` | random walk per il Monte Carlo del valore critico |
| `risultati_tempi/` | i tempi, un CSV per programma, una riga per ripetizione |
| `conteggi_adf/` | risultati del modulo A: $\tau$, tabelle di $\hat d$, validazioni |
| `conteggi_p/` | risultati del modulo B: tabelle di $\hat p$, errori su φ, validazioni |

**Generazione del dataset.** Il dataset non è incluso nella consegna (circa 1.3 GB) e va generato:

```bash
./gen_seriale        # 10 000 serie per n = 128, 256, ..., 8192 in dataset_serie_generate/
```

Il programma misura anche i tempi della generazione (10 ripetizioni). Scrive i file a ogni ripetizione, fuori dal tempo misurato, quindi
impiega più del tempo misurato. Il generatore usa un seed per serie, quindi i dati sono sempre identici.

Versione OpenMP della generazione e controllo che produca gli stessi file (facoltativo):

```bash
./gen_omp            # prova T = 1, 2, 4, 6, 8, 12 thread; scrive in dataset_serie_generate_openmp/
for f in dataset_serie_generate/*; do
  cmp "$f" "dataset_serie_generate_openmp/$(basename "$f")" && echo "ok  $f"
done
```

I CSV dei tempi di generazione (`risultati_tempi/tempi_generazione_*.csv`) sono scritti **in aggiunta**: prima di rilanciare cancellarli.

## 4. Come si lanciano i programmi di analisi

- **Argomenti**: `./programma [M]`, dove $M$ è il numero di serie da elaborare per ogni lunghezza (predefinito 10 000). Con $M$ maggiore
  di 10 000 le serie del file vengono replicate in memoria. B6 e B7 accettano anche $B$, le serie per blocco (un divisore di 10 000):
  `./programma [M] [B]`.
- **Lunghezze**: ogni programma elabora tutte le 7 lunghezze $n$ = 128 … 8192, con 10 ripetizioni per ognuna.
- **Uscite**: ogni programma cancella e riscrive i propri CSV (nome con `_M{M}`). I tempi vanno in `risultati_tempi/`.
- **Validazione automatica**: ogni versione CUDA ricalcola il riferimento sulla CPU in double e lo confronta con la GPU serie per serie.
  In double, se qualcosa non torna, stampa `VALIDAZIONE FALLITA` ed esce con codice 1. In float riporta solo quante serie cambiano.
- **Misure affidabili**: lanciare un programma alla volta, con gli altri programmi chiusi. Il primo lancio dopo una pausa è più lento
  per le serie corte: conviene fare prima un lancio a vuoto.

Ogni programma GPU esiste anche in float: stesso nome con `_float` (ad esempio `analisi_adf_A2_float`).

**Esempi** (sempre da `prove_progetto/`, dopo `make` e dopo aver generato il dataset):

```bash
./analisi_adf_A2                   # modulo A, versione A2, M = 10 000 serie (valore predefinito)
./analisi_adf_A2 100000            # stessa versione con M = 100 000 serie (le 10 000 del file replicate 10 volte)
./analisi_adf_A2_float             # A2 con la GPU in float
./identificazione_B6 10000 5000    # versione finale: M = 10 000 serie, divise in blocchi da B = 5000
./identificazione_B6 100000 5000   # versione finale con M = 100 000 serie (20 blocchi da 5000)
```

Ad esempio `./analisi_adf_A2` scrive i tempi in `risultati_tempi/A2_stazionario_M10000.csv`, e `./identificazione_B6 10000 5000` li
scrive in `risultati_tempi/B6_identificazione_atomic_S3_M10000_B5000.csv`.

## 5. Modulo A: test ADF (passo 1)

| eseguibile | sorgente | cosa fa |
|---|---|---|
| `analisi_adf_seriale` | `modulo_A/A0_stazionario_seriale.cpp` | riferimento seriale |
| `analisi_adf_openmp` | `modulo_A/A0_stazionario_openmp.cpp` | OpenMP: schedule `static`, `dynamic`, `guided` × $T$ = 1, 2, 4, 6, 8, 12 |
| `analisi_adf_A1[_float]` | `modulo_A/A1_stazionario.cu` | un thread per serie, layout del file `[serie][t]` |
| `analisi_adf_A2[_float]` | `modulo_A/A2_stazionario.cu` | layout `[t][serie]`, trasposta sull'host |
| `analisi_adf_A3[_float]` | `modulo_A/A3_stazionario.cu` | trasposta sulla GPU (shared memory) |
| `analisi_adf_A4[_float]` | `modulo_A/A4_stazionario.cu` | memoria pinned e grid-stride loop |

```bash
./analisi_adf_seriale
./analisi_adf_openmp
for v in A1 A2 A3 A4; do
  ./analisi_adf_$v
  ./analisi_adf_${v}_float
done
```

Monte Carlo del valore critico $-2.86$ (facoltativo, usato dal report `confronto-adf-seriale.Rmd`):

```bash
./gen_rw             # 10 000 random walk per ogni n in dataset_serie_generate_rw/
./monte_carlo_rw     # quantili di tau sui random walk -> conteggi_adf/quantili_rw.csv
```

## 6. Modulo B: procedura completa (passi 1, 2 e 3)

| eseguibile | sorgente | cosa fa |
|---|---|---|
| `identificazione_seriale` | `modulo_B/B0_identificazione_seriale.cpp` | riferimento seriale |
| `identificazione_openmp` | `modulo_B/B0_identificazione_openmp.cpp` | OpenMP, tutti gli schedule e i $T$ (circa 3-4 minuti) |
| `identificazione_B1[_float]` | `modulo_B/B1_identificazione.cu` | un thread per serie, `[serie][t]` |
| `identificazione_B2[_float]` | `modulo_B/B2_identificazione.cu` | un thread per serie, `[t][serie]` (trasposta sull'host) |
| `identificazione_B3[_float]` | `modulo_B/B3_identificazione.cu` | trasposta sulla GPU, memoria pinned, grid-stride |
| `identificazione_B4[_float]` | `modulo_B/B4_identificazione.cu` | un warp per serie (riduzioni con `__shfl_xor_sync`) |
| `identificazione_B4b[_float]` | `modulo_B/B4b_identificazione.cu` | warp per le somme, un thread per serie per la ricorsione |
| `identificazione_B5_{host,atomic,warp,blocco}[_float]` | `modulo_B/B5_identificazione.cu` | conteggi sull'host o sulla GPU: atomics, warp aggregation, block aggregation |
| `identificazione_B6[_float]` | `modulo_B/B6_identificazione.cu` | **versione finale**: blocchi di serie su 3 stream |
| `identificazione_B6_S1[_float]` | stesso sorgente | B6 con un solo stream (riferimento senza sovrapposizione) |
| `identificazione_B7[_float]` | `modulo_B/B7_identificazione.cu` | come B6, con una ripetizione lanciata come CUDA Graph |
| `identificazione_B7_stream[_float]` | stesso sorgente | lo stesso lavoro senza graph (riferimento) |
| `identificazione_openmp_ram` | `modulo_B/B6_identificazione_openmp.cpp` | OpenMP per $M$ grande (riferimento di B6 e B7 con $M = 10^5$) |

Le varianti dello stesso sorgente si ottengono con macro di compilazione già impostate nel `Makefile` (`-DUSE_FLOAT`, `-DCONTEGGI=0..3`,
`-DNSTREAM=1|3`, `-DGRAFO=0|1`).

**Versioni B0-B5** ($M = 10^4$):

```bash
./identificazione_seriale
./identificazione_openmp
for v in B1 B2 B3 B4 B4b B5_host B5_atomic B5_warp B5_blocco; do
  ./identificazione_$v
done
for v in B1 B2 B3 B4 B4b; do ./identificazione_${v}_float; done
for c in host atomic warp blocco; do ./identificazione_B5_${c}_float; done
```

**B6, versione finale** (circa 6 minuti per tutto il ciclo):

```bash
./identificazione_B6 10000 5000          # lancio a vuoto
for M in 10000 100000; do
  for t in "" _float; do
    ./identificazione_B6$t    $M 5000    # 3 stream, B = 5000 (configurazione scelta)
    ./identificazione_B6$t    $M 2500
    ./identificazione_B6_S1$t $M 10000   # 1 stream: riferimento
    ./identificazione_B6_S1$t $M 5000
  done
done
```

Per eseguire solo la versione finale basta `./identificazione_B6 10000 5000` (o `100000 5000`).

**B7, CUDA Graph** (circa 7 minuti):

```bash
for M in 10000 100000; do
  for B in 5000 625; do
    for t in "" _float; do
      ./identificazione_B7_stream$t $M $B
      ./identificazione_B7$t        $M $B
    done
  done
done
```

**OpenMP con $M = 10^5$** (circa mezz'ora; l'argomento è obbligatorio, senza vale $M = 10^4$):

```bash
./identificazione_openmp_ram 100000
```

## 7. Report

I report sono in `report_statistici/` e leggono i CSV prodotti sopra (cercano i file in `../risultati_tempi`, `../conteggi_adf`,
`../conteggi_p`). Se un CSV manca, il report salta le parti che lo usano e lo segnala. I grafici si salvano in
`report_statistici/grafici/`. La relazione usa una copia fissa delle sue immagini in `report_statistici/grafici/relazione/`, che il knit
dei report non sovrascrive: per aggiornarla si copia a mano il nuovo `.png` in quella cartella.

I due report di confronto con R (`confronto-*.Rmd`) leggono anche le serie (`.bin`): bastano le prime 20 serie per ogni $n$, già incluse
in `prove_progetto/dataset_adf20/`, quindi funzionano anche senza generare il dataset completo.

| report | contenuto | dati necessari |
|---|---|---|
| `grafici generazione serie.Rmd` | tempi della generazione, seriale e OpenMP | `gen_seriale`, `gen_omp` |
| `confronto-adf-seriale.Rmd` | ADF contro R (`lm`, `urca`), Monte Carlo del valore critico | `analisi_adf_seriale`, `monte_carlo_rw`, dataset |
| `prestazioni-modulo-A.Rmd` | tempi e speedup di A0-A4 | programmi del §5 |
| `confronto-identificazione.Rmd` | identificazione contro R (`acf`, `ar`), frequenza di $\hat p = p$ | `identificazione_seriale` |
| `prestazioni-modulo-B.Rmd` | tempi e speedup di B0-B7 | programmi del §6 |
| `relazione.Rmd` | relazione finale (PDF e HTML) | immagini in `report_statistici/grafici/relazione/` |

Da RStudio: aprire il file e premere *Knit*. Da terminale, dentro `report_statistici/`:

```bash
Rscript -e 'rmarkdown::render("prestazioni-modulo-B.Rmd")'
Rscript -e 'rmarkdown::render("relazione.Rmd", output_format = "all")'   # PDF (serve LaTeX con xelatex) e HTML
```

