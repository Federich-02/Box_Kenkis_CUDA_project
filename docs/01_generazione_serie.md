# Generazione del dataset di serie temporali AR/ARIMA(p, d, 0)

Documento tecnico sul codice, i test e le esecuzioni della fase di generazione (versione seriale e versione OpenMP).
Lo script R con i grafici dei tempi (`grafici_generazione_serie.Rmd`) è un file a parte; in `report_statistici/` c'è solo l'HTML.



## 1. Obiettivo

Produrre su file un dataset **riproducibile** di serie temporali sintetiche, di cui si conoscono i parametri veri, da usare come
ingresso di tutte le versioni dell'analisi (seriale, OpenMP, CUDA, R, statsmodels). Le serie sono processi **ARIMA(p, d, 0)**:
un AR(p) stazionario integrato d volte, con p = 1..5 e d ∈ {0, 1}.

Motivi della scelta (solo AR, nessuna parte MA):
- la stima via Yule-Walker / Durbin-Levinson è esatta per gli AR e permette un confronto pulito con R e statsmodels;
- i thread non devono gestire serie di tipo diverso (niente divergenza dovuta a modelli non AR);
- i parametri veri (p, d, φ) permettono di misurare quante volte l'analisi ritrova l'ordine giusto.

Il file è identico bit a bit per qualunque numero di thread, quindi tutte le versioni leggono *le stesse serie* e i risultati
sono confrontabili serie per serie.

## 2. Parametri del dataset

| parametro | valore | note |
|---|---|---|
| M (serie per file) | 10 000 | un file per ogni n |
| n (lunghezza) | 128, 256, 512, 1024, 2048, 4096, 8192 | passo geometrico |
| classi (p, d) | 10 = 5 × 2 | classe = `indice mod 10`, `p = classe/2 + 1`, `d = classe mod 2` |
| p vero | 1..5 | p massimo candidato nell'analisi: 10 |
| d vero | 0, 1 | d = 2 resta un'estensione eventuale |
| σ innovazioni | 1 | rumore bianco gaussiano N(0, 1) |
| burn-in | 500 campioni | generati e scartati, per partire dalla distribuzione stazionaria |
| seed base | 133 | `SEED_BASE` in `comuni/generazione_serie.h`, usato da generatori e test; seed della serie i = `seed_base + i`. Se cambia, i dataset vanno rigenerati |

Con la regola `classe = indice mod 10` ogni **prefisso** del file contiene le 10 classi in parti uguali: leggendo le prime 1000,
3000 o 10 000 serie si varia M senza generare file diversi (1000 serie per classe con M = 10 000).

Memoria in double: n = 8192 con M = 10 000 occupa circa 655 MB.

## 3. Come si genera una serie

Per ogni serie `i` (funzione `generazione_serie`):

1. **Stato casuale privato** inizializzato con `seed_base + i`. Nessuno stato globale.
2. **Classe**: `cls = i mod 10`, `p = cls/2 + 1`, `d = cls mod 2`.
3. **Autocorrelazioni parziali** (PACF): per k = 1..p−1 estratte uniformi in (−0.7, 0.7); l'ultima φ_pp con modulo in [0.3, 0.7] e segno casuale.
   Il vincolo sull'ultima PACF evita che il vero ordine sia di fatto p−1 (AIC e BIC avrebbero ragione a scegliere un ordine più basso).
4. **Da PACF a coefficienti AR** con la ricorsione di Durbin-Levinson inversa. Il processo è stazionario per costruzione, perché ogni PACF sta in (−1, 1).
5. **Rigetto**: se `d == 0` e la somma dei φ supera 0.9 (quasi radice unitaria, indistinguibile da un random walk) si ripetono le estrazioni.
6. **Simulazione AR(p)** per `n + 500` campioni: `x[t] = ε_t + Σ_j φ_j · x[t−j]`, con ε_t ~ N(0, 1) e x[t] = 0 per t < 0.
7. **Scarto del burn-in**: si tengono gli ultimi n campioni.
8. **Integrazione**: se `d = 1`, somma cumulata della serie (valore iniziale 0).
9. **Metadati**: si salvano p, d e φ₁..φ₅ (zeri oltre p).

### 3.1 Da PACF a φ (ricorsione)

```cpp
// pacf[1..p] -> phi[1..p]. phi deve partire azzerato.
static inline void pacf_to_phi(int p, const double *pacf, double *phi) {
    double tmp[PMAX_VERO + 1];
    for (int k = 1; k <= p; k++) {
        for (int j = 1; j < k; j++) tmp[j] = phi[j] - pacf[k] * phi[k - j];
        tmp[k] = pacf[k];
        for (int j = 1; j <= k; j++) phi[j] = tmp[j];
    }
}
```

Servono **due** vettori (`phi` e `tmp`): ogni nuovo φ[j] usa due valori *vecchi* (`phi[j]` e `phi[k−j]`), quindi aggiornare in place darebbe un
risultato sbagliato. Il vettore `pacf` è un'altra cosa (i dati di ingresso della ricorsione).

Test a mano (p = 2, pacf₁ = 0.5, pacf₂ = 0.4): φ₂ = 0.4 e φ₁ = 0.5 − 0.4·0.5 = 0.3. È la funzione `test_ricorsione()`, risultata corretta.

### 3.2 Generatore casuale

Uno stato per serie, definito nella struct `Rng`:

- **SplitMix64** per inizializzare lo stato a partire dal seed (mescola bene anche seed consecutivi);
- **xorshift64\*** per i 64 bit pseudo-casuali (lo stato non può essere 0);
- **uniforme in (0, 1)**: si prendono i 53 bit alti (la mantissa di un `double`) e si aggiunge 0.5 per escludere gli estremi,
  `u = ((next >> 11) + 0.5) / 2^53`, perché Box-Muller usa ln(u);
- **uniforme in (a, b)**: `a + (b − a)·u`;
- **normale N(0, 1) con Box-Muller**: da due uniformi u₁, u₂ si ottengono due normali, `R·cos(θ)` e `R·sin(θ)` con `R = sqrt(−2 ln u₁)` e `θ = 2π u₂`.
  La seconda viene conservata in `riserva` (flag `ha_riserva`) e restituita alla chiamata successiva, invece di essere buttata.

Poiché lo stato è locale alla serie, ogni serie dipende solo dal suo indice: **il numero di thread non cambia i valori generati**.
Se si modifica l'ordine delle chiamate al generatore, tutti i file vanno rigenerati e va incrementato il campo `version` dell'intestazione.

Conseguenza: la serie `i` del file con n = 128 coincide con i primi 128 campioni (dopo il burn-in) della serie `i` dei file più lunghi.

## 4. Formato dei file (little-endian)

Per ogni n due file:

**`ar_M10000_n{n}.bin`**

| contenuto | byte |
|---|---|
| intestazione `Header` | 32 |
| dati: `M·n` valori `double`, layout `[serie][t]` (riga = serie) | `M·n·8` |

```cpp
typedef struct {
    char     magic[8];   // "ARSERIE\0"
    uint32_t version;    // 1
    uint32_t m;          // numero di serie
    uint32_t n;          // lunghezza
    uint32_t bytes;      // 8 (double)
    uint64_t seed;       // seed_base
} Header;                // 32 byte, senza padding
```

Il *magic number* è una sequenza fissa di byte all'inizio del file che identifica il formato (come `%PDF` nei PDF): il lettore la controlla
e rifiuta i file di altro tipo. Il campo `version` permette di cambiare il formato in futuro.

**`ar_M10000_n{n}.meta`**: `M` record da 48 byte, uno per serie.

```cpp
typedef struct { int32_t p, d; double phi[5]; } Meta;   // 4 + 4 + 40 = 48 byte
```

Si usano `static_assert(sizeof(Header) == 32)` e `static_assert(sizeof(Meta) == 48)` per accorgersi di padding inatteso.

**Dimensioni attese** (M = 10 000):

| n | `.bin` (byte) | `.meta` (byte) |
|---|---|---|
| 128 | 10 240 032 | 480 000 |
| 256 | 20 480 032 | 480 000 |
| 512 | 40 960 032 | 480 000 |
| 1024 | 81 920 032 | 480 000 |
| 2048 | 163 840 032 | 480 000 |
| 4096 | 327 680 032 | 480 000 |
| 8192 | 655 360 032 | 480 000 |

Lettura in R: `readBin` (saltare i 32 byte di intestazione), in Python `numpy.fromfile`; in C/CUDA un unico `fread` in un buffer, con
`cudaHostAlloc` se si vuole memoria page-locked.

I file generati occupano circa 1.3 GB in totale e **non vanno nell'archivio di consegna**: si consegnano il generatore, il seed e il comando che li rigenera,
più un file piccolo per le demo.

## 6. Test

I test stanno in programmi separati nella cartella `test/`, che includono gli header del progetto e verificano quindi lo stesso codice usato dagli altri programmi: `test_generazione.cpp` (generazione) e `test_adf.cpp` (`adf.h` e lettura dei file).
Un esito negativo fa uscire il programma con codice 1 (0 se tutto è corretto), quindi `make test` si ferma in caso di errore.

### 6.1 Come eseguirli

Da `prove_progetto/`:

```bash
make test                          # compila ed esegue il test rapido
make test-lenti                    # anche i test del generatore casuale (10^8 campioni, circa 800 MB di RAM)
```

Senza Makefile:

```bash
g++ -O2 -std=c++17 -Wall -Wextra -fopenmp -o test_generazione test/test_generazione.cpp
```

### 6.2 Cosa verificano

| test | quando | criterio |
|---|---|---|
| `test_ricorsione` | sempre | p = 2, pacf = (0.5, 0.4): φ = (0.3, 0.4) con tolleranza 10⁻¹² |
| `controllo_rng(true, SEED_BASE)` | `--lenti` | **normale** N(0, 1): media e varianza entro 5 errori standard; minimo in (−8, −4), massimo in (4, 8) |
| `test_rw_inizio_e_meta` | sempre | 1000 random walk, n = 512: `x[0] == 0`, p = 0, d = 1, φ nulli (`meta` riempito prima con 0xFF) |
| `test_rw_incrementi` | sempre | media e varianza degli incrementi entro 5 errori standard da 0 e 1 |
| `test_rw_thread` | sempre | dati e `meta` identici (`memcmp`) con 1 e 8 thread |
| `test_rw_seed` | sempre | valori diversi (da t = 1) tra k = 0 e 1 a pari n, e tra n = 128 e 256 a pari k |
| `test_adf`: `adf_tau` | sempre | vettore di riferimento (τ₀ = −0.8817015445, τ₁ = −18.0447105042) con tolleranza 10⁻⁹; τ₁ della serie uguale a τ₀ della serie differenziata, una serie per classe |
| `test_adf`: lettura | sempre | un dataset piccolo in `/tmp` riletto identico; rifiutati file inesistenti, magic, versione o `bytes` errati, file troncati o troppo lunghi, `p` non valido |
| `controllo_rng(false, SEED_BASE)` | `--lenti` | **uniforme** su (−0.7, 0.7): media e varianza (teorica 1.4²/12) entro 5 errori standard; estremi vicini a ±0.7 (entro 28/dim) e non oltre |

`controllo_rng` usa un solo `parallel` con due `omp for`: lo stato `Rng` è dichiarato dentro la regione (privato per thread) e
inizializzato con `seed_base + omp_get_thread_num()`; la barriera implicita a fine `omp for` rende la somma completa, e quindi la media, disponibile per il secondo ciclo.
I valori stampati dipendono dal numero di thread; nella generazione delle serie no (seed per serie).
Da dove vengono le tolleranze, quanto sono sensibili e cosa non verificano: sezione 6.6.

Per aggiungere un test: scrivere una funzione che ritorna `bool` (`true` = corretto) e chiamarla nel `main` con `errori += esegui("nome", funzione(...));`.

### 6.3 Esiti

| test | esito |
|---|---|
| Ricorsione PACF → φ | φ = (0.3, 0.4), superato |
| Random walk (4 test, m = 1000, n = 512) | media degli incrementi 0.000562, varianza 0.999086: superati; su una copia ogni errore introdotto apposta in `generazione_rw` (6 casi) fa fallire almeno un test |
| RNG normale, 10⁸ campioni | min −5.514403, max 5.750966, media −0.000155, varianza 0.999954 (teorica 1): superato |
| RNG uniforme, 10⁸ campioni | min −0.699999996, max 0.699999972, media 0.000003, varianza 0.163321 (teorica 0.163333): superato |
| Dimensione dei file | coincide con `32 + M·n·8` e `M·48` per tutti i file |
| `cmp` seriale contro OpenMP (generato con 8 thread) | **tutti i 14 file identici bit a bit** (codice precedente all'estrazione di `generazione_serie.h`) |
| `cmp` dopo l'estrazione di `generazione_serie.h` | n = 128, 256, 512, 1024: file rigenerati da seriale e OpenMP (8 thread) identici bit a bit a `dataset_serie_generate/`; n ≥ 2048 non ripetuto |


### 6.5 Controlli statistici con R (`n = 1024`, prime 1000 serie)

- **Classi:** 1000 serie per ognuna delle 10 coppie (p, d). Massimo della somma dei φ per d = 0: 0.8999 (≤ 0.9, il rigetto funziona).
  Tutte le 10 000 serie hanno radici del polinomio AR fuori dal cerchio unitario (stazionarie).
- **Stima Yule-Walker con `ar()` (ordine scelto con AIC, `order.max = 10`)**, usando `diff()` per le serie con d = 1:
  - l'ordine vero è ritrovato nel 65-84% dei casi; negli altri l'AIC **sovrastima**, mai sottostima (conseguenza del vincolo |φ_pp| ≥ 0.3);
  - errore massimo medio sui coefficienti 0.02-0.05, crescente con p, compatibile con `1/sqrt(n)` ≈ 0.03;
  - le classi con d = 0 e d = 1 si comportano allo stesso modo, quindi l'integrazione è corretta.
- **ACF empirica contro teorica** (`ARMAacf`) su una serie AR(3): scarto massimo 0.093 sui primi 20 lag, compatibile con la variabilità campionaria.

### 6.6 Logica statistica di `controllo_rng`

**Idea.** Un generatore casuale non si dimostra corretto con un test: si controlla che un campione grande sia *compatibile* con la distribuzione teorica.
`controllo_rng` genera `dim` valori (10⁸ nei test lenti), calcola media, varianza, minimo e massimo e li confronta con i valori attesi.
I tre controlli (media, varianza, estremi) devono passare tutti: la funzione ritorna `true` solo allora.

**Regola di accettazione per media e varianza.** Per ogni statistica T si conoscono il valore teorico e il suo errore standard SE
(la deviazione standard con cui T varia da un campione all'altro). Si accetta se **|T − teorico| < 5·SE**. Con `dim` così grande media e varianza campionarie
sono approssimativamente normali (teorema centrale del limite), quindi un generatore corretto supera il controllo con probabilità 1 − 5.7·10⁻⁷ (la probabilità che una normale
si discosti di più di 5 deviazioni standard). Con una soglia a 2 SE un generatore corretto sbaglierebbe una volta su venti per ogni controllo: inutilizzabile in un test automatico.

**Errori standard usati** (σ² = varianza teorica):

| distribuzione | σ² | SE della media | SE della varianza |
|---|---|---|---|
| normale N(0, 1) | 1 | `sqrt(1/dim)` | `sqrt(2/dim)` |
| uniforme su (−0.7, 0.7) | `1.4²/12 = 0.16333` | `sqrt(σ²/dim)` | `σ²·sqrt(0.8/dim)` |

Da dove vengono: la varianza della media campionaria è σ²/dim. La varianza della varianza campionaria è `(μ₄ − σ⁴)/dim = σ⁴(κ − 1)/dim`, dove κ è la **curtosi**
(rapporto μ₄/σ⁴): κ = 3 per la normale, quindi `2σ⁴/dim`; κ = 1.8 per l'uniforme, quindi `0.8σ⁴/dim`.
Con `dim = 10⁸` le tolleranze (5 SE) valgono: normale ±5.0·10⁻⁴ sulla media e ±7.1·10⁻⁴ sulla varianza; uniforme ±2.0·10⁻⁴ e ±7.3·10⁻⁵.
Le tolleranze sono calcolate da `dim`, quindi restano valide se cambia il numero di campioni.

**Estremi.**
- *Uniforme:* per `dim` valori indipendenti su (a, b), la distanza del minimo da `a` è in media `(b − a)/(dim + 1)` ≈ 1.4·10⁻⁸, e
  `P(distanza > x) ≈ exp(−dim·x/(b − a))`. Con `x = 20·(b − a)/dim = 28/dim` la probabilità vale e⁻²⁰ ≈ 2·10⁻⁹: un generatore corretto non la supera mai.
  Inoltre **nessun valore può uscire dall'intervallo** (−0.7, 0.7): un valore fuori indica un errore nella trasformazione `a + (b − a)·u`.
  Nei risultati della sezione 6.3 le distanze dai bordi sono 4·10⁻⁹ e 2.8·10⁻⁸, entrambe sotto 28/dim = 2.8·10⁻⁷.
- *Normale:* il massimo di `dim` normali standard cresce lentamente (circa `sqrt(2 ln dim)` meno una correzione, cioè circa 5.5 con 10⁸ campioni).
  L'intervallo (4, 8) è volutamente largo: `P(max < 4) = exp(−dim·P(Z > 4)) = exp(−dim·3.2·10⁻⁵)` è trascurabile già da 10⁶ campioni in su, e `P(max > 8) ≈ dim·6·10⁻¹⁶` vale circa 6·10⁻⁸ con 10⁸ campioni.
  Serve a scoprire distribuzioni troncate, valori impazziti (NaN, infiniti: i confronti con NaN danno falso e il controllo fallisce) o una scala sbagliata. Non serve a verificare le code in modo fine.
  Sotto circa 10⁶ campioni questo controllo non è più affidabile.

**Sensibilità.** Il controllo rileva solo errori più grandi della tolleranza: con 10⁸ campioni un errore relativo sulla varianza oltre circa 0.07% per la normale (5·sqrt(2/dim)) e 0.045% per l'uniforme,
e uno spostamento della media oltre 5·10⁻⁴ (normale) o 2·10⁻⁴ (uniforme). Con 10⁷ campioni le soglie salgono di circa √10 volte (0.2% sulla varianza della normale).
Una prova eseguita su un generatore volutamente sbagliato (range ±0.69 invece di ±0.7) ha fatto fallire estremi e varianza dell'uniforme, come previsto.

**Cosa non verifica.**
- **L'indipendenza dei campioni.** Media e varianza non dicono nulla sulla correlazione tra valori consecutivi o tra flussi diversi: un generatore con campioni molto correlati può passare.
  Per il progetto è quella che conta, perché le innovazioni delle serie devono essere rumore bianco. Un'estensione possibile (non fatta) è controllare che l'autocorrelazione a lag 1 del campione sia compatibile con zero (SE = 1/sqrt(dim)).
  Indirettamente la verifica con R (sezione 6.5) la copre: se le innovazioni fossero correlate, `ar()` non ritroverebbe i coefficienti veri e l'ACF empirica non coinciderebbe con quella teorica.
- **La forma della distribuzione** oltre ai primi due momenti e agli estremi (una distribuzione con media, varianza ed estremi giusti ma forma diversa passerebbe).
- **L'indipendenza tra le serie del dataset** (seed consecutivi `seed_base + i`): SplitMix64 serve proprio a mescolare seed vicini, ma questo test non la misura.

**Riproducibilità.** Il test usa un flusso per thread (`seed_base + thread`) con `omp_get_num_procs()` thread: a parità di seed e di numero di thread il risultato è deterministico, ma su un'altra macchina i
numeri stampati cambiano. L'esito `PASS` non dovrebbe cambiare: la probabilità di un falso allarme su tutti i sei controlli (media, varianza ed estremi per due distribuzioni) è dell'ordine di 10⁻⁶.

Se si cambiano le costanti nel codice (soglia di 5 SE, margine 28/dim, intervallo (4, 8)), aggiornare questa sezione e la tabella di 6.2.