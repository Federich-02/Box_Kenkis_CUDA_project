# Modulo B (identificazione di p e stima AR): approfondimenti

Dettagli tecnici del modulo B che non sono nella relazione: teoria, versioni e risultati sono nella relazione
(`prove_progetto/report_statistici/relazione.pdf`), i tempi in `prestazioni-modulo-B.Rmd`, il confronto con R in
`confronto-identificazione.Rmd`, i comandi in `COMANDI.md` (sezione 6).

Convenzioni: autocovarianze con **divisore N**, media sottratta, p_max = 10, candidati k = 0..10 (come R `ar`).

## 1. Funzioni di `comuni/identificazione.h`

Le funzioni dei passi 2 e 3 sono `__host__ __device__`: la stessa sorgente serve al seriale, a OpenMP e ai kernel.

```
valore_w(x, t, d, passo)        = (d == 0) ? x[passo*t] : x[passo*(t+1)] - x[passo*t]
autocovarianze(x, n, d, h, gamma, passo = 1)   -> N = n - d, oppure -1 se gamma[0] <= 0 (serie costante)
durbin_levinson(gamma, kmax, sigma2, pacf, phi)
scelta_p(sigma2, N)             -> p_aic, p_bic   (a parità vince il k più piccolo, confronto stretto <, come R)
identifica(x, n, d, passo = 1)  -> Identifica<T>
```

- **`passo`**: il valore al tempo t è `x[(size_t)passo * t]`. Il seriale usa passo 1, i kernel sul layout `[t][serie]` passano
  `passo = m` e `x = &dati[tid]`. Una sola sorgente invece di una copia `_trasp` come `adf_tau_trasp`.
- **`valore_w`** non materializza la serie differenziata. Il ternario diventa una selezione senza salto (predicazione): serie con d diverso
  nello stesso warp non divergono qui. La formula senza `if` w(t) = x[t+d] − d·x[t+d−1] sarebbe sbagliata: con d = 0 e t = 0 legge x[−1].
- **`autocovarianze`** fa h + 2 = 12 passate sulla serie (media + un ciclo per lag). Con d = 1 la media vale (x[n−1] − x[0]) / N
  (somma telescopica). `h` è un parametro, non fissato a 10.
- **`durbin_levinson`** usa due vettori (`phi` e `tmp`), perché ogni nuovo φ_j usa due valori vecchi:

```
sigma2[0] = gamma[0]
for k = 1 .. kmax:
    a = (gamma[k] − Σ_{j=1}^{k−1} phi[j] · gamma[k−j]) / sigma2[k−1]     // phi_kk = PACF al lag k
    for j = 1 .. k−1:  tmp[j] = phi[j] − a · phi[k−j]
    tmp[k] = a;  phi[1..k] = tmp[1..k]
    pacf[k] = a;  sigma2[k] = sigma2[k−1] · (1 − a·a)
```

  `PMAX_ANALISI` = 10 a compile time: sulla GPU gli array devono avere dimensione fissa.
- **Convenzione di R**: `ar(method = "yule-walker")` riporta come `var.pred` il valore σ²_p · N / (N − (p + 1)). I φ̂ coincidono,
  la varianza delle innovazioni no: nel confronto con R si confrontano γ̂, PACF, p̂ e φ̂.

## 2. File in uscita (`conteggi_p/`)

Ogni versione scrive gli stessi tre file, con il nome della versione al posto di `seriale` (più `_float` e il suffisso dei conteggi o degli stream).

| file | contenuto |
|---|---|
| `tabella_p_seriale_M{M}.csv` | `n,p,d,d_usato,criterio,serie,p0,…,p10`: distribuzione di p̂ per classe, con d stimato e d vero, AIC e BIC |
| `errore_phi_seriale_M{M}.csv` | `n,p,d,d_usato,criterio,corrette,err_medio`: errore medio dei coefficienti sulle serie con p̂ = p |
| `identificazione_seriale_M{M}.csv` | prime 20 serie per n: `n,serie,p,d,d_hat,gamma0…gamma10,pacf1…pacf10,p_aic,p_bic,phi_aic1…10,phi_bic1…10` (%.17g) |

Le versioni GPU calcolano solo d̂ (`d_usato = stimato`): le loro righe vanno confrontate con le righe `stimato` del seriale
(`grep ',stimato,'` e `cmp`). I tempi vanno in `risultati_tempi/B*_identificazione*_M{M}.csv`.

## 3. OpenMP (B0): dettagli della reduction a mano

La soluzione (accumulatori privati `loc`, `omp for nowait`, `critical` con `somma_contatori`) è nella relazione. In più:

- **Perché non `private(acc)`**: dentro la regione il nome privato nasconderebbe quello condiviso, e non si potrebbe più sommare nella
  struct globale; inoltre `acc` è un puntatore, quindi `private(acc)` darebbe a ogni thread un puntatore non inizializzato, non una struct.
  Alternativa equivalente: `#pragma omp declare reduction` su `Accumulatori` con `somma_contatori` come operazione.
- **`loc` sullo stack** (circa 13 KB) e non con `malloc`: niente `free`, e dentro una regione `parallel` non si può uscire con `return`
  in caso di errore di allocazione.
- **`atomic` su ogni incremento** sarebbe corretto, ma: diverse operazioni atomiche per serie (circa 8, quindi M × 8 invece di T somme
  finali), thread che aggiornano la stessa classe si contendono le stesse righe di cache, e gli `atomic` andrebbero dentro `registra()`,
  condivisa con il seriale. L'effetto sui tempi sarebbe forse piccolo (non misurato): la scelta degli accumulatori privati è soprattutto più pulita.
- **`err_somma`** è un double sommato in ordine diverso dal seriale: può differire nelle ultime cifre (con le 6 cifre del CSV nella prova
  non è successo). I conteggi interi sono esatti.

## 4. Kernel B1-B3: uscita e validazione

- **Uscita AoS**: `out[tid]` è una struct `Identifica` di circa 364 byte in double. Le scritture non sono coalesced, ma avvengono una volta
  per serie contro n letture. Contiene anche γ̂ e PACF, che servono per il CSV e la validazione.
- **d̂ escluso** (−1, τ non definito, o 2, mai osservato nel dataset): `out[tid].N = -1`, si conta a parte come nel seriale.
- **Validazione** (serie i contro serie i % 10 000 del riferimento calcolato sulla CPU in double):
  - in double d̂ e p̂ (AIC e BIC) identici su tutte le serie, φ̂ entro 10⁻⁹ relativo. Byte per byte non è garantito: `nvcc` usa le FMA,
    quindi le ultime cifre di γ̂ e φ̂ possono cambiare; un p̂ diverso sarebbe possibile solo con AIC o BIC quasi pari fra due ordini;
  - in float si misurano errore su φ̂ e numero di d̂ e p̂ diversi, senza fallire.

## 5. B5: dettagli dei conteggi sulla GPU

Le quattro varianti (`-DCONTEGGI=0..3`) sono descritte nella relazione. La macro sceglie il codice con `#if`: nel binario finisce solo il
ramo scelto, quindi le altre varianti non pesano su registri e shared. In più:

- **`atomicAdd` su double** esiste da compute capability 6.0 (la GTX 1650 è 7.5).
- **Warp aggregation, contatori singoli** (`dhat_esclusi`, `costanti`): `__popc(__ballot_sync(0xffffffff, condizione))` = quanti lane
  hanno la condizione vera; un atomic dal lane 0.
- **Scartato `cg::coalesced_threads()`** dentro gli `if`: è corretto, ma dall'architettura Volta i lane di uno stesso ramo non sono garantiti
  riconvergenti. I gruppi possono essere più piccoli del warp (aggregazione opportunistica), quindi non misura la warp aggregation vera.
- **Le operazioni collettive** (`labeled_partition`, `reduce`, `__match_any_sync`) le devono chiamare tutti i lane del gruppo: mai dentro
  `if (thread_rank() == 0)`; il leader fa solo l'atomic.
- **Registri**: con il grid-stride uniforme la variante warp saliva a 133 registri → 1 blocco per SM, kernel fino all'11% più lento in double.
  `__launch_bounds__(NumThPerBlock, 2)` limita a 128 registri: 126, nessuno spill, 2 blocchi per SM come B3.
- **Azzeramento**: `cudaMemset` dell'accumulatore a ogni ripetizione, dentro il tempo misurato (gli atomics sommano).
- **Verifiche** (M = 10 007): le 8 combinazioni (4 varianti × double/float) validate come B3, accumulatori GPU = `registra` sull'host
  (`confronta_acc`, `err_somma` entro 10⁻⁹ relativo); `memcheck`, `racecheck`, `synccheck` senza errori su warp e blocco (M = 1000).

## 6. B6: dettagli degli stream

- **Un accumulatore per stream**, azzerato a ogni ripetizione. Ne basterebbe uno (gli atomics sono corretti fra kernel concorrenti), ma così
  azzeramento e copia restano dentro lo stream, senza sincronizzazioni fra stream.
- **Memoria GPU**: dipende da NSTREAM · B, non da M. Se i buffer non ci stanno, B si dimezza per quell'n.
- **B deve dividere 10 000** (le serie del file), così un blocco non scavalca la fine del file; non deve dividere M (l'ultimo blocco può essere più corto).
- **Nessuna chiamata bloccante** nel ciclo dei blocchi (copia sincrona, `cudaMalloc`): annullerebbe la sovrapposizione.
- **Tempi**: solo il totale, con l'orologio a muro: le parti si sovrappongono, quindi sommarle non ha senso.
- **Traccia**: `nsys` 2024.5.1 su questa macchina registra solo le chiamate API (driver CUDA 12.7 non supportato) e `nvvp` non parte con
  Java 11; `nvprof` funziona e il grafico si fa in R (`prestazioni-modulo-B.Rmd`, sezione 9.1). I tempi presi sotto profiler non si usano per le misure.

```bash
nvprof -f -o /tmp/b6_stream.nvprof ./identificazione_B6 40000 5000
nvprof -i /tmp/b6_stream.nvprof --print-gpu-trace --csv --normalized-time-unit ms --log-file risultati_tempi/traccia_B6.csv
```

## 7. B7: dettagli del CUDA Graph

- Le operazioni di una ripetizione stanno nella funzione `iterazioni()`: con `-DGRAFO=0` si chiama a ogni ripetizione (come B6), con
  `-DGRAFO=1` si cattura una volta per n.
- **Durante la cattura** sono vietate le operazioni bloccanti: sincronizzazioni, allocazioni, copie sincrone.
- **Puntatori e dimensioni sono fissati** nel grafo, il contenuto dei buffer può cambiare: serve un grafo per ogni n.
- **Validazione**: la passata finale usa gli stream, perché copia anche `out` e `d_hat`. Gli accumulatori dell'ultima ripetizione del grafo
  si confrontano comunque con `registra` sull'host.
- **Costo della cattura + istanza**: 0.15-0.35 ms con B = 5000, 1-2 ms con B = 625 a M = 10⁵; il primo n costa di più (1.2-3.6 ms).
