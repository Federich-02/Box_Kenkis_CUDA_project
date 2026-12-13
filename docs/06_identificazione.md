# Tappa 1c: identificazione dell'ordine p e stima AR (Yule-Walker)

Passi 2 e 3 di Box-Jenkins sulla serie resa stazionaria dall'ADF: autocovarianze, Durbin-Levinson, scelta di p con AIC e BIC,
coefficienti di Yule-Walker. Prima la versione seriale (riferimento), poi OpenMP e CUDA con parallelismo **tra le serie**
(scenario "molte serie corte", versioni B1-B3 / livello 2). L'ACF di **una serie lunga** (L1, L2, L4) è un esperimento separato, con serie
sintetiche da 10⁵-10⁷ campioni (`02_struttura_e_passi_progetto.md`, modulo B).

Convenzioni: double, autocovarianze con **divisore N**, media sottratta, p_max = 10, candidati k = 0..10 (come R `ar`).

## 1. Flusso per una serie

```
x (lunga n) ──adf_tau──► d̂ ──► w = Δ^d̂ x (al volo, lunga N = n − d̂) ──► γ̂_0 … γ̂_10
           ──Durbin-Levinson──► σ²_0 … σ²_10, PACF φ_11 … φ_10,10 ──► AIC(k), BIC(k) ──► p̂_AIC, p̂_BIC
           ──Durbin-Levinson fino a p̂──► φ̂_1 … φ̂_p̂
```

- **d usato:** prima d̂ stimato dall'ADF (pipeline reale), poi, per confronto, il d vero del `.meta`. Il risultato cambia solo per le serie
  con d̂ ≠ d (26.9% di quelle con d = 1, fra 19% e 34% secondo la classe; 13.4% di tutte le serie; doc 04, §5.2): il secondo calcolo si fa solo per quelle.
- d̂ = −1 (τ non definito) e d̂ = 2 (mai osservato nel dataset) si contano a parte e non si analizzano.

## 2. Autocovarianze

```
// x: serie originale (n valori), d in {0, 1}, h: lag massimo, gamma[0..h] in uscita
// ritorna N = n − d (numero di osservazioni di w), oppure −1 se gamma[0] <= 0
int autocovarianze(const T* x, int n, int d, int h, T* gamma):
    N = n − d
    w(t) = (d == 0) ? x[t] : x[t+1] − x[t]          // t = 0 .. N−1, senza materializzare w

    // passata 1: media
    media = (1/N) · Σ_{t=0}^{N−1} w(t)              // con d = 1 vale (x[n−1] − x[0]) / N (somma telescopica)

    // passata 2: autocovarianze con divisore N (non N − k)
    for k = 0 .. h:
        gamma[k] = (1/N) · Σ_{t=k}^{N−1} (w(t) − media) · (w(t−k) − media)

    return gamma[0] > 0 ? N : −1                    // serie costante: niente da stimare
```

- Il divisore N rende la matrice delle autocovarianze definita positiva: Durbin-Levinson è stabile e |φ_kk| < 1.
- Costo O(N·(h+1)): è la parte che domina. Nel seriale va bene il doppio ciclo; per la GPU la passata 2 si scrive come **un solo ciclo su t**
  con gli ultimi h valori centrati in una finestra scorrevole (registri) e h+1 accumulatori.
- `h` è un parametro (non fissato a 10): la stessa funzione fa da riferimento seriale anche per l'ACF delle serie lunghe (L1-L4).
- ACF, se serve: ρ_k = gamma[k] / gamma[0].

## 3. Durbin-Levinson

Risolve le equazioni di Yule-Walker per tutti gli ordini k = 1..kmax in una ricorsione O(kmax²). È la ricorsione di `pacf_to_phi`
del generatore usata al contrario.

```
// gamma[0..kmax] -> sigma2[0..kmax], pacf[1..kmax], phi[1..kmax] = coefficienti dell'AR(kmax)
void durbin_levinson(const T* gamma, int kmax, T* sigma2, T* pacf, T* phi):
    T tmp[PMAX_ANALISI + 1]
    sigma2[0] = gamma[0]
    for k = 1 .. kmax:
        num = gamma[k] − Σ_{j=1}^{k−1} phi[j] · gamma[k−j]
        a   = num / sigma2[k−1]                     // phi_kk = PACF al lag k
        for j = 1 .. k−1:  tmp[j] = phi[j] − a · phi[k−j]
        tmp[k] = a
        for j = 1 .. k:    phi[j] = tmp[j]          // due vettori: ogni nuovo phi[j] usa due valori vecchi
        pacf[k]   = a
        sigma2[k] = sigma2[k−1] · (1 − a·a)
```

- `PMAX_ANALISI` = 10 a compile time (dimensione degli array: sulla GPU devono essere fissi).
- La stessa funzione serve due volte: con kmax = 10 per avere σ²_k e PACF, poi con kmax = p̂ per avere i coefficienti dell'ordine scelto.
  Rifare la ricorsione costa O(p̂²) e evita di tenere la matrice 11×11 di tutti i φ_kj (troppi registri per thread sulla GPU).

## 4. AIC, BIC e scelta di p

```
for k = 0 .. 10:
    AIC[k] = N · log(sigma2[k]) + 2k
    BIC[k] = N · log(sigma2[k]) + k · log(N)
p_aic = argmin_k AIC[k]        // a parità vince il k più piccolo (confronto stretto <), come R
p_bic = argmin_k BIC[k]
```

N è il numero di osservazioni della serie su cui si stima (n − d̂). Atteso: AIC tende a sovrastimare p, BIC sovrastima meno (è consistente).

## 5. Coefficienti (Yule-Walker)

```
durbin_levinson(gamma, p_aic, sigma2_tmp, pacf_tmp, phi_aic)   // phi_aic[1..p_aic]
durbin_levinson(gamma, p_bic, sigma2_tmp, pacf_tmp, phi_bic)
sigma2_aic = sigma2[p_aic]                                      // varianza delle innovazioni
```

R in `ar(method = "yule-walker")` riporta come `var.pred` il valore σ²_p · N / (N − (p + 1)): convenzione diversa da dichiarare, i φ̂ coincidono.

## 6. Programma seriale `modulo_B/B0_identificazione_seriale.cpp`

Stessa struttura degli A0: argomento M con replica in memoria, limite di 2 GiB, uscite con `_M{M}`, 10 ripetizioni dei tempi.

```
per ogni n, per ogni serie i:
    r = adf_tau(x_i, n);  dh = scelta_d(r, CRIT)
    se dh < 0 o dh > 1: conta a parte, continua
    identifica(x_i, n, dh)  -> p_aic, p_bic, phi_aic, phi_bic          // d stimato
    se dh != d vero:  identifica(x_i, n, d vero)                        // altrimenti stesso risultato
    conteggi[d_usato][criterio][p vero][d vero][p̂] ++
    se p̂ == p vero: accumula l'errore dei coefficienti |φ̂_j − φ_j|, j = 1..p (φ veri dal .meta)
    se i < 20: salva gamma, pacf, p̂, φ̂ per il confronto con R
```

Il tempo misurato comprende tutta la pipeline per serie (ADF + autocovarianze + Durbin-Levinson): è ciò che si parallelizzerà.

Uscite (nomi da confermare quando si scrive il codice):

| file | contenuto |
|---|---|
| `conteggi_p/tabella_p_seriale_M{M}.csv` | `n,p,d,d_usato,criterio,serie,p0,…,p10`: distribuzione di p̂ per classe, con d stimato e d vero, AIC e BIC |
| `conteggi_p/errore_phi_seriale_M{M}.csv` | `n,p,d,d_usato,criterio,corrette,err_medio`: errore medio dei coefficienti sulle serie con p̂ = p |
| `conteggi_p/identificazione_seriale_M{M}.csv` | prime 20 serie per n: `n,serie,p,d,d_hat,gamma0…gamma10,pacf1…pacf10,p_aic,p_bic,phi_aic1…10,phi_bic1…10` (%.17g) |
| `risultati_tempi/B0_identificazione_seriale_M{M}.csv` | tempi, stesso formato degli A0 |

## 7. Verifiche

**Test unitari** (`test/test_identificazione.cpp`):

1. `autocovarianze` su x = {1, 2, 3, 4}, d = 0: media 2.5, γ₀ = 1.25, γ₁ = 0.3125. Con d = 1 la serie differenziata è costante: deve restituire −1.
2. Durbin-Levinson su un AR(1) teorico, φ = 0.6, γ_k = φ^k / (1 − φ²): φ_11 = 0.6, φ_kk = 0 per k ≥ 2, σ²_k = 1 per k ≥ 1 (tolleranza 10⁻¹²).
3. Coerenza con il generatore: PACF (0.5, 0.4) → `pacf_to_phi` → φ = (0.3, 0.4); autocorrelazioni teoriche dell'AR(2)
   (ρ₁ = φ₁/(1 − φ₂), ρ_k = φ₁ρ_{k−1} + φ₂ρ_{k−2}) → Durbin-Levinson deve ridare PACF (0.5, 0.4, 0, …) e φ = (0.3, 0.4).

**Confronto con R** (`report_statistici/confronto-identificazione.Rmd`) sulle prime 20 serie per n, sulla serie differenziata d̂ volte:

| quantità | R | tolleranza |
|---|---|---|
| γ̂_0..γ̂_10 | `acf(w, lag.max = 10, type = "covariance", demean = TRUE)$acf` | 10⁻⁹ relativa |
| PACF | `ar(w, aic = TRUE, order.max = 10, method = "yule-walker", demean = TRUE)$partialacf` | 10⁻⁹ |
| p̂ AIC | `$order` dello stesso `ar` | uguale |
| φ̂ AIC | `$ar` | 10⁻⁹ |
| p̂ BIC | dalle differenze `$aic` di R: BIC(k) − BIC(k₀) = AIC(k) − AIC(k₀) − 2(k − k₀) + (k − k₀)·log N | uguale |

R calcola l'AIC come N·log σ²_k + 2k + 2 (costante per la media) e lo riporta come differenza dal minimo: la scelta coincide.

## 8. Parallelizzazione (dopo il seriale)

| parte | costo per serie | parallelismo |
|---|---|---|
| ADF + autocovarianze | O(n · 11) | tra serie; dentro la serie solo con riduzioni (L1-L4, serie lunghe) |
| Durbin-Levinson, AIC/BIC | O(p_max²) ≈ 100 operazioni | solo tra serie: la ricorsione in k è sequenziale |

- **OpenMP:** `parallel for` sulle serie, reduction sui conteggi (come A0).
- **CUDA:** un thread per serie, layout `[t][serie]` (coalesced, come A2), finestra scorrevole di 10 valori e 11 accumulatori in registri:
  da misurare l'effetto sull'occupazione. Possibile fusione con l'ADF in un solo kernel (una lettura della serie), con il problema che d̂
  si conosce solo alla fine della passata dell'ADF.
- **Divergenza:** d diverso tra le serie di un warp; si evita con w(t) = x[t+d] − d·x[t+d−1] senza `if` nel ciclo.
- Validazione: tabella di p̂ identica al seriale in double; in float si misurano le differenze, come per l'ADF.

## 9. Versione OpenMP `modulo_B/B0_identificazione_openmp.cpp`

Stessa struttura di A0 OpenMP: per ogni n, cicli su schedule (static, dynamic, guided, impostati con `omp_set_schedule` e usati con
`schedule(runtime)`), su T = 1, 2, 4, 6, 8, 12 e sulle 10 ripetizioni. Il corpo del ciclo sulle serie è identico al seriale.
Uscite con `_openmp` al posto di `_seriale`; i tre CSV di `conteggi_p/` devono risultare identici a quelli del seriale (`cmp`).

### 9.1 Perché non basta una `reduction`

Nel seriale i risultati si raccolgono in una struct `Accumulatori` (conteggi di p̂, serie corrette, somma degli errori su φ, contatori),
riempita da `registra()`. Nella versione parallela più thread registrano serie diverse **nella stessa classe**, quindi negli stessi
contatori: senza protezione gli incrementi si perdono (race condition).

- `reduction(+: acc->conteggi[:N], …)` **non compila**: nella clausola sono ammesse variabili o sezioni di array di una variabile,
  non campi raggiunti attraverso un puntatore (`->`).
- Anche se compilasse, `registra(acc, …)` scriverebbe attraverso il puntatore nella struct **condivisa**, non nelle copie private
  della reduction: la race resterebbe.

### 9.2 Soluzione: accumulatori privati e somma finale (reduction "a mano")

```cpp
#pragma omp parallel num_threads(T)            // solo parallel: lo schedule va sul for interno
{
    Accumulatori loc;                          // dichiarato dentro la regione: privato di ogni thread
    memset(&loc, 0, sizeof loc);

    #pragma omp for schedule(runtime) nowait
    for (int i = 0; i < m; i++) {
        ...                                    // come nel seriale, ma registra(&loc, ...) e loc.dhat_esclusi++
    }

    #pragma omp critical
    somma_contatori(acc, &loc);                // una volta per thread
}                                              // barriera implicita: acc e' completo prima di t1
```

- Ogni thread accumula le sue serie in `loc` senza conflitti; alla fine somma `loc` nella struct condivisa `acc`. La somma è in una
  sezione `critical` (un thread alla volta), ma avviene **T volte per ripetizione**, non una volta per serie: il costo è trascurabile.
- `somma_contatori` (in `identificazione.h`, parte solo CPU) somma campo per campo `conteggi`, `corrette`, `err_somma`,
  `dhat_esclusi`, `costanti`. Servirà anche per CUDA (somma dei risultati per block o per lancio).
- `nowait`: senza la barriera di fine `for` ogni thread passa subito alla somma; la barriera alla fine della regione `parallel`
  garantisce che tutti abbiano sommato prima di leggere `t1`.
- `loc` sullo stack (circa 13 KB) e non con `malloc`: niente `free` da ricordare, e dentro una regione `parallel` non si può uscire
  con `return` in caso di errore di allocazione.
- Perché due nomi diversi (`loc` e `acc`) e non `private(acc)`: dentro la regione il nome privato nasconderebbe quello condiviso, e non
  si potrebbe più sommare nella struct globale; inoltre `acc` è un puntatore, quindi `private(acc)` darebbe a ogni thread un puntatore
  non inizializzato e non una struct. Alternativa equivalente: `#pragma omp declare reduction` su `Accumulatori` con
  `somma_contatori` come operazione.
- `err_somma` è un double sommato in ordine diverso dal seriale: il risultato può differire nelle ultime cifre (con le 6 cifre scritte
  nel CSV nella prova non è successo). I conteggi interi sono esatti.

Le tre direttive però funzionano in modo diverso:

- `atomic`: rende indivisibile una singola operazione su una variabile condivisa. Non c'è nessuna copia privata, e ogni aggiornamento va subito nella memoria condivisa.
- `critical`: un solo thread alla volta esegue un intero blocco di codice.
- `reduction`: copie private durante il ciclo, quindi nessuna sincronizzazione, più una combinazione finale. È quello che abbiamo fatto a mano con loc più critical.
Il problema di atomic non è la correttezza ma il costo e dove andrebbe scritto.

#### `atomic` invece degli accumulatori privati

Sarebbe **corretto**: `#pragma omp atomic` su ogni incremento rende indivisibile quella singola operazione sulla memoria condivisa
(`atomic` vale per un'istruzione su una variabile, `critical` per un blocco intero, `reduction` usa copie private e somma alla fine senza
nessuna sincronizzazione durante il ciclo). Però:

- ci sarebbero diverse operazioni atomiche **per serie** (2 conteggi, 2 `corrette`, 2 `err_somma` per ogni d usato), quindi M × ~8
  invece di T somme finali; i thread che aggiornano la stessa classe si contendono le stesse righe di cache;
- gli `atomic` andrebbero dentro `registra()`, che è condivisa con il seriale (dove non servono) e con le future versioni.

Il costo per serie (ADF + autocovarianze, O(12 n)) è molto più grande, quindi l'effetto sui tempi sarebbe forse piccolo (non misurato);
la scelta degli accumulatori privati è soprattutto più pulita.

### 9.3 Righe del CSV per il confronto con R

Nel seriale `csv[ncsv++] = …` aggiunge le prime 20 serie una dietro l'altra. In parallelo `ncsv++` sarebbe una race (due thread possono
leggere lo stesso valore e scrivere nella stessa riga) e con gli schedule dinamici le righe uscirebbero in ordine diverso. Quindi:

1. nel ciclo parallelo la serie i scrive **sempre in `csv[i]`** (posizione fissa: nessun contatore condiviso, nessuna riga contesa)
   e segna `csv_valida[i] = true`; se d̂ è escluso (−1 o 2) la posizione resta vuota;
2. dopo i cicli, in seriale, si **compattano** le righe valide in testa all'array, nell'ordine delle serie:

```cpp
ncsv = 0;
for (int i = 0; i < NCSV && i < m; i++)
    if (csv_valida[i]) csv[ncsv++] = csv[i];   // ncsv <= i: non si sovrascrive mai una riga ancora da leggere
```

```
prima:  csv = [r0, r1, --, r3, r4]   csv_valida = [1, 1, 0, 1, 1]
dopo:   csv = [r0, r1, r3, r4, ...]  ncsv = 4  -> scrivi_identificazione scrive le prime 4 righe
```

Il risultato è lo stesso array del seriale. Nel dataset nessuna serie ha d̂ escluso, quindi in pratica ogni riga si copia su se stessa:
il passaggio serve a restare uguali al seriale anche nei casi rari.

### 9.4 Risultati (M = 10⁴)

Correttezza: `cmp` dei tre CSV di `conteggi_p/` con il seriale, nessuna differenza. Lancio completo circa 3-4 minuti
(3 schedule × 6 T × 10 ripetizioni = 180 passate sul dataset).

Seriale, tempo mediano per ripetizione (senza la prima): 0.023 s (n = 128) … 0.156 s (n = 1024) … 1.24 s (n = 8192).
Speedup sul seriale (mediane senza la prima ripetizione):

| schedule | T | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|---|---|---|
| static | 6 | 3.41 | 3.36 | 3.59 | 3.20 | 4.33 | 3.37 | 3.64 |
| static | 12 | 6.01 | 6.30 | 5.43 | 5.37 | 6.88 | 5.77 | 5.37 |
| dynamic | 6 | 4.42 | 4.73 | 3.89 | 4.05 | 5.59 | 4.18 | 3.97 |
| dynamic | 12 | 5.91 | 5.17 | 5.44 | 5.36 | 7.50 | 5.96 | 5.72 |
| guided | 6 | 5.45 | 5.13 | 4.38 | 4.16 | 5.74 | 4.11 | 3.99 |
| guided | 8 | 4.57 | 4.75 | 4.30 | 4.49 | 6.15 | 5.01 | 4.77 |
| guided | 12 | 5.95 | 6.26 | 5.54 | 5.36 | 7.49 | 5.94 | 5.70 |

- Con T = 12 i tre schedule sono vicini (circa 5.4-6.3). Il lavoro per serie dipende solo da n, non dalla classe: il carico è regolare.
  Come nel modulo A il guadagno oltre 6 thread (core fisici) viene dall'hyper-threading.
- n = 2048: speedup più alti di circa il 25% anche con T = 1 (1.22-1.24). Il tempo del seriale a n = 2048 è anomalo (0.40 s invece
  dei circa 0.31 s attesi dal raddoppio di n): probabilmente un disturbo durante il lancio del seriale (non verificato, da rilanciare).
- Configurazione di riferimento: guided T = 12, come per A0 con M grande (doc 05).

## 10. Risultati statistici (seriale, M = 10⁴, tutte le serie)

Grafici e confronto con R in `report_statistici/confronto-identificazione.Rmd`. Confronto con R sulle prime 20 serie di ogni n
(sezione 1 del report): **esito da riportare qui dopo il knit**. Il controllo indipendente in Python (Yule-Walker con eliminazione di
Gauss, 140 serie) aveva dato γ̂ e p̂ identici e φ̂ entro 4·10⁻¹³.

**Frazione di serie con p̂ = p** (classi p = 1..5 insieme, 1000 serie per classe, errore standard circa 0.6 punti per 5000 serie):

| n | d = 0, AIC | d = 0, BIC | d = 1 vero, AIC | d = 1 vero, BIC | d = 1 stimato, AIC | d = 1 stimato, BIC |
|---|---|---|---|---|---|---|
| 128 | 73.8% | 92.9% | 74.4% | 92.9% | 55.9% | 69.8% |
| 256 | 73.3% | 97.7% | 72.6% | 97.7% | 53.7% | 72.6% |
| 512 | 72.9% | 98.7% | 73.0% | 98.3% | 53.5% | 72.0% |
| 1024 | 72.8% | 98.8% | 72.4% | 99.2% | 52.7% | 71.7% |
| 2048 | 73.5% | 99.4% | 72.8% | 99.3% | 53.8% | 72.9% |
| 4096 | 72.8% | 99.5% | 72.6% | 99.6% | 53.6% | 73.4% |
| 8192 | 72.9% | 99.6% | 72.8% | 99.7% | 53.1% | 72.5% |

Per d = 0 i valori con d stimato e d vero coincidono (l'ADF non sbaglia mai su d = 0).

- **BIC** è consistente: da 93% a n = 128 a oltre 99% da n = 2048. **AIC** resta intorno al 73% a ogni n; gli errori sono quasi tutti
  sovrastime (p̂ > p nel 26-27% delle serie), come atteso da una penalità 2k che non cresce con N.
- **Con d stimato** e d = 1 la frazione scende (BIC circa 72%, AIC circa 54%) e non migliora con n: è l'errore dell'ADF (circa 27% delle
  serie con d = 1) che si propaga. Quando d̂ = 0 su una serie integrata, l'AR sui livelli assorbe la radice unitaria con un ritardo in
  più: p̂ = p + 1 è il 68% degli errori di BIC e il 41% di quelli di AIC (su tutte le n).

**Errore dei coefficienti** (media di |φ̂_j − φ_j| sulle serie con p̂ = p, BIC, d vero): 0.060-0.077 a n = 128, 0.021-0.023 a n = 1024,
0.0074-0.0080 a n = 8192, secondo la classe. Pendenza in scala log-log −0.52, attesa −0.5 (errore standard di Yule-Walker ∝ 1/√N).
Con d stimato e d = 1, a n grandi l'errore è più alto e irregolare (p = 3, n = 8192: 0.012 contro 0.0074 con d vero): ipotesi, serie
con d̂ sbagliato ma p̂ = p per caso, con coefficienti distorti dalla radice unitaria (non verificato).

## 11. Prossimi passi

- Kernel CUDA dell'identificazione: un thread per serie, layout `[t][serie]` come A2 (§8), validato contro le tabelle del seriale.
- Variazione di M: rimandata alla fine, su tutte le versioni insieme. `replica()` copia le stesse 10⁴ serie, quindi non cambia le
  frazioni; sulla CPU, nel modulo A, il costo per campione era quasi costante in M (doc 05, §4). Conta per la GPU.

## 12. Kernel CUDA dell'identificazione (schema, da scrivere)

Due versioni, come A1 e A2 (nomi nel doc 02): **B1** `modulo_B/B1_identificazione.cu`, un thread per serie, layout `[serie][t]`
(nessuna trasposta, `passo` = 1); **B2**, stesso kernel su layout `[t][serie]` (`passo` = m). Eseguibili con `_float` per la versione
in float. Lo schema sotto è scritto per B2; B1 è lo stesso senza trasposta.

### 12.1 Decisioni

- **Solo d̂ nel primo kernel.** Il secondo calcolo con il d vero (serie con d̂ ≠ d, 13.4% del totale) dentro il kernel sarebbe un `if`
  divergente: in un warp di 32 serie la probabilità che nessuna ne abbia bisogno è 0.866³² ≈ 1%, quindi quasi ogni warp pagherebbe il
  secondo passaggio (ipotesi da misurare). Varianti da misurare dopo: (a) calcolare sempre d = 0 e d = 1 (costo circa doppio, nessun ramo);
  (b) secondo kernel solo sulle serie con d̂ ≠ d, con una lista di indici costruita sull'host (letture non più coalesced).
- **Raccolta dei risultati sull'host.** Il kernel scrive per ogni serie d̂ e il risultato di `identifica`; `registra` e le `scrivi_*`
  girano sull'host come nel seriale (solo d usato = stimato). Conteggi con atomics sulla GPU: rimandati ad A5.
- **Una sola sorgente per CPU e GPU.** Invece di copiare `autocovarianze` in una versione `_trasp` (come `adf_tau_trasp`), si aggiunge
  un parametro `passo` con valore predefinito 1: il valore al tempo t è `x[(size_t)passo * t]`. Il seriale resta identico (passo 1),
  il kernel passa `passo = m` e `x = &dati[tid]`.

### 12.2 Funzioni (in `identificazione.h`)

```
valore_w(x, t, d, passo)        = (d == 0) ? x[passo*t] : x[passo*(t+1)] - x[passo*t]
autocovarianze(x, n, d, h, gamma, passo = 1)
identifica(x, n, d, passo = 1)  -> Identifica<T>
```

- Il ternario in `valore_w` diventa una selezione senza salto (predicazione): serie con d diverso nello stesso warp **non** divergono
  qui. Attenzione alla formula senza `if` w(t) = x[t+d] − d·x[t+d−1] del §8: con d = 0 e t = 0 legge x[−1], fuori dalla serie.
- `autocovarianze` fa h + 2 = 12 passate sulla serie (media + un ciclo per lag): ogni passata è coalesced, ma la serie si rilegge 12 volte
  dalla memoria globale (o da L2). Variante da misurare: **finestra scorrevole**, 2 passate (media, poi un solo ciclo su t con gli ultimi
  10 valori centrati e 11 accumulatori; con `#pragma unroll` gli indici della finestra sono costanti e restano in registri).

### 12.3 Kernel

```
__global__ void kernel_identifica(const real* dati, int m, int n, int* d_hat, Identifica<real>* out):
    tid = blockIdx.x * blockDim.x + threadIdx.x
    if tid >= m: return
    x  = &dati[tid]                                       // serie tid in layout [t][serie]
    r  = adf_tau_trasp(x, n, m);   dh = scelta_d(r, CRIT)
    d_hat[tid] = dh
    if dh == 0 o dh == 1:  out[tid] = identifica(x, n, dh, m)
    else:                  out[tid].N = -1                // escluso, come nel seriale
```

- Uscita AoS (`out[tid]` è una struct di circa 360 byte in double): scritture non coalesced, ma una volta per serie contro n letture.
  A n = 128 l'uscita è circa un terzo dell'ingresso: se pesa, variante SoA (`p_aic[serie]`, `phi_aic[j][serie]`, ...).
- Prima versione: tutta la struct, così l'host ha anche γ̂ e PACF per il CSV e la validazione. Poi si può ridurre a N, p̂, φ̂.

### 12.4 Host (come A2)

Per ogni n: lettura → **riferimento CPU** (`identifica` in double sulle m_file serie del file, prima di convertire) → `converti_reale`
→ `replica` → `trasposta_dati` → `cudaMalloc` → 10 ripetizioni con eventi (kernel e totale con H2D e D2H) → `registra` sull'host per le
m serie → validazione → `scrivi_tabella_p`, `scrivi_errore_phi`, `scrivi_identificazione` con nomi `_B1` / `_B2` (e `SUFFISSO_TIPO`).

**Validazione** (serie i contro serie i % m_file del riferimento):
- in double: d̂ e p̂ (AIC e BIC) identici su tutte le serie, φ̂ entro 10⁻⁹ relativo. Byte per byte non è garantito: nvcc usa le FMA
  (moltiplicazione e somma in un'unica operazione), quindi le ultime cifre di γ̂ e φ̂ possono cambiare; un p̂ diverso è possibile solo
  con AIC o BIC quasi pari fra due ordini (da segnalare, non nascondere). Le righe `stimato` di `tabella_p` vanno confrontate con il
  seriale (`grep ',stimato,'` e `cmp`).
- in float: si misurano errore su φ̂, numero di d̂ e p̂ diversi, senza fallire (come A1/A2 float).

### 12.5 Registri e occupazione (misurato con `nvcc -O3 -Xptxas -v`)

Prova con un kernel che chiama `adf_tau` e `identifica` (layout `[serie][t]`, prima della modifica con `passo`):

| tipo | registri per thread | stack frame (memoria locale) | spill |
|---|---|---|---|
| double | 121 | 456 byte | 0 |
| float | 67 | 232 byte | 0 |

- Lo stack frame sono gli array locali (`gamma`, `pacf`, `phi`, `sigma2`, `tmp`): indicizzati con indici variabili (cicli fino a p̂),
  non possono stare nei registri e vanno in **memoria locale** (globale, cache L1). Non sono spill: è la scelta del compilatore.
  Effetto sui tempi da misurare (`nsys`/Nsight Compute).
- Occupazione teorica (calcolata, non misurata), 65 536 registri per SM, massimo 32 warp per SM: double 121 → 128 registri per thread
  → 16 warp per SM (50%); float 67 → 72 → 28 warp (87.5%). In double il limite pesa poco, perché il kernel è comunque limitato
  dall'FP64 (1/32 dell'FP32 sulla GTX 1650); in float è più probabile che conti.
- Da ricontrollare con `-Xptxas -v` sul kernel vero (con `passo` e `adf_tau_trasp`) e dopo la variante con finestra scorrevole.

## 13. Conteggi sulla GPU (B5, `modulo_B/B5_identificazione.cu`)

### 13.1 Cosa si conta e perché spostarlo sulla GPU

Fino a B4 ogni serie rimanda all'host la sua struct `Identifica` (≈ 364 byte in double, 3.7 MB con M = 10⁴), e `registra`
(`identificazione.h`) costruisce sull'host l'istogramma `Accumulatori`:

| campo | tipo | celle | cosa conta |
|---|---|---|---|
| `conteggi[classe][p̂]` | int | 48 × 11 = 528 | distribuzione di p̂ per classe (d usato, criterio, p vero, d vero) |
| `corrette[classe]` | int | 48 | serie con p̂ = p vero (p ≥ 1) |
| `err_somma[classe]` | **double** | 48 | somma degli errori medi \|φ̂ − φ\| di queste serie: è una somma, non un conteggio |
| `dhat_esclusi`, `costanti` | int | 1 + 1 | d̂ = −1 o 2; serie con γ̂₀ ≤ 0 |

Sulla GPU `du` (d usato) vale sempre 0 (solo d̂), quindi metà delle classi resta vuota. Spostando i conteggi nel kernel si copiano
H→D i `meta` (48 B per serie, ≈ 0.5 MB) e D→H solo gli `Accumulatori` (≈ 2.7 KB). È un **istogramma** con molte serie che cadono
nella stessa cella: il problema classico delle scritture concorrenti sullo stesso indirizzo.

### 13.2 Le quattro varianti (`-DCONTEGGI=0..3`, un solo file)

La macro sceglie il codice con `#if CONTEGGI == ...`: nel binario finisce solo il ramo scelto (le altre varianti non pesano su
registri e shared). Suffisso `SUF_CONTEGGI` nei nomi dei file (`_host`, `_atomic`, `_warp`, `_blocco`); target del Makefile
`identificazione_B5_{host,atomic,warp,blocco}[_float]`.

**0. host (riferimento).** Come B3: copia D→H di `out` e `d_hat` dentro il tempo misurato, poi `registra` sull'host cronometrato con
`now_sec()` (riga `_registra` del CSV). Il `_totale` di tutte le varianti arriva fino agli accumulatori pronti sull'host, quindi
per la variante 0 comprende `registra`.

**1. atomics globali.** `registra_atomic` = `registra` con `atomicAdd` al posto di `++` e `+=`: circa 3 atomics per serie
(AIC, BIC, più `corrette` ed `err_somma` quando p̂ = p). Le serie di una stessa classe colpiscono lo stesso indirizzo: gli atomics
sulla stessa cella si **serializzano** (contesa). `atomicAdd` su double esiste da compute capability 6.0.

**2. warp aggregation.** Prima di andare in memoria globale i lane del warp si mettono d'accordo: chi ha la stessa chiave
(indice della cella) forma un gruppo, e un solo lane (leader) fa un atomic con il totale del gruppo.
```cpp
const unsigned gruppo = __match_any_sync(0xffffffff, chiave);   // lane con la mia stessa chiave (bit a 1)
if (chiave >= 0 && lane == __ffs(gruppo) - 1)                    // leader: lane più basso del gruppo
    atomicAdd(&a->conteggi[chiave], __popc(gruppo));             // __popc = numero di lane del gruppo
```
- `__match_any_sync(mask, v)`: maschera dei lane (fra quelli di `mask`) con lo stesso valore `v`; `__ffs(x)`: posizione del primo
  bit a 1 (da 1); `__popc(x)`: numero di bit a 1. Ogni lane calcola la sua maschera, ma i lane dello stesso gruppo ottengono la
  stessa, quindi sono d'accordo sul leader senza comunicare.
- Contatori singoli (`dhat_esclusi`, `costanti`): `__popc(__ballot_sync(0xffffffff, condizione))` = quanti lane hanno la condizione
  vera; un atomic dal lane 0.
- `err_somma` (somma di double): serve la somma dei valori del gruppo, scomoda con gli shuffle su una maschera qualsiasi; si usano i
  cooperative groups: `cg::labeled_partition(warp, chiave)` (gruppo dei lane con la stessa chiave, come `__match_any_sync`) e
  `cg::reduce(g, e, cg::plus<double>())` (header `<cooperative_groups/reduce.h>`), poi un atomic dal `thread_rank() == 0`.
- **Tutti i 32 lane devono arrivare alle primitive** con maschera piena: si chiama `registra_warp` fuori da ogni `if`, con chiave −1
  per "niente da contare" (lane senza serie, d̂ escluso, p̂ ≠ p). Per questo il ciclo è un **grid-stride uniforme**:
  `for (base = blockIdx.x * blockDim.x; base < m; base += stride) { i = base + threadIdx.x; attiva = i < m; ... }`
  (base uguale in tutto il blocco: i lane di un warp fanno lo stesso numero di giri).
- Scartato: `cg::coalesced_threads()` dentro gli `if`. È corretto (i lane attivi formano il gruppo), ma dall'architettura Volta i
  lane di uno stesso ramo non sono garantiti riconvergenti: i gruppi possono essere più piccoli del warp (aggregazione
  **opportunistica**), quindi non misura la warp aggregation vera.
- Le operazioni collettive (`labeled_partition`, `reduce`, `__match_any_sync`) le devono chiamare **tutti** i lane del gruppo:
  mai dentro `if (thread_rank() == 0)`; il leader fa solo l'atomic.

**3. block aggregation.** Un istogramma per blocco in **shared memory** (`__shared__ Accumulatori acc_sh`, ≈ 2.7 KB):
1. azzeramento cooperativo (ogni thread azzera le celle `threadIdx.x, threadIdx.x + blockDim.x, ...`), poi `__syncthreads()`;
2. nel ciclo, la stessa `registra_atomic` della variante 1 ma su `&acc_sh` (`atomicAdd` funziona su indirizzi globali e shared);
3. dopo il ciclo `__syncthreads()`, poi ogni thread riversa le sue celle **non nulle** nell'accumulatore globale.

Le due barriere sono fuori dal ciclo grid-stride, quindi le raggiungono tutti i thread del blocco. Atomics globali: uno per cella non
nulla per blocco (con 28 blocchi al più 28 × 626 celle, in pratica molte meno) invece che ~3 per serie; gli atomics in shared fra
i 256 thread del blocco hanno ancora contesa sulle celle frequenti, ma sono molto più veloci di quelli globali.

### 13.3 Dettagli e verifiche

- **Ordine delle somme**: `err_somma` sulla GPU somma in un ordine diverso dall'host (e diverso a ogni lancio): uguale entro
  `TOL_ERR = 1e-9` relativo; i conteggi interi devono essere identici. Il programma rifà `registra` sull'host sugli stessi `out`
  (copiati dopo le ripetizioni, fuori dal tempo) e confronta (`confronta_acc`): se non tornano la validazione fallisce.
- **Azzeramento a ogni ripetizione**: `cudaMemset(acc_dev, 0, ...)` dentro il tempo misurato (gli atomics sommano).
- **Registri**: con il grid-stride uniforme la variante warp saliva a 133 registri → 1 blocco per SM, kernel fino all'11% più lento
  in double. `__launch_bounds__(NumThPerBlock, 2)` limita a 128 registri: 126, nessuno spill, 2 blocchi per SM come B3.
- Verificato (M = 10 007, 07-08/12): tutte le 8 combinazioni (4 varianti × double/float) con validazione come B3 e accumulatori
  GPU/host identici; `memcheck`, `racecheck`, `synccheck` senza errori su warp e blocco (M = 1000).

### 13.4 Risultati (M = 10⁴, un lancio dell'08/12; dettagli in `prestazioni-modulo-B.Rmd`, sezione 8)

- Correttezza: le 4 varianti identiche fra loro e a B3; accumulatori GPU = `registra` sull'host.
- Conteggi sull'host: copia D→H di `out` + `registra` ≈ 0.9 ms in double e 0.5 ms in float, costante in n (16% del totale a n = 128
  in double, 28% in float; < 1% a n = 8192).
- Conteggi sulla GPU (atomic o blocco): totale a n = 128 da 5.16 a 3.72 ms in double (1.39 volte) e da 1.72 a 1.44 ms in float
  (1.19 volte); da n = 1024 differenze entro il 3%.
- Atomics globali e block aggregation hanno lo stesso tempo di kernel: la contesa è bassa (2-4 atomics per serie contro migliaia di
  operazioni di calcolo; ipotesi). La warp aggregation è più lenta (kernel +6-8% in double, +20-28% in float a n = 1024-4096):
  le primitive collettive si pagano per ogni serie anche senza contesa da risparmiare (ipotesi).
- Scelta per la versione finale: conteggi sulla GPU con atomics semplici (o blocco).
- Da ricontrollare: kernel della variante host più lento a n ≤ 512 in double; kernel float di B5 ≈ 15% più lento di B3 a n = 8192
  anche senza conteggi (struttura del kernel, ipotesi).

## 14. Blocchi di serie e stream (B6, `modulo_B/B6_identificazione.cu`)

### 14.1 Perché

Fino a B5 tutte le M serie si copiano sulla GPU insieme: M è limitato dalla memoria della GPU (4 GB) e durante la copia la GPU non calcola
(a n = 4096 in double circa 27 ms di copia su 105). B6 divide le serie in **blocchi di B** e li assegna a turno a `NSTREAM` stream
(il blocco b va allo stream `b % NSTREAM`).

### 14.2 Come funziona

```
per ogni blocco b:
    s = b % NSTREAM                         // stream
    copia H→D di dati e meta                // cudaMemcpyAsync, da memoria pinned
    trasposta                               // sullo stream s
    kernel (ADF + identificazione + atomics sull'accumulatore dello stream s)
copia D→H degli accumulatori, attesa degli stream, somma sull'host
```

- **Dentro uno stream** le operazioni sono in ordine: il blocco b + NSTREAM riusa i buffer solo quando il blocco b ha finito, senza altre attese.
- **Fra stream diversi** non c'è ordine: la copia di un blocco può avvenire durante il kernel di un altro. Le copie H→D invece non si
  sovrappongono fra loro.
- **Condizioni**: memoria pinned e copie asincrone. Una sola chiamata bloccante nel ciclo (copia sincrona, `cudaMalloc`) annullerebbe
  la sovrapposizione.
- **Un accumulatore per stream**, azzerato a ogni ripetizione. Basterebbe anche uno solo (gli atomics sono corretti fra kernel
  concorrenti), ma così azzeramento e copia restano dentro lo stream, senza sincronizzazioni fra stream.
- **Memoria GPU**: dipende da NSTREAM · B, non da M. Se i buffer non ci stanno, B si dimezza per quell'n.
- **B deve dividere 10 000** (le serie del file): così un blocco non scavalca la fine del file. Non deve dividere M: l'ultimo blocco
  può essere più corto.
- **M > 10 000**: la serie s usa i dati della serie `s % 10000` del file, riletti dallo stesso buffer pinned. Il confronto è onesto: ogni blocco
  passa su PCIe. Non si misura il caricamento di dati nuovi nel buffer (da scrivere nella relazione).
- **Tempi**: solo il totale, con l'orologio a muro: le parti si sovrappongono, quindi sommarle non ha senso.

### 14.3 Come si vede la sovrapposizione

`nsys` 2024.5.1 su questa macchina registra solo le chiamate API e segnala che il driver (CUDA 12.7) non è supportato; `nvvp` è installato ma non
parte con Java 11. `nvprof` invece funziona, e il grafico si fa in R:

```bash
nvprof -f -o /tmp/b6_stream.nvprof ./identificazione_B6 40000 5000
nvprof -i /tmp/b6_stream.nvprof --print-gpu-trace --csv --normalized-time-unit ms --log-file risultati_tempi/traccia_B6.csv
```

I tempi presi sotto profiler non si usano per le misure.

I comandi completi per rilanciare le misure di B6 (e B7) sono in `07_comandi.md`.

### 14.4 Risultati (un lancio del 10/12; dettagli in `prestazioni-modulo-B.Rmd`, sezione 9)

- Correttezza: in double tutto identico alla CPU in tutte le configurazioni, anche con M = 10⁵; accumulatori GPU = `registra` sull'host.
- Riferimento: 1 stream con B = 10 000. Con 1 stream e B = 5000 la GPU non si riempie e il guadagno degli stream sarebbe gonfiato.
- 3 stream con B = 5000, guadagno sul riferimento: **M = 10⁵** 1.43-1.48 in double e 1.39-1.66 in float; **M = 10⁴** (2 soli blocchi) 1.04-1.11
  in double (1.10-1.18 nella rimisura di B7) e 1.07-1.16 in float.
- Speedup su OpenMP misurato con M = 10⁵: 1.6-1.8 in double, 4.5-6.0 in float. Il tempo OpenMP non è proporzionale a M per le serie corte
  (a n = 128 con M = 10⁵ è 6.5 volte quello con M = 10⁴).
- Traccia (M = 40 000, 8 blocchi): circa l'88% del tempo di copia è sovrapposto al calcolo (resta fuori la prima copia), la GPU calcola per
  il 96% del tempo, con almeno due kernel insieme per il 60%.
- B = 2500 è più lento di B = 5000 (a M = 10⁵: 8-9% in double, 14-27% in float): kernel troppo piccoli per riempire la GPU (ipotesi).
- Il primo lancio dopo una pausa è più lento per n ≤ 512 (verificato): nelle misure finali va fatto prima un lancio a vuoto.
- Scelta per la versione finale: 3 stream con B = 5000.

## 15. CUDA Graph (B7, `modulo_B/B7_identificazione.cu`)

### 15.1 Perché

Con gli stream l'host risottomette tutte le operazioni a ogni ripetizione: 4 per blocco (2 copie, trasposta, kernel) più 2 per stream (azzeramento
e copia dell'accumulatore). Con M = 10⁵ e B = 5000 sono 86 operazioni. Un **CUDA Graph** le descrive una volta sola e poi le lancia con una chiamata
(*define once, run repeatedly*): riduce il lavoro dell'host, non quello della GPU.

- **Nodi** = operazioni (kernel, copie, memset); **archi** = dipendenze.
- **Tre fasi**: definizione, istanza (`cudaGraphInstantiate`), lancio (`cudaGraphLaunch`, ripetibile).
- **Definizione**: esplicita, nodo per nodo, oppure per **cattura** del codice a stream. B7 usa la cattura, perché il codice a stream c'è già in B6.

### 15.2 Come funziona

Le operazioni di una ripetizione stanno nella funzione `iterazioni()`. Con `-DGRAFO=0` si chiama a ogni ripetizione (come B6); con `-DGRAFO=1`:

```
per ogni n:
    BeginCapture(stream[0])                       // da qui le chiamate si registrano, la GPU non esegue
        fork:  stream[0] registra ev_inizio, gli altri stream lo aspettano
        iterazioni(...)
        join:  ogni altro stream registra ev_fine[s], stream[0] li aspetta
    EndCapture → grafo;  GraphInstantiate → grafo_exec
    per ogni ripetizione:
        GraphLaunch(grafo_exec, stream[0]);  attesa;  somma degli accumulatori sull'host
```

- **Fork e join**: la cattura comincia su `stream[0]`; gli altri stream ne fanno parte solo se dipendono da un suo evento, e vanno ricollegati prima
  di chiuderla.
- **Durante la cattura** sono vietate le operazioni bloccanti: sincronizzazioni, allocazioni, copie sincrone.
- **Puntatori e dimensioni sono fissati** nel grafo, il contenuto dei buffer può cambiare: serve un grafo per ogni n.
- **Validazione**: la passata finale usa gli stream, perché copia anche `out` e `d_hat`. Gli accumulatori dell'ultima ripetizione del grafo si
  confrontano comunque con `registra` sull'host.

### 15.3 Risultati (un lancio del 10/12; dettagli in `prestazioni-modulo-B.Rmd`, sezione 10)

- Correttezza: come B6 in tutte le configurazioni (M = 10⁴ e 10⁵, B = 5000 e 625, double e float).
- **B = 5000: stesso totale** (entro l'1% in double, il 3% in float). La sottomissione dell'host si riduce circa della metà o più (a M = 10⁵ da 0.6-1.2 a
  0.25-0.45 ms), ma avviene mentre la GPU sta già calcolando.
- **B = 625** (kernel brevi): il graph guadagna il 16% in float e il 4-8% in double a n = 128; da n = 2048 la differenza è entro il 2%. Resta però molto più lento di
  B = 5000 (a M = 10⁵, n = 128, float: 15.2 contro 7.4 ms).
- Cattura + istanza: 0.15-0.35 ms con B = 5000, 1-2 ms con B = 625 a M = 10⁵; il primo n costa di più (1.2-3.6 ms).
- Scelta per la versione finale: stream senza graph.
