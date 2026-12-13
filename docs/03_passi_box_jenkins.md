# Passi della procedura di Box-Jenkins nel progetto

Schema di riferimento da mostrare al professore. Per ogni passo: cosa si calcola, quanto è parallelo, quale modulo del progetto lo realizza e con cosa si confronta.
Perimetro: solo processi **ARIMA(p, d, 0)** (AR differenziati), con p = 1..5 e d ∈ {0, 1} nel dataset.

## 1. I passi

| Passo | Cosa si fa | Nel progetto | Modulo | Confronto con R / statsmodels |
|---|---|---|---|---|
| 1. Stazionarietà | test ADF (k = 0, con costante); se non si rifiuta la radice unitaria si differenzia e si ripete | **parallelo**, un thread per serie, 5 somme nei registri | A | R `urca::ur.df(y, type = "drift", lags = 0)`; statsmodels `adfuller(y, maxlag=0, autolag=None)` |
| 2. Identificazione | ACF fino a p_max = 10, Durbin-Levinson, AIC e BIC per p = 1..p_max, scelta del p che minimizza | **parallelo**: reduction per l'ACF (B), Durbin-Levinson con un thread per serie | B + livello 2 | R `acf`, `pacf`, `ar`; statsmodels `acf`, `pacf` |
| 3. Stima dei parametri | solo AR via **Yule-Walker** (stessa ricorsione di Durbin-Levinson: nessun calcolo in più) | parallelo tra serie | livello 2 | R `ar(method = "yule-walker")`; statsmodels `regression.linear_model.yule_walker` |
| 4. Diagnostica | residui `x_t − Σ φ̂_j x_{t−j}`, poi Ljung-Box con gradi di libertà K − p | parallelo, riusa il kernel dell'ACF | livello 2 (facoltativo) | R `Box.test(..., fitdf = p)`; statsmodels `acorr_ljungbox` |
| 5. Previsione | iterazione dell'equazione AR e integrazione d volte | facoltativa | fuori dal nucleo | R `predict`; statsmodels `forecast` |

**Fuori perimetro:** stima di MA e ARMA con massima verosimiglianza (ottimizzazione non lineare e filtro di Kalman).
Gli argomenti delle funzioni di R e statsmodels vanno controllati nella documentazione prima di scrivere gli script di confronto.

Il passo 2 nello pseudocodice classico è visivo ("osservare i ritardi in cui ACF e PACF si tagliano"): la versione automatica è la selezione con AIC e BIC, ed è l'unica implementata.

Formule: `σ²_0 = γ̂_0`, `σ²_p = σ²_{p−1}·(1 − φ̂_pp²)`, `AIC(p) = n·log σ²_p + 2p`, `BIC(p) = n·log σ²_p + p·log n`. Le autocovarianze hanno divisore n.

## 2. Pipeline batch (livello 2)

Su M serie con ordine vero noto (dataset `ar_M{M}_n{n}.bin` + `.meta`):

1. ADF (k = 0) su ogni serie: τ₀ sulla serie e τ₁ sulla serie differenziata si calcolano nella stessa passata (10 somme); d̂ = 0 se τ₀ < critico, altrimenti 1 se τ₁ < critico, altrimenti ≥ 2 (segnalato). Nel dataset d ∈ {0, 1}: d = 2 è un'estensione.
2. ACF fino al lag 10 sulla serie al livello d scelto.
3. Durbin-Levinson (un thread per serie, p_max fissato a compile time) con AIC e BIC.
4. Scelta di p; facoltativamente Ljung-Box sui residui.
5. Risultato statistico: **frazione di serie per cui si ritrovano d e p veri**, per classe (p, d) e per n, con AIC contro BIC. Attesi (ipotesi da verificare): nessuna sottostima di p, sovrastima più frequente con l'AIC; ADF con k = 0 distorto per tutte le classi d = 1 (ΔX autocorrelato già per p = 1) e mal specificato per d = 0 con p ≥ 2.
   Per la parte su d il risultato del seriale c'è: d = 0 ritrovato nel 100% dei casi, d = 1 nel 66.5-81.0% (dettagli in `04_pseudocodice_adf_seriale.md`, sezione 5). La parte su p resta da fare: riportare la frazione di p ritrovato sia dato il d vero sia dato d̂, per separare l'errore dell'ADF da quello di AIC/BIC.