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