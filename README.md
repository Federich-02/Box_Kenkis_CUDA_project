# Procedura di Box-Jenkins in parallelo su serie temporali

Progetto del corso di *Programmazione su architetture parallele* (Università di Udine): test ADF, identificazione dell'ordine $p$ e
stima AR (Yule-Walker) su molte serie temporali corte, in seriale, OpenMP e CUDA.

- **Relazione**: [`relazione.pdf`](relazione.pdf); sorgente R Markdown e versione HTML in `prove_progetto/report_statistici/relazione.Rmd` / `.html`.
- **Comandi** per compilare, generare il dataset, eseguire ogni versione e rigenerare i report: [`docs/COMANDI.md`](docs/COMANDI.md).
- **Codice**: `prove_progetto/` (header comuni in `comuni/`, generazione del dataset in `generazione/`, versioni A0-A4 in `modulo_A/`,
  B0-B7 in `modulo_B/`, test in `test/`). La versione finale è `modulo_B/B6_identificazione.cu`.
- **Risultati già calcolati**: i CSV dei tempi e dei conteggi sono in `prove_progetto/risultati_tempi/`, `conteggi_adf/` e `conteggi_p/`;
  i report con tabelle e grafici completi sono in `prove_progetto/report_statistici/` (`.Rmd` e `.html`).
- **Approfondimenti** in `docs/`: generazione delle serie (`01`), struttura del progetto e versioni (`02`), passi di Box-Jenkins (`03`),
  prestazioni del modulo A (`05`), identificazione e versioni del modulo B (`06`).

Il dataset completo (circa 1.3 GB) non è incluso: si rigenera con `gen_seriale`, come spiegato in `docs/COMANDI.md`. È incluso
`prove_progetto/dataset_adf20/` (prime 20 serie per ogni n, 2.6 MB), sufficiente per i report di confronto con R.
