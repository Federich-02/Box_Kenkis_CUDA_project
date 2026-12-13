CXX    = g++
COMMON = -std=c++17 -Wall -Wextra -fopenmp
BINS   = gen_seriale gen_omp test_generazione test_adf analisi_adf_seriale gen_rw monte_carlo_rw analisi_adf_openmp identificazione_seriale identificazione_openmp identificazione_openmp_ram

# make            -> versione release (veloce, per misurare i tempi)
# make debug      -> versione debug (lenta, per gdb: mai per misurare i tempi)
# make <nome>     -> un solo programma in release (es. make gen_omp)
# make test       -> compila ed esegue i test rapidi
# make test-lenti -> anche i test del generatore casuale (circa 800 MB di RAM)
# make clean      -> cancella gli eseguibili (da fare prima di passare da debug a release e viceversa)

# valore usato se non si chiede debug
CXXFLAGS = -O2 $(COMMON)

# CUDA: release -O3 -lineinfo, debug -g -G (-G disattiva le ottimizzazioni dei kernel: mai per i tempi)
NVCC      = nvcc
NVCC_BASE = -std=c++17 -arch=sm_75 -Xcompiler -Wall,-Wextra
NVCCFLAGS = -O3 -lineinfo $(NVCC_BASE)
CUDA_BINS = analisi_adf_A1 analisi_adf_A2 analisi_adf_A3 analisi_adf_A1_float analisi_adf_A2_float analisi_adf_A3_float analisi_adf_A4 analisi_adf_A4_float identificazione_B1 identificazione_B1_float identificazione_B2 identificazione_B2_float identificazione_B3 identificazione_B3_float identificazione_B4 identificazione_B4_float identificazione_B4b identificazione_B4b_float identificazione_B5_host identificazione_B5_host_float identificazione_B5_atomic identificazione_B5_atomic_float identificazione_B5_warp identificazione_B5_warp_float identificazione_B5_blocco identificazione_B5_blocco_float identificazione_B6 identificazione_B6_float identificazione_B6_S1 identificazione_B6_S1_float identificazione_B7 identificazione_B7_float identificazione_B7_stream identificazione_B7_stream_float

release: $(BINS) $(CUDA_BINS)

debug: CXXFLAGS = -g -O0 $(COMMON)
debug: NVCCFLAGS = -g -G $(NVCC_BASE)
debug: $(BINS) $(CUDA_BINS)

gen_seriale: generazione/generazione_serie_temporali_seriale.cpp comuni/generazione_serie.h comuni/salvataggio_tempi.h
	$(CXX) $(CXXFLAGS) $< -o $@

gen_omp: generazione/generazione_serie_temporali_openmp.cpp comuni/generazione_serie.h comuni/salvataggio_tempi.h
	$(CXX) $(CXXFLAGS) $< -o $@

gen_rw: generazione/generazione_rw.cpp comuni/generazione_serie.h
	$(CXX) $(CXXFLAGS) $< -o $@

analisi_adf_seriale: modulo_A/A0_stazionario_seriale.cpp comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h
	$(CXX) $(CXXFLAGS) $< -o $@

monte_carlo_rw: modulo_A/monte_carlo_rw.cpp comuni/generazione_serie.h comuni/adf.h
	$(CXX) $(CXXFLAGS) $< -o $@

analisi_adf_openmp: modulo_A/A0_stazionario_openmp.cpp comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h
	$(CXX) $(CXXFLAGS) $< -o $@

identificazione_seriale: modulo_B/B0_identificazione_seriale.cpp comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h
	$(CXX) $(CXXFLAGS) $< -o $@

analisi_adf_A1: modulo_A/A1_stazionario.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/identificazione.h
	$(NVCC) $(NVCCFLAGS) $< -o $@

# stessa sorgente, GPU in float (-DUSE_FLOAT): dati, somme e regressione in float
analisi_adf_A1_float: modulo_A/A1_stazionario.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/identificazione.h
	$(NVCC) $(NVCCFLAGS) -DUSE_FLOAT $< -o $@

analisi_adf_A2: modulo_A/A2_stazionario.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/identificazione.h
	$(NVCC) $(NVCCFLAGS) $< -o $@

# stessa sorgente, GPU in float (-DUSE_FLOAT): dati, somme e regressione in float
analisi_adf_A2_float: modulo_A/A2_stazionario.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/identificazione.h
	$(NVCC) $(NVCCFLAGS) -DUSE_FLOAT $< -o $@

analisi_adf_A3: modulo_A/A3_stazionario.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/identificazione.h
	$(NVCC) $(NVCCFLAGS) $< -o $@

# stessa sorgente, GPU in float (-DUSE_FLOAT): dati, somme e regressione in float
analisi_adf_A3_float: modulo_A/A3_stazionario.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/identificazione.h
	$(NVCC) $(NVCCFLAGS) -DUSE_FLOAT $< -o $@

analisi_adf_A4: modulo_A/A4_stazionario.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/identificazione.h comuni/trasposta_gpu.h
	$(NVCC) $(NVCCFLAGS) $< -o $@

analisi_adf_A4_float: modulo_A/A4_stazionario.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/identificazione.h comuni/trasposta_gpu.h
	$(NVCC) $(NVCCFLAGS) -DUSE_FLOAT $< -o $@

identificazione_openmp: modulo_B/B0_identificazione_openmp.cpp comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h
	$(CXX) $(CXXFLAGS) $< -o $@

identificazione_openmp_ram: modulo_B/B6_identificazione_openmp.cpp comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h
	$(CXX) $(CXXFLAGS) $< -o $@

identificazione_B1: modulo_B/B1_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h
	$(NVCC) $(NVCCFLAGS) $< -o $@

identificazione_B1_float: modulo_B/B1_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h
	$(NVCC) $(NVCCFLAGS) -DUSE_FLOAT $< -o $@

identificazione_B2: modulo_B/B2_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h
	$(NVCC) $(NVCCFLAGS) $< -o $@

identificazione_B2_float: modulo_B/B2_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h
	$(NVCC) $(NVCCFLAGS) -DUSE_FLOAT $< -o $@

identificazione_B3: modulo_B/B3_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/trasposta_gpu.h
	$(NVCC) $(NVCCFLAGS) $< -o $@

identificazione_B3_float: modulo_B/B3_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/trasposta_gpu.h
	$(NVCC) $(NVCCFLAGS) -DUSE_FLOAT $< -o $@

identificazione_B4: modulo_B/B4_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/trasposta_gpu.h
	$(NVCC) $(NVCCFLAGS) $< -o $@

identificazione_B4_float: modulo_B/B4_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/trasposta_gpu.h
	$(NVCC) $(NVCCFLAGS) -DUSE_FLOAT $< -o $@

identificazione_B4b: modulo_B/B4b_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h
	$(NVCC) $(NVCCFLAGS) $< -o $@

identificazione_B4b_float: modulo_B/B4b_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h
	$(NVCC) $(NVCCFLAGS) -DUSE_FLOAT $< -o $@

# B5: conteggi di p_hat sull'host (0) o sulla GPU con atomics (1), warp aggregation (2), block aggregation (3)
identificazione_B5_host: modulo_B/B5_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/trasposta_gpu.h
	$(NVCC) $(NVCCFLAGS) -DCONTEGGI=0 $< -o $@

identificazione_B5_host_float: modulo_B/B5_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/trasposta_gpu.h
	$(NVCC) $(NVCCFLAGS) -DCONTEGGI=0 -DUSE_FLOAT $< -o $@

identificazione_B5_atomic: modulo_B/B5_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/trasposta_gpu.h
	$(NVCC) $(NVCCFLAGS) -DCONTEGGI=1 $< -o $@

identificazione_B5_atomic_float: modulo_B/B5_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/trasposta_gpu.h
	$(NVCC) $(NVCCFLAGS) -DCONTEGGI=1 -DUSE_FLOAT $< -o $@

identificazione_B5_warp: modulo_B/B5_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/trasposta_gpu.h
	$(NVCC) $(NVCCFLAGS) -DCONTEGGI=2 $< -o $@

identificazione_B5_warp_float: modulo_B/B5_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/trasposta_gpu.h
	$(NVCC) $(NVCCFLAGS) -DCONTEGGI=2 -DUSE_FLOAT $< -o $@

identificazione_B5_blocco: modulo_B/B5_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/trasposta_gpu.h
	$(NVCC) $(NVCCFLAGS) -DCONTEGGI=3 $< -o $@

identificazione_B5_blocco_float: modulo_B/B5_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/trasposta_gpu.h
	$(NVCC) $(NVCCFLAGS) -DCONTEGGI=3 -DUSE_FLOAT $< -o $@

# B6: 3 stream; le versioni _S1 (un solo stream) sono il riferimento senza sovrapposizione
identificazione_B6: modulo_B/B6_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/trasposta_gpu.h
	$(NVCC) $(NVCCFLAGS) -DNSTREAM=3 $< -o $@

identificazione_B6_float: modulo_B/B6_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/trasposta_gpu.h
	$(NVCC) $(NVCCFLAGS) -DUSE_FLOAT -DNSTREAM=3 $< -o $@

identificazione_B6_S1: modulo_B/B6_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/trasposta_gpu.h
	$(NVCC) $(NVCCFLAGS) -DNSTREAM=1 $< -o $@

identificazione_B6_S1_float: modulo_B/B6_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/trasposta_gpu.h
	$(NVCC) $(NVCCFLAGS) -DUSE_FLOAT -DNSTREAM=1 $< -o $@

# B7: CUDA Graph; le versioni _stream (GRAFO=0) sono B6 con gli stessi tempi, per il confronto
identificazione_B7: modulo_B/B7_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/trasposta_gpu.h
	$(NVCC) $(NVCCFLAGS) -DGRAFO=1 $< -o $@

identificazione_B7_float: modulo_B/B7_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/trasposta_gpu.h
	$(NVCC) $(NVCCFLAGS) -DUSE_FLOAT -DGRAFO=1 $< -o $@

identificazione_B7_stream: modulo_B/B7_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/trasposta_gpu.h
	$(NVCC) $(NVCCFLAGS) -DGRAFO=0 $< -o $@

identificazione_B7_stream_float: modulo_B/B7_identificazione.cu comuni/generazione_serie.h comuni/adf.h comuni/salvataggio_tempi.h comuni/identificazione.h comuni/cuda_check.h comuni/validazione_gpu.h comuni/trasposta_gpu.h
	$(NVCC) $(NVCCFLAGS) -DUSE_FLOAT -DGRAFO=0 $< -o $@

test_generazione: test/test_generazione.cpp comuni/generazione_serie.h
	$(CXX) $(CXXFLAGS) $< -o $@

test_adf: test/test_adf.cpp comuni/adf.h comuni/generazione_serie.h
	$(CXX) $(CXXFLAGS) $< -o $@

test_identificazione: test/test_identificazione.cpp comuni/identificazione.h comuni/generazione_serie.h
	$(CXX) $(CXXFLAGS) $< -o $@

test: test_generazione test_adf test_identificazione
	./test_generazione
	./test_adf
	./test_identificazione

test-lenti: test_generazione test_adf test_identificazione
	./test_generazione --lenti
	./test_adf
	./test_identificazione

clean:
	rm -f $(BINS) $(CUDA_BINS)

.PHONY: release debug test test-lenti clean
