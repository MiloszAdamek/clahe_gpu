# clahe_gpu

Implementacja algorytmu **CLAHE** (*Contrast Limited Adaptive Histogram Equalization*) w **OpenCL** (`PyOpenCL`) dla obrazów wysokiej rozdzielczości.

## Struktura projektu

```text
clahe_gpu/
├── kernels/
│   ├── hist_baseline.cl      # Jądro 1 (Baseline): 1 work-group = 1 kafelek
│   ├── hist_r_per_block.cl   # Jądro 1 (Gómez-Luna 2013): R pod-histogramów + padding +1
│   └── interp.cl             # Jądro 2: interpolacja biliniowa
├── src/
│   ├── opencl_backend.py     # Host OpenCL, wybór urządzeń (GPU/CPU), profilowanie zdarzeń
│   ├── run_opencl.py         # CLI do uruchamiania i porównywania z referencją CPU
│   ├── benchmark.py          # Benchmark wydajności (CPU vs OpenCV vs OpenCL)
│   ├── clahe.py              # Referencja CPU (NumPy)
│   ├── clahe_sliding.py      # Referencja CPU z oknem przesuwnym
│   ├── main.py               # Porównanie parametrów CLAHE (OpenCV)
│   └── main2.py              # Porównanie kafelki vs okno przesuwne
├── data/
│   └── BG_0005.tif           # Obraz testowy 4576x3827 px
├── docs/research/            # Literatura i prezentacja zespołu
├── scripts/
│   └── colab_setup.sh        # Konfiguracja OpenCL na Google Colab
└── requirements.txt
```

## Konfiguracja środowiska

### 1. Sterownik OpenCL (ICD)

#### Ubuntu / Debian

Zainstaluj narzędzia diagnostyczne i loader OpenCL:

```bash
sudo apt update
sudo apt install -y clinfo ocl-icd-opencl-dev opencl-headers
```

Następnie wybierz pakiet odpowiedni dla swojego sprzętu:

* **AMD GPU (w tym iGPU Ryzen/Vega/Renoir — Mesa Rusticl):**
  ```bash
  sudo apt install -y mesa-opencl-icd
  echo 'export RUSTICL_ENABLE=radeonsi' >> ~/.bashrc
  source ~/.bashrc
  ```
* **NVIDIA GPU:**
  Zainstaluj własnościowy sterownik NVIDIA (OpenCL ICD jest w nim zawarty).
* **Intel iGPU / Arc:**
  ```bash
  sudo apt install -y intel-opencl-icd
  ```
* **CPU (awaryjnie do testów/debugowania bez GPU):**
  ```bash
  sudo apt install -y pocl-opencl-icd
  ```

Sprawdź wykryte urządzenia i ich limity (`Local memory size`, `Max work group size`):

```bash
clinfo -l
clinfo | grep -E "Platform Name|Device Name|Device Type|Max compute units|Max work group size|Local memory size"
```

#### Windows

Sterownik OpenCL jest instalowany razem ze standardowymi sterownikami GPU (NVIDIA / AMD / Intel). Wystarczy skonfigurować środowisko Python poniżej.

### 2. Środowisko Python (`venv`)

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

Szybki test z Pythona:

```bash
python3 src/run_opencl.py --list-devices
```

### Google Colab (bez lokalnego GPU)

Runtime z GPU (T4), token GitHub (classic, scope `repo`) w Colab Secrets jako `GITHUB_TOKEN`, potem w komórce notebooka:

```python
from google.colab import userdata
token = userdata.get('GITHUB_TOKEN')
!git clone https://{token}@github.com/MiloszAdamek/clahe_gpu.git
%cd clahe_gpu
!bash scripts/colab_setup.sh
```

## Uruchamianie

### Lista urządzeń OpenCL

```bash
python3 src/run_opencl.py --list-devices
```

### Uruchomienie CLAHE (OpenCL)

```bash
# Automatyczny wybór urządzenia (preferuje GPU, fallback CPU)
python3 src/run_opencl.py --image data/BG_0005.tif --compare-cpu

# Wybór konkretnego typu lub nazwy urządzenia
python3 src/run_opencl.py --device gpu --variant baseline --compare-cpu
python3 src/run_opencl.py --device gpu --variant r_per_block --r 8 --compare-cpu
python3 src/run_opencl.py --device cpu --device-name pocl
python3 src/run_opencl.py --platform 0 --device-idx 0

# Zapis obrazu wynikowego i własne parametry CLAHE
python3 src/run_opencl.py --image data/BG_0005.tif --clip-limit 2.0 --tile-grid 8 8 --output out.png
```

### Benchmark

```bash
python3 src/benchmark.py --device gpu
```

### Skrypty referencyjne (CPU / OpenCV)

```bash
python3 src/main.py
python3 src/main2.py
```
