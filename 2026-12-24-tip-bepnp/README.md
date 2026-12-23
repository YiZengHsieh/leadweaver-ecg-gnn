# BE-PnP: Boundary-Exact Plug-and-Play Deconvolution

Code for the TIP-style draft *"Boundary-Exact Plug-and-Play Deconvolution: Masked
Proximal Operators with Circulant Preconditioning and Harmonic Initialization"* (2026-12-24).
Every number in the paper was produced by this code.

## What it does
Non-blind deblurring of images observed through a **valid** (non-circular) convolution.
BE-PnP runs PnP-HQS on the extended domain; the data step solves the masked normal
equations `(K^T M K + g I) x = K^T M y + g z` with conjugate gradients preconditioned by
the circulant `K^T K + g I`; the band outside the field of view is initialised by a
harmonic (Laplace) extension; the prior step is BM3D (hard-thresholding stage).

| file | content |
|---|---|
| `bepnp/ops.py` | psf2otf, circular conv/corr, crop/embed, harmonic extension, edgetaper |
| `bepnp/proposed.py` | `masked_prox` (PCG) and `bepnp` (Algorithm 1) |
| `bepnp/baselines.py` | the 20 re-implemented comparison methods |
| `bepnp/denoisers.py` | BM3D-HT, BM3D, NLM, TV denoisers |
| `scripts/tune_baselines.py` | validation tuning of baseline weights |
| `scripts/run_benchmark.py` | main benchmark (`main`) and noise study (`noise`) |
| `scripts/run_ablation.py` | ablation, kernel sweep, PCG traces, spectrum, mismatch stats |
| `scripts/make_figures.py` | all figures and LaTeX tables |

## Run
```bash
pip install -r requirements.txt
bash scripts/download_data.sh data        # Set12, BSD68, Kodak24, Levin kernels
python -m pytest -q tests
python scripts/tune_baselines.py
NPROC=4 python scripts/run_benchmark.py main
NPROC=4 python scripts/run_benchmark.py noise
NPROC=1 python scripts/run_ablation.py
python scripts/make_figures.py paper/figures paper/tables
```
Set `OMP_NUM_THREADS=1` when running several processes. On a 4-core CPU the main
benchmark takes a few hours (BM3D dominates).

## Data
Images come from the DnCNN and FFDNet GitHub repositories (Set12, BSD68, Kodak24 in gray)
and the Levin et al. (2009) kernels from the DPIR repository. They are not redistributed here.

## License
Research code, provided as is.
