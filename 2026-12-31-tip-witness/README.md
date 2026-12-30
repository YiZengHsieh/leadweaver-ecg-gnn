# WITNESS: withheld-evidence testing of details in restored images

Given one measurement `y = Kx + n` and any black-box restorer, WITNESS labels every local detail of the
restoration as certified, refuted or undecided, with false discovery rate control and no reference image.

    pip install -r requirements.txt
    sh scripts/download_data.sh              # test images, kernels, released network weights into ./data (about 350 MB)
    python -m pytest tests                   # 12 tests: adjoints, inverses, window variances, exact null, half rule
    python scripts/run_main.py sr Set12 --boot          # tasks: sr deblur denoise mri; sets: Set12 Kodak24 BSD24 Brain BSD-cal
    sh scripts/run_all.sh                    # every experiment of the paper (about 2 h on 4 CPU cores)

Minimal use:

```python
import numpy as np
from witness import data, audit
x = data.load('Set12')[0][1]; op, sigma = data.task('sr', x.shape); rng = np.random.default_rng(0)
S = data.prior_spectrum(x.shape, *data.fit_prior())
y = op.K(x) + op.noise(rng, sigma)
y1, y2, s1, s2 = audit.thin(y, op, sigma, 0.5, rng)     # the restorer may only see y1
xhat = my_restorer(y1)
A = audit.Auditor(op, S, s2); C = A.claims(xhat); T = np.concatenate(A.stat(C, y2))
cat = lambda k: np.concatenate([c[k] for c in C])
label, _, _ = audit.decide(T, *[cat(k) for k in ('n2', 'sd', 'g', 'rms', 'vis')], s2, kappa=0.0)
```

| file | content |
|---|---|
| `witness/ops.py` | blur, antialiased decimation and Fourier-sampling operators with exact FFT inverses |
| `witness/audit.py` | thinning, claims, statistics, leakage scale, BH / BY / e-BH, gating |
| `witness/restorers.py` | the audited restorers (own code for classical methods, released weights for networks) |
| `witness/evaluate.py` | error rates against the ground truth |
| `scripts/` | experiments, tables and figures |

Network weights and images belong to their authors and are downloaded from the original releases, not redistributed here.
`scripts/convert_legacy.py` re-saves old PyTorch checkpoints with an allow-list unpickler, so no code in them is executed.
