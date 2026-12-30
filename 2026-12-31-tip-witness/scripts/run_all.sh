#!/bin/sh
set -e
R="python3 scripts/run_main.py"
for t in sr deblur denoise mri; do $R $t BSD-cal --n 8 --boot; done
for t in sr deblur denoise; do $R $t Set12 --boot; done
$R sr Kodak24; $R denoise Kodak24; $R mri Brain; $R deblur BSD24
python3 scripts/fit_kappa.py
for a in 0 0.25 1 2; do $R sr Set12 --alpha $a --only Wiener,SwinIR,BSRGAN --tag _a$a; $R deblur Set12 --alpha $a --only Wiener,TV,PnP-IRCNN --tag _a$a; $R denoise Set12 --alpha $a --only TV,BM3D,IRCNN --tag _a$a; done
for t in denoise deblur sr; do python3 scripts/run_mc.py $t base 50; done
for t in denoise deblur; do python3 scripts/run_mc.py $t sigma 20; python3 scripts/run_mc.py $t poisson 40; done
python3 scripts/run_mc.py deblur kernel 40
for t in sr deblur denoise; do python3 scripts/run_ablation.py $t Set12; done
python3 scripts/run_planted.py sr Set12 Real-ESRGAN; python3 scripts/run_planted.py deblur Set12 PnP-DRUNet; python3 scripts/run_planted.py denoise Set12 DRUNet; python3 scripts/run_planted.py mri Brain PnP-DRUNet
for c in "sr Set12" "sr Kodak24" "deblur Set12" "deblur BSD24" "denoise Set12" "denoise Kodak24" "mri Brain"; do python3 scripts/run_gate.py $c; done
python3 scripts/run_baselines.py; python3 scripts/time_audit.py; python3 scripts/make_tables.py; python3 scripts/make_figures.py
