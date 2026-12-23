#!/usr/bin/env bash
# Downloads Set12, BSD68 (DnCNN repo), Kodak24 (FFDNet repo) and the Levin et al.
# kernels (DPIR repo) into ./data
set -e
D=${1:-data}
mkdir -p $D/Set12 $D/BSD68 $D/Kodak24 $D/kernels
R=https://raw.githubusercontent.com/cszn
for i in $(seq -w 1 12); do curl -sfL -o $D/Set12/$i.png $R/DnCNN/master/testsets/Set12/$i.png; done
for i in $(seq -f "%03g" 1 68); do curl -sfL -o $D/BSD68/test$i.png $R/DnCNN/master/testsets/BSD68/test$i.png; done
for i in $(seq -w 1 24); do curl -sfL -o $D/Kodak24/kodim$i.png $R/FFDNet/master/testsets/Kodak24/kodim$i.png; done
curl -sfL -o $D/kernels/Levin09.mat $R/DPIR/master/kernels/Levin09.mat
echo "done: $(ls $D/*/ | wc -l) files"
