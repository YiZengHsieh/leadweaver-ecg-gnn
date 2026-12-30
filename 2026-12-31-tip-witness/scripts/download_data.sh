#!/bin/sh
# Test images, kernels and released network weights (about 350 MB). Run from the folder that will hold data/.
set -e
mkdir -p data/Set12 data/BSD68 data/Kodak24 data/brain data/weights
R=https://raw.githubusercontent.com/cszn; G=https://github.com
for i in $(seq -w 1 12); do curl -sfo data/Set12/$i.png $R/DnCNN/master/testsets/Set12/$i.png; done
for i in $(seq -w 1 68); do curl -sfo data/BSD68/test0$i.png $R/DnCNN/master/testsets/BSD68/test0$i.png; done
for i in $(seq -w 1 24); do curl -sfo data/Kodak24/kodim$i.png $R/FFDNet/master/testsets/Kodak24/kodim$i.png; done
curl -sfLo data/brain/brain.tiff https://gitlab.com/scikit-image/data/-/raw/2cdc5ce89b334d28f06a58c9f0ca21aa6992a5ba/brain.tiff
curl -sfo data/weights/Levin09.mat $R/DPIR/master/kernels/Levin09.mat
for f in drunet_gray.pth ircnn_gray.pth BSRGAN.pth ESRGAN.pth; do curl -sfLo data/weights/$f $G/cszn/KAIR/releases/download/v1.0/$f; done
curl -sfLo data/weights/RealESRGAN_x4plus.pth $G/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
curl -sfLo data/weights/SwinIR_x4.pth $G/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth
python3 "$(dirname "$0")/convert_legacy.py" data/weights/*.pth
