#!/bin/bash
# Train ALIGNN-Inverse (alignn.inverse.train_csp) on the AmorphMat glasses.
# Inputs: data/aff80/{train,val,test}.json from build_split.py +
# build_csp_data.py. Settings of the paper model (config.json on Figshare).
#   bash train.sh                    # 200 epochs, batch 32, one GPU
#   EP=50 NAME=test bash train.sh
set -e
python -m alignn.inverse.train_csp --data-dir ${DATA:-data/aff80} \
  --output runs/${NAME:-aff80_e200} --epochs ${EP:-200} \
  --batch-size ${BS:-32} --alignn-layers 3 --gcn-layers 3 \
  --hidden-features 256 --augment 1 --device ${DEVICE:-cuda} --log-every 25
