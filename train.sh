#!/usr/bin/env bash
set -e

if [ $# -ne 1 ]; then
    echo "Usage: bash $0 <dataset>"
    echo "Available datasets: CIRR, FashionIQ"
    exit 1
fi

DATASET=$1

case "$DATASET" in
    CIRR)
        AUX2_WEIGHT=0.02
        BCE_WEIGHT=0.01
        ;;
    FashionIQ)
        AUX2_WEIGHT=0.01
        BCE_WEIGHT=0.02
        ;;
    *)
        echo "Error: Unsupported dataset '$DATASET'. Choose 'CIRR' or 'FashionIQ'."
        exit 1
        ;;
esac

export TOKENIZERS_PARALLELISM=false

python src/precompute_train.py \
    --dataset "$DATASET" \
    --backbone pretrain \
    --gpu 0 \
    --seed 42 \
    --shuffle_seed 42 \
    --num_workers 8 \
    --lr 1e-5 \
    --weight_decay 0.05 \
    --batch_size 128 \
    --num_epochs 30 \
    --warmup_epochs 6 \
    --threshold 0.5 \
    --inn_rho 0.8 \
    --inn_sinkhorn_reg 0.05 \
    --inn_sinkhorn_iter 100 \
    --inn_block_dim 192 \
    --swap_warmup_epochs 6 \
    --swap_coef_main 1.0 \
    --swap_coef_aux2 "$AUX2_WEIGHT" \
    --swap_coef_bce "$BCE_WEIGHT" \
    --exp_name "REBIND_${DATASET}" \
    --output_dir "log_REBIND/${DATASET}" \
    --save_training
