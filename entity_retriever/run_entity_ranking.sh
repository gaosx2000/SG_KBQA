#!/bin/bash

DATASET=${1:-none}
ACTION=${2:-none}

if [ "$DATASET" != "grailqa" ] && [ "$DATASET" != "webqsp" ]; then
    echo "Error: Invalid dataset. Please provide one of the following datasets: grailqa, webqsp"
    exit 1
fi

if [ "$ACTION" = "train" ]; then

    python -u entity_retriever/entity_ranker.py \
        --dataset ${DATASET} \
        --model_type bert \
        --model_name_or_path bert-base-uncased \
        --do_lower_case \
        --do_train \
        --do_eval \
        --train_file entity_retriever/outputs/${DATASET}/pruned_facc1_train_entities.json \
        --predict_file entity_retriever/outputs/${DATASET}/pruned_facc1_dev_entities.json \
        --learning_rate 1e-5 \
        --evaluate_during_training \
        --num_train_epochs 10 \
        --overwrite_output_dir \
        --max_seq_length 96 \
        --logging_steps 100 \
        --eval_steps 0 \
        --save_steps 0 \
        --warmup_ratio 0.1 \
        --output_dir models/${DATASET}/entity_ranker \
        --per_gpu_train_batch_size 16 \
        --per_gpu_eval_batch_size 32

elif [ "$ACTION" = "eval" ]; then
    model=$3
    split=${4:-dev}
    python -u entity_retriever/entity_ranker.py \
        --dataset ${DATASET} \
        --model_type bert \
        --model_name_or_path ${model} \
        --do_lower_case \
        --do_eval \
        --predict_file entity_retriever/outputs/${DATASET}/pruned_facc1_${split}_entities.json \
        --overwrite_output_dir \
        --max_seq_length 96 \
        --output_dir  entity_retriever/outputs/${DATASET} \
        --per_gpu_eval_batch_size 128 

elif [ "$ACTION" = "predict" ]; then
    model=$3
    split=${4:-dev}
    python -u entity_retriever/entity_ranker.py \
        --dataset ${DATASET} \
        --model_type bert \
        --model_name_or_path ${model} \
        --do_lower_case \
        --do_eval \
        --do_predict \
        --predict_file entity_retriever/outputs/${DATASET}/pruned_facc1_${split}_entities.json \
        --max_seq_length 96 \
        --output_dir  entity_retriever/outputs/${DATASET} \
        --per_gpu_eval_batch_size 64 \

else
    echo "Error: Please specify 'train', 'eval', or 'predict' as the action."
fi

       