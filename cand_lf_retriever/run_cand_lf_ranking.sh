#!/bin/bash

DATASET=${1:-none}
ACTION=${2:-none}

if [ "$DATASET" != "grailqa" ] && [ "$DATASET" != "webqsp" ]; then
    echo "Error: Invalid dataset. Please provide one of the following datasets: grailqa, webqsp, cwq"
    exit 1
fi

if [ "$ACTION" = "train" ]; then

    if [ "$DATASET" = "webqsp" ]; then

        python -u cand_lf_retriever/cand_lf_ranker.py \
            --dataset ${DATASET} \
            --model_type bert \
            --model_name_or_path bert-base-uncased \
            --do_lower_case \
            --do_train \
            --do_eval \
            --disable_tqdm \
            --train_file cand_lf_retriever/outputs/${DATASET}_ptrain_candidates-ranking.json \
            --predict_file cand_lf_retriever/outputs/${DATASET}_pdev_candidates-ranking.json \
            --learning_rate 3e-5 \
            --evaluate_during_training \
            --num_train_epochs 10 \
            --gradient_accumulation_steps 2 \
            --overwrite_output_dir \
            --max_seq_length 96 \
            --logging_steps 348 \
            --eval_steps 0 \
            --save_steps 0 \
            --warmup_ratio 0.1 \
            --training_curriculum mixbootstrap \
            --bootstrapping_start 3 \
            --bootstrapping_ticks 5,7,9 \
            --output_dir models/${DATASET}/cand_lf_ranker \
            --num_contrast_sample 96 \
            --per_gpu_train_batch_size 1 \
            --per_gpu_eval_batch_size 128 

    else

        python -u cand_lf_retriever/cand_lf_ranker.py \
            --dataset ${DATASET} \
            --model_type bert \
            --model_name_or_path bert-base-uncased \
            --do_lower_case \
            --do_train \
            --do_eval \
            --disable_tqdm \
            --train_file cand_lf_retriever/outputs/${DATASET}_train_candidates-ranking.jsonline \
            --predict_file cand_lf_retriever/outputs/${DATASET}_dev_candidates-ranking.jsonline \
            --learning_rate 3e-5 \
            --evaluate_during_training \
            --num_train_epochs 3 \
            --overwrite_output_dir \
            --max_seq_length 96 \
            --logging_steps 1000 \
            --eval_steps 5000 \
            --save_steps 5000 \
            --warmup_ratio 0.1 \
            --output_dir models/${DATASET}/cand_lf_ranker \
            --training_curriculum mixbootstrap \
            --bootstrapping_start 2 \
            --bootstrapping_ticks 3 \
            --num_contrast_sample 96 \
            --per_gpu_train_batch_size 1 \
            --gradient_accumulation_steps 2 \
            --per_gpu_eval_batch_size 128
    fi 

elif [ "$ACTION" = "eval" -o "$ACTION" = "predict" ]; then
    model=$3
    split=${4:-dev}
    if [ "$DATASET" = "grailqa" ]; then
        python -u cand_lf_retriever/cand_lf_ranker.py \
            --dataset ${DATASET} \
            --model_type bert \
            --model_name_or_path ${model} \
            --do_lower_case \
            --do_eval \
            --do_predict \
            --predict_file cand_lf_retriever/outputs/grailqa_${split}_candidates-ranking.jsonline \
            --overwrite_output_dir \
            --max_seq_length 96 \
            --output_dir  cand_lf_retriever/outputs \
            --per_gpu_eval_batch_size 64
    else
        python -u cand_lf_retriever/run_ranker.py \
            --dataset ${DATASET} \
            --model_type bert \
            --model_name_or_path ${model} \
            --do_lower_case \
            --do_eval \
            --predict_file cand_lf_retriever/outputs/${DATASET}_${split}_candidates-ranking.json \
            --overwrite_output_dir \
            --max_seq_length 96 \
            --output_dir  cand_lf_retriever/outputs \
            --per_gpu_eval_batch_size 64
    fi
else
    echo "train or eval"
fi
