#!/bin/bash

RUN_NAME="onepoint5k_pair15k_0921_1b_sim_onepoint1"
QWEN_PATH="deepseek-ai/Janus-Pro-1B"
pair_data_path="data/trainset.jsonl"
OUTPUT_DIR="checkpoints/$RUN_NAME"

torchrun --nproc_per_node=$NPROC_PER_NODE \
--nnodes=$NNODES \
--node_rank=$NODE_RANK \
--master_addr=$MASTER_ADDR \
--master_port=$MASTER_PORT \
open_r1/grpo.py --use_vllm False \
--deepspeed "configs/zero3.json" \
--output_dir $OUTPUT_DIR \
--model_name_or_path $QWEN_PATH \
--dataset_name "" \
--pair_data_path $pair_data_path \
--max_prompt_length 512 \
--num_generations_text 8 \
--num_generations_image 8 \
--per_device_train_batch_size 1 \
--gradient_accumulation_steps 2 \
--logging_steps 5 \
--bf16 true \
--torch_dtype bfloat16 \
--report_to wandb \
--gradient_checkpointing false \
--attn_implementation flash_attention_2 \
--use_peft false \
--max_steps 8000 \
--run_name $RUN_NAME \
--save_steps 200 \
--image_token_num_per_image 576 \
--cfg_weight 5 \
--beta 0.0 \
--tf32 true \
--learning_rate 1e-6
