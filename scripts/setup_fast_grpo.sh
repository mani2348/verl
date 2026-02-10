#!/bin/bash
#
# Fast GRPO Setup Script
# Automates artifact preloading and config generation for minimal startup time
#

set -e  # Exit on error

# Color codes
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default values
MODEL_PATH=""
DATA_PATH=""
TOKENIZER_PATH=""
LORA_ADAPTER_PATH=""
MAX_PROMPT_LENGTH=1024
CACHE_DIR="$HOME/.cache/verl"
DTYPE="bfloat16"
LORA_RANK=64
LORA_ALPHA=128
NUM_SAMPLES=5
SKIP_PRELOAD=false

# Help function
show_help() {
    cat << EOF
Fast GRPO Setup Script for VERL

Usage: $0 [OPTIONS]

Required Options:
  --model-path PATH          HuggingFace model name or path (e.g., Qwen/Qwen2.5-20B)
  --data-path PATH           Training dataset path (parquet/json/jsonl)

Optional Options:
  --tokenizer-path PATH      Tokenizer path (defaults to model-path)
  --lora-adapter-path PATH   Path to pretrained LoRA adapter
  --max-prompt-length N      Maximum prompt length (default: 1024)
  --cache-dir PATH           Cache directory (default: ~/.cache/verl)
  --dtype TYPE               Model dtype: bfloat16|float16|float32 (default: bfloat16)
  --lora-rank N              LoRA rank (default: 64)
  --lora-alpha N             LoRA alpha (default: 128)
  --num-samples N            GRPO samples per prompt (default: 5)
  --skip-preload             Skip artifact preloading (use if already done)
  -h, --help                 Show this help message

Example:
  $0 \\
    --model-path Qwen/Qwen2.5-20B-Instruct \\
    --data-path data/gsm8k_train.parquet \\
    --lora-rank 64 \\
    --num-samples 5

EOF
}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --model-path)
            MODEL_PATH="$2"
            shift 2
            ;;
        --data-path)
            DATA_PATH="$2"
            shift 2
            ;;
        --tokenizer-path)
            TOKENIZER_PATH="$2"
            shift 2
            ;;
        --lora-adapter-path)
            LORA_ADAPTER_PATH="$2"
            shift 2
            ;;
        --max-prompt-length)
            MAX_PROMPT_LENGTH="$2"
            shift 2
            ;;
        --cache-dir)
            CACHE_DIR="$2"
            shift 2
            ;;
        --dtype)
            DTYPE="$2"
            shift 2
            ;;
        --lora-rank)
            LORA_RANK="$2"
            shift 2
            ;;
        --lora-alpha)
            LORA_ALPHA="$2"
            shift 2
            ;;
        --num-samples)
            NUM_SAMPLES="$2"
            shift 2
            ;;
        --skip-preload)
            SKIP_PRELOAD=true
            shift
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        *)
            echo -e "${RED}Error: Unknown option $1${NC}"
            show_help
            exit 1
            ;;
    esac
done

# Validate required arguments
if [[ -z "$MODEL_PATH" ]]; then
    echo -e "${RED}Error: --model-path is required${NC}"
    show_help
    exit 1
fi

if [[ -z "$DATA_PATH" ]]; then
    echo -e "${RED}Error: --data-path is required${NC}"
    show_help
    exit 1
fi

# Set tokenizer path if not specified
if [[ -z "$TOKENIZER_PATH" ]]; then
    TOKENIZER_PATH="$MODEL_PATH"
fi

# Print configuration
echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}Fast GRPO Setup for VERL${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""
echo -e "${YELLOW}Configuration:${NC}"
echo "  Model:         $MODEL_PATH"
echo "  Data:          $DATA_PATH"
echo "  Tokenizer:     $TOKENIZER_PATH"
echo "  Cache Dir:     $CACHE_DIR"
echo "  LoRA Rank:     $LORA_RANK"
echo "  LoRA Alpha:    $LORA_ALPHA"
echo "  GRPO Samples:  $NUM_SAMPLES"
echo "  Dtype:         $DTYPE"
echo ""

# Step 1: Preload artifacts
if [[ "$SKIP_PRELOAD" == false ]]; then
    echo -e "${GREEN}[1/3] Preloading artifacts...${NC}"

    PRELOAD_CMD="python scripts/preload_artifacts.py \
        --model_path \"$MODEL_PATH\" \
        --tokenizer_path \"$TOKENIZER_PATH\" \
        --data_path \"$DATA_PATH\" \
        --max_prompt_length $MAX_PROMPT_LENGTH \
        --cache_dir \"$CACHE_DIR\" \
        --dtype $DTYPE"

    if [[ -n "$LORA_ADAPTER_PATH" ]]; then
        PRELOAD_CMD="$PRELOAD_CMD --lora_adapter_path \"$LORA_ADAPTER_PATH\""
    fi

    echo -e "${BLUE}Running: $PRELOAD_CMD${NC}"
    eval $PRELOAD_CMD

    if [[ $? -ne 0 ]]; then
        echo -e "${RED}Error: Preloading failed${NC}"
        exit 1
    fi
    echo ""
else
    echo -e "${YELLOW}[1/3] Skipping artifact preloading (--skip-preload specified)${NC}"
    echo ""
fi

# Step 2: Determine local cache paths
echo -e "${GREEN}[2/3] Determining local cache paths...${NC}"

# Convert model path to cache path
MODEL_CACHE_NAME=$(echo "$MODEL_PATH" | sed 's/\/$//' | sed 's/\/$//' | awk -F'/' '{print $NF}' | sed 's/\/$//')
if [[ "$MODEL_PATH" == *"/"* ]]; then
    # HuggingFace format: org/model
    MODEL_CACHE_PATH="$CACHE_DIR/models/$(echo $MODEL_PATH | sed 's/\/$//' | tr '/' '-' | sed 's/^-//')"
else
    # Local path or simple name
    MODEL_CACHE_PATH="$CACHE_DIR/models/$MODEL_CACHE_NAME"
fi

DATA_CACHE_PATH="$CACHE_DIR/datasets/$(basename $DATA_PATH)"

echo "  Model cache: $MODEL_CACHE_PATH"
echo "  Data cache:  $DATA_CACHE_PATH"
echo ""

# Step 3: Generate optimized config
echo -e "${GREEN}[3/3] Generating optimized config...${NC}"

CONFIG_OUTPUT="config_grpo_fast_$(date +%Y%m%d_%H%M%S).yaml"

cat > "$CONFIG_OUTPUT" << EOF
# Auto-generated GRPO Fast Startup Config
# Generated: $(date)
# Model: $MODEL_PATH
# Data: $DATA_PATH

defaults:
  - actor@actor_rollout_ref.actor: dp_actor
  - data@data: legacy_data
  - ref@actor_rollout_ref.ref: dp_ref
  - rollout@actor_rollout_ref.rollout: rollout
  - model@actor_rollout_ref.model: hf_model
  - critic@critic: dp_critic
  - reward_model@reward_model: reward_model
  - algorithm@algorithm.rollout_correction: rollout_correction
  - _self_

actor_rollout_ref:
  hybrid_engine: true
  nccl_timeout: 600

  actor:
    # Local cached model (not remote)
    model_path: $MODEL_CACHE_PATH

    # Enable shared memory
    use_shm: true

    # LoRA configuration
    lora_rank: $LORA_RANK
    lora_alpha: $LORA_ALPHA
    lora_dropout: 0.05
    target_modules: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    exclude_modules: ["lm_head", "embed_tokens"]
EOF

if [[ -n "$LORA_ADAPTER_PATH" ]]; then
    echo "    lora_adapter_path: $LORA_ADAPTER_PATH" >> "$CONFIG_OUTPUT"
else
    echo "    lora_adapter_path: null" >> "$CONFIG_OUTPUT"
fi

cat >> "$CONFIG_OUTPUT" << EOF

    # Use FSDP2 for faster initialization
    strategy: fsdp2

    # Optimizer
    optim: adamw
    lr: 5e-6

  ref:
    model_path: $MODEL_CACHE_PATH
    use_shm: true
    strategy: fsdp2

  rollout:
    # GRPO requires n > 1
    n: $NUM_SAMPLES

    # Layer-by-layer LoRA weight sync
    layered_summon: true

    # Rollout settings
    rollout_batch_size_per_device: 512
    temperature: 0.7
    backend: vllm
    tensor_model_parallel_size: 1
    gpu_memory_utilization: 0.7

    # Zero-copy weight transfer
    update_weights_use_ipc: true
    update_weights_bucket_megabytes: 64

  model:
    model_type: transformers.AutoModelForCausalLM

data:
  # Local cached dataset
  train_files: $DATA_CACHE_PATH
  val_files: null

  # Tokenizer
  tokenizer: $MODEL_CACHE_PATH

  # Data settings
  max_prompt_length: $MAX_PROMPT_LENGTH
  train_batch_size: 256
  num_workers: 2
  pin_memory: true

algorithm:
  # GRPO settings
  adv_estimator: grpo
  norm_adv_by_std_in_grpo: true

  gamma: 1.0
  lam: 1.0

  use_kl_in_reward: false
  kl_ctrl:
    type: fixed
    kl_coef: 0.001

trainer:
  total_epochs: 3

  project_name: grpo_fast
  experiment_name: ${MODEL_CACHE_NAME}_lora

  logger: ["console", "wandb"]

  nnodes: 1
  n_gpus_per_node: 8

  save_freq: 1
  default_local_dir: checkpoints/\${trainer.project_name}/\${trainer.experiment_name}

  resume_mode: auto

  # Skip validation for faster startup
  val_before_train: false
  test_freq: -1

  device: cuda

ray_kwargs:
  ray_init:
    num_cpus: null

custom_reward_function:
  path: null
  name: compute_score
EOF

echo -e "${GREEN}✓ Config saved to: $CONFIG_OUTPUT${NC}"
echo ""

# Final instructions
echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}Setup Complete!${NC}"
echo -e "${BLUE}========================================${NC}"
echo ""
echo -e "${GREEN}Next steps:${NC}"
echo ""
echo "1. Review the generated config:"
echo -e "   ${YELLOW}cat $CONFIG_OUTPUT${NC}"
echo ""
echo "2. Start training:"
echo -e "   ${YELLOW}python -m verl.trainer.main_ppo --config-name $CONFIG_OUTPUT${NC}"
echo ""
echo "3. Or with custom overrides:"
echo -e "   ${YELLOW}python -m verl.trainer.main_ppo \\"
echo -e "     --config-name $CONFIG_OUTPUT \\"
echo -e "     trainer.total_epochs=5 \\"
echo -e "     actor_rollout_ref.actor.lr=1e-5${NC}"
echo ""
echo -e "${GREEN}Expected startup time: <1 minute (vs 7+ minutes without preloading)${NC}"
echo ""
