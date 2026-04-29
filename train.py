# ============================================================
# train.py
# Fine-tune Qwen2.5 (1.5B or 3B) on ITIL QA dataset
# Uses Unsloth + LoRA + W&B + checkpoint resume
# ============================================================

import os
import math
import torch
import wandb
from pathlib import Path
from datasets import load_dataset
from unsloth import FastLanguageModel
from trl.trainer.sft_trainer import SFTTrainer
from transformers import TrainingArguments, TrainerCallback

# ────────────────────────────────────────────────────────────
# CONFIG — only change things here
# ────────────────────────────────────────────────────────────

MODEL_SIZE = "1.5B"   # change to "3B" for larger model

MODELS = {
    "1.5B": "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit",
    "3B"  : "unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
}

MODEL_NAME     = MODELS[MODEL_SIZE]
TRAIN_FILE     = "data/train.jsonl"
DEV_FILE       = "data/dev.jsonl"
OUTPUT_DIR     = f"./checkpoints/qwen2.5-{MODEL_SIZE}"
MAX_SEQ_LENGTH = 2048

# LoRA
LORA_R       = 16
LORA_ALPHA   = 32
LORA_DROPOUT = 0.05

# Training
EPOCHS        = 3
BATCH_SIZE    = 4
GRAD_ACCUM    = 4
LEARNING_RATE = 2e-4
WARMUP_RATIO  = 0.1

# W&B
WANDB_PROJECT  = "itil-qwen3-finetune"
WANDB_RUN_NAME = f"qwen2.5-{MODEL_SIZE}-lora-r{LORA_R}"

# Resume — set to checkpoint path string or leave None
RESUME_FROM_CHECKPOINT = None

# ────────────────────────────────────────────────────────────
# 1. WANDB INIT
# ────────────────────────────────────────────────────────────
wandb.init(
    project = WANDB_PROJECT,
    name    = WANDB_RUN_NAME,
    resume  = "allow",
    config  = {
        "model"       : MODEL_NAME,
        "model_size"  : MODEL_SIZE,
        "lora_r"      : LORA_R,
        "lora_alpha"  : LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "epochs"      : EPOCHS,
        "batch_size"  : BATCH_SIZE,
        "grad_accum"  : GRAD_ACCUM,
        "lr"          : LEARNING_RATE,
        "rslora"      : True,
    }
)

# ────────────────────────────────────────────────────────────
# 2. LOAD DATASETS
# ────────────────────────────────────────────────────────────
print("Loading datasets...")
train_data = load_dataset("json", data_files=TRAIN_FILE, split="train")
eval_data  = load_dataset("json", data_files=DEV_FILE,   split="train")
print(f"Train: {len(train_data)} | Dev: {len(eval_data)}")
wandb.config.update({"train_size": len(train_data), "dev_size": len(eval_data)})

# ────────────────────────────────────────────────────────────
# 3. LOAD MODEL
# ────────────────────────────────────────────────────────────
print(f"Loading model: {MODEL_NAME}")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name     = MODEL_NAME,
    max_seq_length = MAX_SEQ_LENGTH,
    dtype          = None,
    load_in_4bit   = True,
)

# ────────────────────────────────────────────────────────────
# 4. LORA ADAPTERS
# ────────────────────────────────────────────────────────────
model = FastLanguageModel.get_peft_model(
    model,
    r              = LORA_R,
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    lora_alpha     = LORA_ALPHA,
    lora_dropout   = LORA_DROPOUT,
    bias           = "none",
    use_gradient_checkpointing = "unsloth",
    random_state   = 42,
    use_rslora     = True,
)

# ────────────────────────────────────────────────────────────
# 5. PROMPT TEMPLATE + FORMAT
# ────────────────────────────────────────────────────────────
ALPACA_PROMPT = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{}

### Input:
{}

### Response:
{}"""

def format_prompts(examples):
    texts = []
    for inst, inp, out in zip(
        examples["instruction"],
        examples["input"],
        examples["output"]
    ):
        texts.append(ALPACA_PROMPT.format(inst, inp, out) + tokenizer.eos_token)
    return {"text": texts}

train_data = train_data.map(format_prompts, batched=True)
eval_data  = eval_data.map(format_prompts, batched=True)

# ────────────────────────────────────────────────────────────
# 6. PERPLEXITY CALLBACK
# ────────────────────────────────────────────────────────────
class PerplexityCallback(TrainerCallback):
    def on_evaluate(self, args, state, control, metrics, **kwargs):
        if "eval_loss" in metrics:
            metrics["eval_perplexity"] = round(math.exp(metrics["eval_loss"]), 3)
        if "train_loss" in metrics:
            metrics["train_perplexity"] = round(math.exp(metrics["train_loss"]), 3)

# ────────────────────────────────────────────────────────────
# 7. TRAINING ARGS
# ────────────────────────────────────────────────────────────
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

training_args = TrainingArguments(
    output_dir                  = OUTPUT_DIR,
    num_train_epochs            = EPOCHS,
    per_device_train_batch_size = BATCH_SIZE,
    per_device_eval_batch_size  = BATCH_SIZE,
    gradient_accumulation_steps = GRAD_ACCUM,
    warmup_ratio                = WARMUP_RATIO,
    learning_rate               = LEARNING_RATE,
    lr_scheduler_type           = "cosine",
    fp16                        = not torch.cuda.is_bf16_supported(),
    bf16                        = torch.cuda.is_bf16_supported(),
    logging_steps               = 5,
    eval_strategy               = "steps",
    eval_steps                  = 25,
    save_strategy               = "steps",
    save_steps                  = 25,
    save_total_limit            = 3,
    load_best_model_at_end      = True,
    metric_for_best_model       = "eval_loss",
    report_to                   = "wandb",
    run_name                    = WANDB_RUN_NAME,
    seed                        = 42,
)

# ────────────────────────────────────────────────────────────
# 8. TRAINER
# ────────────────────────────────────────────────────────────
trainer = SFTTrainer(
    model              = model,
    tokenizer          = tokenizer,
    train_dataset      = train_data,
    eval_dataset       = eval_data,
    dataset_text_field = "text",
    max_seq_length     = MAX_SEQ_LENGTH,
    args               = training_args,
    callbacks          = [PerplexityCallback()],
)

# ────────────────────────────────────────────────────────────
# 9. TRAIN
# ────────────────────────────────────────────────────────────
print(f"Starting training — model: {MODEL_SIZE} | epochs: {EPOCHS}")
trainer.train(resume_from_checkpoint=RESUME_FROM_CHECKPOINT)

# ────────────────────────────────────────────────────────────
# 10. SAVE ADAPTER
# ────────────────────────────────────────────────────────────
SAVE_PATH = f"models/itil-qwen2.5-{MODEL_SIZE}-lora"
Path("models").mkdir(exist_ok=True)
model.save_pretrained(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)
print(f"Adapter saved to {SAVE_PATH}")

# Uncomment to push to HuggingFace Hub (private)
# model.push_to_hub("your-hf-username/itil-qwen2.5-lora", private=True)

wandb.finish()
print("Training complete!")