import json
import torch
import wandb
from pathlib import Path
from unsloth import FastLanguageModel

MODEL_NAME     = "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit"
TEST_FILE      = "data/test.jsonl"
OUTPUT_FILE    = "outputs/baseline_predictions.json"
MAX_NEW_TOKENS = 256
N_SAMPLES      = 32   # use full test set
WANDB_PROJECT  = "itil-qwen3-finetune"

ALPACA_PROMPT = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{}

### Input:
{}

### Response:
"""

with open(TEST_FILE, "r", encoding="utf-8") as f:
    test_data = [json.loads(line) for line in f if line.strip()]

test_data = test_data[:N_SAMPLES]
print(f"Testing on {len(test_data)} examples")


print(f"Loading base model: {MODEL_NAME}")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name     = MODEL_NAME,
    max_seq_length = 2048,
    dtype          = None,
    load_in_4bit   = True,
)
FastLanguageModel.for_inference(model)

# GENERATE PREDICTIONS

wandb.init(project=WANDB_PROJECT, name="baseline-eval", job_type="baseline")
Path("outputs").mkdir(exist_ok=True)

results = []

for i, sample in enumerate(test_data):
    prompt = ALPACA_PROMPT.format(
        sample["instruction"],
        sample.get("input", "")
    )

    inputs = tokenizer([prompt], return_tensors="pt").to("cuda")

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens = MAX_NEW_TOKENS,
            use_cache      = True,
            temperature    = 0.1,
            do_sample      = True,
        )

    decoded    = tokenizer.decode(output[0], skip_special_tokens=True)
    prediction = decoded.split("### Response:")[-1].strip()

    results.append({
        "id"         : i,
        "instruction": sample["instruction"],
        "reference"  : sample["output"],
        "prediction" : prediction,
        "language"   : sample.get("language", "en"),
    })

    print(f"[{i+1}/{len(test_data)}] {sample['instruction'][:60]}...")
    print(f"  REF : {sample['output'][:100]}...")
    print(f"  PRED: {prediction[:100]}...")
    print()


# SAVE

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"\nSaved {len(results)} predictions to {OUTPUT_FILE}")

# Log to W&B as a table
table = wandb.Table(columns=["id", "language", "instruction", "reference", "prediction"])
for r in results:
    table.add_data(r["id"], r["language"], r["instruction"], r["reference"], r["prediction"])

wandb.log({"baseline/predictions": table})
wandb.finish()
print("Baseline predictions logged to W&B")