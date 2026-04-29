# ============================================================
# evaluate.py
# Evaluate baseline vs fine-tuned model on test set
# Metrics: BLEU, ROUGE-L, Exact Match, BERTScore (Semantic F1)
# Logs everything to W&B for comparison
# ============================================================

import json
import math
import torch
import wandb
import numpy as np
from pathlib import Path
from unsloth import FastLanguageModel
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer as rouge_lib
from bert_score import score as bert_score

# ────────────────────────────────────────────────────────────
# CONFIG
# ────────────────────────────────────────────────────────────
MODEL_NAME       = "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit"
ADAPTER_PATH     = "models/itil-qwen2.5-1.5B-lora"
TEST_FILE        = "data/test.jsonl"
BASELINE_FILE    = "outputs/baseline_predictions.json"
OUTPUT_FILE      = "outputs/evaluation_results.json"
MAX_SEQ_LENGTH   = 2048
MAX_NEW_TOKENS   = 256
WANDB_PROJECT    = "itil-qwen3-finetune"

ALPACA_PROMPT = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{}

### Input:
{}

### Response:
"""

# ────────────────────────────────────────────────────────────
# HELPERS
# ────────────────────────────────────────────────────────────
def compute_bleu(reference: str, prediction: str) -> float:
    ref_tokens  = reference.lower().split()
    pred_tokens = prediction.lower().split()
    smoothie    = SmoothingFunction().method1
    return sentence_bleu([ref_tokens], pred_tokens, smoothing_function=smoothie)

def compute_rouge_l(reference: str, prediction: str) -> float:
    scorer = rouge_lib.RougeScorer(["rougeL"], use_stemmer=True)
    return scorer.score(reference, prediction)["rougeL"].fmeasure

def compute_exact_match(reference: str, prediction: str) -> int:
    return int(reference.strip().lower() == prediction.strip().lower())

def compute_f1_token(reference: str, prediction: str) -> float:
    ref_tokens  = set(reference.lower().split())
    pred_tokens = set(prediction.lower().split())
    if not pred_tokens or not ref_tokens:
        return 0.0
    common    = ref_tokens & pred_tokens
    precision = len(common) / len(pred_tokens)
    recall    = len(common) / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)

def generate_prediction(model, tokenizer, instruction, input_text=""):
    prompt  = ALPACA_PROMPT.format(instruction, input_text)
    inputs  = tokenizer([prompt], return_tensors="pt").to("cuda")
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
    return prediction

def evaluate_predictions(predictions, references, instructions, languages, model_name):
    results     = []
    bleu_scores = []
    rouge_scores= []
    em_scores   = []
    f1_scores   = []

    for i, (pred, ref, inst, lang) in enumerate(
        zip(predictions, references, instructions, languages)
    ):
        bleu  = compute_bleu(ref, pred)
        rouge = compute_rouge_l(ref, pred)
        em    = compute_exact_match(ref, pred)
        f1    = compute_f1_token(ref, pred)

        bleu_scores.append(bleu)
        rouge_scores.append(rouge)
        em_scores.append(em)
        f1_scores.append(f1)

        results.append({
            "id"         : i,
            "language"   : lang,
            "instruction": inst,
            "reference"  : ref,
            "prediction" : pred,
            "bleu"       : round(bleu, 4),
            "rouge_l"    : round(rouge, 4),
            "exact_match": em,
            "token_f1"   : round(f1, 4),
        })

    # BERTScore (semantic F1) — computed in batch
    print(f"Computing BERTScore for {model_name}...")
    P, R, F1 = bert_score(
        predictions,
        references,
        lang        = "en",   # handles multilingual reasonably
        model_type  = "distilbert-base-uncased",
        verbose     = False,
    )
    bert_f1_scores = F1.tolist()

    for i, score in enumerate(bert_f1_scores):
        results[i]["bert_score_f1"] = round(score, 4)

    summary = {
        "model"           : model_name,
        "n_samples"       : len(results),
        "bleu_avg"        : round(np.mean(bleu_scores), 4),
        "rouge_l_avg"     : round(np.mean(rouge_scores), 4),
        "exact_match_avg" : round(np.mean(em_scores), 4),
        "token_f1_avg"    : round(np.mean(f1_scores), 4),
        "bert_score_f1_avg": round(np.mean(bert_f1_scores), 4),
    }

    return results, summary

# ────────────────────────────────────────────────────────────
# MAIN
# ────────────────────────────────────────────────────────────
def main():
    Path("outputs").mkdir(exist_ok=True)

    # ── Load test set ──────────────────────────────────────
    with open(TEST_FILE, "r", encoding="utf-8") as f:
        test_data = [json.loads(line) for line in f if line.strip()]

    references   = [d["output"]      for d in test_data]
    instructions = [d["instruction"] for d in test_data]
    inputs_      = [d.get("input","") for d in test_data]
    languages    = [d.get("language","en") for d in test_data]

    print(f"Test set: {len(test_data)} examples")

    # ── W&B ───────────────────────────────────────────────
    wandb.init(
        project  = WANDB_PROJECT,
        name     = "evaluation-baseline-vs-finetuned",
        job_type = "evaluation",
    )

    # ══════════════════════════════════════════════════════
    # PART 1 — BASELINE
    # ══════════════════════════════════════════════════════
    print("\n── Evaluating BASELINE ──")
    with open(BASELINE_FILE, "r", encoding="utf-8") as f:
        baseline_data = json.load(f)

    baseline_preds = [d["prediction"] for d in baseline_data]

    baseline_results, baseline_summary = evaluate_predictions(
        baseline_preds, references, instructions, languages, "baseline"
    )
    print(f"Baseline → BLEU: {baseline_summary['bleu_avg']} | "
          f"ROUGE-L: {baseline_summary['rouge_l_avg']} | "
          f"Token F1: {baseline_summary['token_f1_avg']} | "
          f"BERTScore F1: {baseline_summary['bert_score_f1_avg']}")

    # ══════════════════════════════════════════════════════
    # PART 2 — FINE-TUNED MODEL
    # ══════════════════════════════════════════════════════
    print("\n── Loading fine-tuned model ──")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name     = MODEL_NAME,
        max_seq_length = MAX_SEQ_LENGTH,
        dtype          = None,
        load_in_4bit   = True,
    )

    # Load LoRA adapter
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, ADAPTER_PATH)
    FastLanguageModel.for_inference(model)

    print("Generating fine-tuned predictions...")
    finetuned_preds = []
    for i, (inst, inp) in enumerate(zip(instructions, inputs_)):
        pred = generate_prediction(model, tokenizer, inst, inp)
        finetuned_preds.append(pred)
        print(f"  [{i+1}/{len(instructions)}] done")

    finetuned_results, finetuned_summary = evaluate_predictions(
        finetuned_preds, references, instructions, languages, "finetuned"
    )
    print(f"Fine-tuned → BLEU: {finetuned_summary['bleu_avg']} | "
          f"ROUGE-L: {finetuned_summary['rouge_l_avg']} | "
          f"Token F1: {finetuned_summary['token_f1_avg']} | "
          f"BERTScore F1: {finetuned_summary['bert_score_f1_avg']}")

    # ══════════════════════════════════════════════════════
    # PART 3 — LOG TO W&B
    # ══════════════════════════════════════════════════════

    # Summary bar chart comparison
    wandb.log({
        "comparison/bleu_baseline"         : baseline_summary["bleu_avg"],
        "comparison/bleu_finetuned"        : finetuned_summary["bleu_avg"],
        "comparison/rouge_l_baseline"      : baseline_summary["rouge_l_avg"],
        "comparison/rouge_l_finetuned"     : finetuned_summary["rouge_l_avg"],
        "comparison/token_f1_baseline"     : baseline_summary["token_f1_avg"],
        "comparison/token_f1_finetuned"    : finetuned_summary["token_f1_avg"],
        "comparison/bert_f1_baseline"      : baseline_summary["bert_score_f1_avg"],
        "comparison/bert_f1_finetuned"     : finetuned_summary["bert_score_f1_avg"],
    })

    # Detailed results table
    columns = ["id", "language", "instruction", "reference",
               "baseline_pred", "finetuned_pred",
               "bleu_base", "bleu_ft",
               "rouge_base", "rouge_ft",
               "f1_base", "f1_ft",
               "bert_base", "bert_ft"]

    table = wandb.Table(columns=columns)
    for b, f in zip(baseline_results, finetuned_results):
        table.add_data(
            b["id"], b["language"], b["instruction"], b["reference"],
            b["prediction"], f["prediction"],
            b["bleu"],   f["bleu"],
            b["rouge_l"],f["rouge_l"],
            b["token_f1"],f["token_f1"],
            b["bert_score_f1"], f["bert_score_f1"],
        )
    wandb.log({"evaluation/comparison_table": table})

    # ══════════════════════════════════════════════════════
    # PART 4 — SAVE LOCALLY
    # ══════════════════════════════════════════════════════
    final_output = {
        "baseline_summary" : baseline_summary,
        "finetuned_summary": finetuned_summary,
        "improvement": {
            "bleu"    : round(finetuned_summary["bleu_avg"]         - baseline_summary["bleu_avg"], 4),
            "rouge_l" : round(finetuned_summary["rouge_l_avg"]      - baseline_summary["rouge_l_avg"], 4),
            "token_f1": round(finetuned_summary["token_f1_avg"]     - baseline_summary["token_f1_avg"], 4),
            "bert_f1" : round(finetuned_summary["bert_score_f1_avg"]- baseline_summary["bert_score_f1_avg"], 4),
        },
        "baseline_results" : baseline_results,
        "finetuned_results": finetuned_results,
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(final_output, f, ensure_ascii=False, indent=2)

    print(f"\nSaved to {OUTPUT_FILE}")

    # ── Print final comparison table ──────────────────────
    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    print(f"{'Metric':<20} {'Baseline':>10} {'Fine-tuned':>12} {'Δ':>8}")
    print("-"*60)
    for metric in ["bleu_avg", "rouge_l_avg", "token_f1_avg", "bert_score_f1_avg"]:
        label = metric.replace("_avg","").replace("_"," ").upper()
        b = baseline_summary[metric]
        f = finetuned_summary[metric]
        delta = f - b
        arrow = "↑" if delta > 0 else "↓"
        print(f"{label:<20} {b:>10.4f} {f:>12.4f} {arrow}{abs(delta):>6.4f}")
    print("="*60)

    wandb.finish()

if __name__ == "__main__":
    main()