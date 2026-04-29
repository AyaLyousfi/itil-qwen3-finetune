# data/prepare.py
# Cleans, tags language, validates structure, converts to chat format

import json
import re
from pathlib import Path
from langdetect import detect

INPUT_FILE  = "itil_alpaca.jsonl"
OUTPUT_FILE = "data/itil_clean.jsonl"

def detect_language(text):
    try:
        lang = detect(text)
        return "fr" if lang == "fr" else "en"
    except:
        return "en"

def clean_text(text):
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)       # collapse multiple spaces
    text = re.sub(r'\n+', ' ', text)       # remove newlines inside text
    return text

def is_valid(record):
    # Must have all three fields, non-empty instruction and output
    return (
        isinstance(record.get("instruction"), str) and len(record["instruction"].strip()) > 10 and
        isinstance(record.get("output"), str)      and len(record["output"].strip()) > 10 and
        "input" in record
    )

def to_chat_format(record, lang):
    system = (
        "You are an ITIL expert assistant. Answer questions about IT Service Management clearly and accurately."
        if lang == "en" else
        "Vous êtes un assistant expert ITIL. Répondez aux questions sur la gestion des services informatiques de manière claire et précise."
    )
    return {
        "instruction": clean_text(record["instruction"]),
        "input":       clean_text(record.get("input", "")),
        "output":      clean_text(record["output"]),
        "language":    lang,
        "system":      system,
        # Chat format (for reference / future use)
        "messages": [
            {"role": "system",    "content": system},
            {"role": "user",      "content": clean_text(record["instruction"])},
            {"role": "assistant", "content": clean_text(record["output"])},
        ]
    }

def main():
    Path("data").mkdir(exist_ok=True)

    # Load
    records = []
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    print(f"Loaded: {len(records)} records")

    # Deduplicate by instruction
    seen = set()
    unique = []
    for r in records:
        key = r["instruction"].strip().lower()
        if key not in seen:
            seen.add(key)
            unique.append(r)

    print(f"After dedup: {len(unique)} records")

    # Validate + clean + tag
    cleaned = []
    lang_counts = {"en": 0, "fr": 0}
    skipped = 0

    for r in unique:
        if not is_valid(r):
            skipped += 1
            continue
        lang = detect_language(r["instruction"] + " " + r["output"])
        lang_counts[lang] += 1
        cleaned.append(to_chat_format(r, lang))

    print(f"Valid: {len(cleaned)} | Skipped: {skipped}")
    print(f"English: {lang_counts['en']} | French: {lang_counts['fr']}")

    # Save
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for record in cleaned:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()