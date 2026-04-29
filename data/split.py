import json
import random
from pathlib import Path

INPUT_FILE   = "data/itil_clean.jsonl"
TRAIN_FILE   = "data/train.jsonl"
DEV_FILE     = "data/dev.jsonl"
TEST_FILE    = "data/test.jsonl"
SEED         = 42

def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f if line.strip()]

    # Separate by language for stratified split
    en = [r for r in data if r["language"] == "en"]
    fr = [r for r in data if r["language"] == "fr"]

    random.seed(SEED)
    random.shuffle(en)
    random.shuffle(fr)

    def split_list(lst, train=0.8, dev=0.1):
        n = len(lst)
        t = int(n * train)
        d = int(n * dev)
        return lst[:t], lst[t:t+d], lst[t+d:]

    en_train, en_dev, en_test = split_list(en)
    fr_train, fr_dev, fr_test = split_list(fr)

    train = en_train + fr_train
    dev   = en_dev   + fr_dev
    test  = en_test  + fr_test

    random.shuffle(train)

    def save(data, path):
        with open(path, "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    save(train, TRAIN_FILE)
    save(dev,   DEV_FILE)
    save(test,  TEST_FILE)

    print(f"Train: {len(train)} | Dev: {len(dev)} | Test: {len(test)}")
    print(f"Saved to data/train.jsonl, data/dev.jsonl, data/test.jsonl")

if __name__ == "__main__":
    main()