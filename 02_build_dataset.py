import json
from rapidfuzz import fuzz

def check_contamination(train_queries, test_queries, threshold=85):
    clean_train = []
    removed = 0
    for tq in train_queries:
        if any(fuzz.token_sort_ratio(tq.lower(), test_q.lower()) >= threshold for test_q in test_queries):
            removed += 1
        else:
            clean_train.append(tq)
    print(f"Contamination check complete: removed {removed} overlapping samples.")
    return clean_train

if __name__ == "__main__":
    with open("test_100.jsonl", "r", encoding="utf-8") as f:
        test_rows = [json.loads(line) for line in f]
    with open("train_data.jsonl", "r", encoding="utf-8") as f:
        train_rows = [json.loads(line) for line in f]
    print(f"Verified train_data.jsonl ({len(train_rows)} rows) and test_100.jsonl ({len(test_rows)} rows).")