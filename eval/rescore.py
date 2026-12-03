import argparse
import json
import os
import re
import string
from pathlib import Path


def extract_answer(model_output, valid_labels):
    tagged_answers = re.findall(
        r"<answer>\s*([A-N])\s*</answer>", model_output, re.IGNORECASE
    )
    for answer in reversed(tagged_answers):
        label = answer.upper()
        if label in valid_labels:
            return label

    first_letter = re.search(r"[A-Z]", model_output, re.IGNORECASE)
    if first_letter:
        label = first_letter.group().upper()
        if label in valid_labels:
            return label
    return None


def score(data):
    filtered = []
    seen_test_ids = set()
    for sample in data:
        if sample.get("question_type") == "open":
            continue
        if sample["test_id"] in seen_test_ids:
            continue
        if not sample["options"]:
            continue
        seen_test_ids.add(sample["test_id"])
        filtered.append(sample)

    dataset_scores = {}
    subset_scores = {}
    for sample in filtered:
        dataset = sample["dataset"]
        dataset_counts = dataset_scores.setdefault(dataset, [0, 0])
        dataset_counts[1] += 1

        if sample["answer"] == "?":
            sample["is_correct"] = False
        else:
            answer_index = sample["options"].index(sample["answer"])
            correct_label = string.ascii_uppercase[:11][answer_index]
            labels = set(string.ascii_uppercase[: len(sample["options"])])
            predicted_label = extract_answer(sample["model_output"], labels)
            sample["is_correct"] = predicted_label == correct_label

        if sample["is_correct"]:
            dataset_counts[0] += 1

        subset = sample.get("subset", "")
        if subset:
            subset_counts = subset_scores.setdefault(f"{dataset}_{subset}", [0, 0])
            subset_counts[1] += 1
            if sample["is_correct"]:
                subset_counts[0] += 1

    scores = {
        name: correct / total if total else 0
        for name, (correct, total) in dataset_scores.items()
    }
    total_correct = sum(correct for correct, _ in dataset_scores.values())
    scores["The total score for multiple-choice questions"] = (
        total_correct / len(filtered) if filtered else 0
    )
    scores.update(
        {
            name: correct / total if total else 0
            for name, (correct, total) in subset_scores.items()
        }
    )
    return scores


def main(output_path):
    output_path = Path(output_path)
    with output_path.open(encoding="utf-8") as file:
        data = json.load(file)

    scores = score(data)
    score_path = output_path.with_name(f"{output_path.stem}_rescore_result.json")
    with score_path.open("w", encoding="utf-8") as file:
        json.dump(scores, file, ensure_ascii=False, indent=2)

    for name, accuracy in scores.items():
        print(f"【{name}】Accuracy：{accuracy:.4f}")
    print(f"Scores: {score_path}")


if __name__ == "__main__":
    out_dir = r'eval\outputs-v3'
    for file in os.listdir(out_dir):
        if not file.endswith('_result.json'):
            main(os.path.join(out_dir, file))
