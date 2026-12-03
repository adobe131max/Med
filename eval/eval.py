import argparse
import ast
import difflib
import json
import random
import re
import string
import traceback
from pathlib import Path

from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor
from vllm import LLM, SamplingParams


def str_similarity(str1, str2):
    return difflib.SequenceMatcher(None, str1, str2).ratio()


def find_most_similar_index(str_list, target_str):
    """Return the index of the most similar string, preserving scorer tie behavior."""
    most_similar_index = None
    highest_similarity = 0
    for index, candidate in enumerate(str_list):
        similarity = str_similarity(candidate, target_str)
        if similarity >= highest_similarity:
            most_similar_index = index
            highest_similarity = similarity
    return most_similar_index


def match_choice3(text, options):
    valid_labels = {label.upper() for label in options}

    # Only use the explicitly tagged final answer. Ignore any letters in the
    # reasoning outside <answer>...</answer> to avoid accidental matches.
    answer_matches = re.findall(r"<answer>\s*([A-N])\s*</answer>", text, re.I)
    for answer in reversed(answer_matches):
        label = answer.upper()
        if label in valid_labels:
            return label, 1

    return None, 0


def test_mmlu(sample):
    choice_map = {
        string.ascii_uppercase[index]: option
        for index, option in enumerate(sample["options"])
    }
    parsed = match_choice3(sample["model_output"], choice_map)
    return parsed[0] == sample["answer"]


def score_mix_llava(data):
    """Compute the same dataset/subset accuracies as HuatuoGPT-Vision/scorer.py."""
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

    print(f"filted_data: {len(filtered)} datas:{len(data)}")
    dataset_scores = {}
    subset_scores = {}
    for sample in filtered:
        dataset = sample["dataset"]
        counts = dataset_scores.setdefault(dataset, [0, 0])
        counts[1] += 1
        try:
            if sample["answer"] == "?":
                sample["is_correct"] = False
            else:
                answer_label = string.ascii_uppercase[:11][sample["options"].index(sample["answer"])]
                sample["answer"] = answer_label
                sample["is_correct"] = test_mmlu(sample)
        except Exception:
            print(sample)
            traceback.print_exc()
            raise

        if sample["is_correct"]:
            counts[0] += 1
        subset = sample.get("subset", "")
        if subset:
            subset_counts = subset_scores.setdefault(f"{dataset}_{subset}", [0, 0])
            subset_counts[1] += 1
            if sample["is_correct"]:
                subset_counts[0] += 1

    scores = {}
    for name, (correct, total) in dataset_scores.items():
        accuracy = correct / total if correct > 0 else 0
        print(f"【{name}】Accuracy：{accuracy:.4f}   question number:{total}")
        scores[name] = accuracy

    total_correct = sum(correct for correct, _ in dataset_scores.values())
    total_accuracy = total_correct / len(filtered) if filtered else 0
    print(
        "The total score for multiple-choice questions："
        f"{total_accuracy:.3f}   question number: {len(filtered)}"
    )
    scores["The total score for multiple-choice questions"] = total_accuracy

    print("\n" + "-------" * 4)
    for name, (correct, total) in subset_scores.items():
        accuracy = correct / total if correct > 0 else 0
        print(f"【{name}】Accuracy：{accuracy:.4f}   question number:{total}")
        scores[name] = accuracy

    if filtered:
        for sample in random.sample(filtered, min(5, len(filtered))):
            print(
                {
                    "Input": sample.get("query"),
                    "Output": sample.get("model_output"),
                    "Answer": sample.get("answer"),
                    "Dataset": sample.get("dataset"),
                }
            )
    return scores


def load_dataset(data_path):
    with Path(data_path).open(encoding="utf-8") as file:
        data = json.load(file)

    samples = []
    for test_id, original in enumerate(data, start=1):
        sample = dict(original)
        options = sample["options"]
        if isinstance(options, str):
            options = ast.literal_eval(options)
        if not isinstance(options, (list, tuple)):
            raise TypeError(f"options for test_id={test_id} must be a list")
        if len(options) > len(string.ascii_uppercase):
            raise ValueError(f"too many options for test_id={test_id}")
        sample["options"] = list(options)
        option_lines = [
            f"{letter}. {option}"
            for letter, option in zip(string.ascii_uppercase, options)
        ]
        sample["query"] = (
            f"{sample['question']}\n{chr(10).join(option_lines)}\n"
            "Solve the question using the image and choices if provided. You may reason silently, "
            "but your final response must contain exactly one option letter inside "
            "<answer></answer> tags, for example: <answer>A</answer>. "
            "Do not put any other text inside the tags."
        )
        sample["test_id"] = test_id
        samples.append(sample)
    return samples


def resolve_image_path(data_path, image_path):
    path = Path(image_path)
    if not path.is_absolute():
        path = Path(data_path).parent / path
    if not path.is_file():
        raise FileNotFoundError(f"image does not exist: {path}")
    return path


def make_conversation(sample, data_path):
    content = []
    image_paths = sample.get("image") or []
    if isinstance(image_paths, str):
        image_paths = [image_paths]

    # Keep image handles alive through generation; vLLM accepts PIL images as multimodal input.
    opened_images = []
    for image_path in image_paths:
        with Image.open(resolve_image_path(data_path, image_path)) as image:
            image = image.convert("RGB")
        opened_images.append(image)
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": sample["query"]})
    return [{"role": "user", "content": content}], opened_images


def evaluate(args):
    samples = load_dataset(args.data_path)
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)

    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        dtype=args.dtype,
        trust_remote_code=True,
    )
    sampling_params = SamplingParams(
        # temperature=0.0,
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        # min_p=0.0,
        # presence_penalty=1.5,
        # repetition_penalty=1.0,
        max_tokens=args.max_new_tokens,
    )

    results = []
    for start in tqdm(range(0, len(samples), args.batch_size), desc="Evaluating"):
        batch = samples[start : start + args.batch_size]
        requests = []
        image_refs = []
        for sample in batch:
            conversation, opened_images = make_conversation(sample, args.data_path)
            prompt = processor.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            images = [
                item["image"] for item in conversation[0]["content"] if item["type"] == "image"
            ]
            request = {"prompt": prompt}
            if images:
                request["multi_modal_data"] = {"image": images}
            requests.append(request)
            image_refs.extend(opened_images)

        outputs = llm.generate(requests, sampling_params=sampling_params)
        for sample, output in zip(batch, outputs):
            result = dict(sample)
            result["model_output"] = output.outputs[0].text.strip()
            results.append(result)
        # References can now be released after this batch has completed.
        del image_refs

    model_name = Path(args.model_path.rstrip("/\\")).name
    task_name = f"{model_name}_{Path(args.data_path).stem}"
    output_path = Path(args.output_path) if args.output_path else Path(f"{task_name}.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)

    scores = score_mix_llava(results)
    score_path = output_path.with_name(f"{output_path.stem}_result.json")
    with score_path.open("w", encoding="utf-8") as file:
        json.dump(scores, file, ensure_ascii=False, indent=2)
    print(f"Test results: {output_path}")
    print(f"Question count: {len(results)}")
    print(f"Scores: {score_path}")
    print(json.dumps(scores, ensure_ascii=False, indent=2))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="/dat99/priv/jhliu4/gjz/dataset/Medical_Multimodal_Evaluation_Data/medical_multimodel_evaluation_data.json")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_path", default=None)
    parser.add_argument("--batch_size", type=int, default=8192)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    evaluate(parse_args())
