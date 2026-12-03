"""Generate multiple teacher choices, vote, and keep matches with option-generation key."""

import argparse
import jsonlines

from pathlib import Path
from tqdm import tqdm
from vllm import LLM, SamplingParams
from transformers import AutoProcessor
from utils import select_majority_answer, write_jsonl_record, build_vllm_vlm_request, extract_answer


DEFAULT_MODEL = "/dat99/priv/jhliu4/gjz/models/Qwen3.8-27B"
PROMPT_TEMPLATE = """You are answering a medical visual question. The image contains red bounding boxes marking the region relevant to the question. Carefully reason about the image and question before answering. Select exactly one of the listed options. If the image does not support a reliable conclusion, still select the best-supported option. Put only the option letter inside exactly one <answer>...</answer> tag.

Question: {question}"""


def normalize_choice(text, valid_letters):
    """Accept only a single option key, case-insensitively."""
    if text is None:
        return None
    choice = text.strip().upper()
    return choice if choice in valid_letters else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--max-model-len", type=int, default=65536)
    parser.add_argument("--tensor-parallel-size", type=int, default=8)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--min-agreement", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="outputs/vgmed_mc_consensus.jsonl")
    parser.add_argument("--audit-output", default="outputs/vgmed_mc_answers_audit.jsonl")
    args = parser.parse_args()

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=0.9,
        trust_remote_code=True,
    )
    sampling_params = SamplingParams(
        n=args.num_generations,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )
    processor = AutoProcessor.from_pretrained(args.model)
    
    with jsonlines.open(args.input) as reader:
        rows = list(reader)

    output_path, audit_path = Path(args.output), Path(args.audit_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    accepted = 0

    with output_path.open("w", encoding="utf-8") as accepted_file, audit_path.open("w", encoding="utf-8") as audit_file:
        for start in tqdm(range(0, len(rows), args.batch_size), desc="Processing batches"):
            batch_rows = rows[start:start + args.batch_size]
            requests, prompts, usable_rows = [], [], []
            for row in batch_rows:
                question = row.get("question")
                teacher_image = row.get("teacher_image")
                options = row.get("options")
                key = row.get("answer_letter")

                option_letters = list(options)

                image_path = Path(teacher_image)
                if not image_path.is_absolute():
                    image_path = Path('/dat99/priv/jhliu4/gjz/projects/build-dataset/outputs') / image_path

                problem = question + "\n" + "\n".join(f"{letter}. {options[letter]}" for letter in option_letters)
                prompt = PROMPT_TEMPLATE.format(question=problem)
                
                messages = [{
                    "role": "user",
                    "content": [
                        {"type": "image", "image": str(image_path)},
                        {"type": "text", "text": prompt},
                    ]
                }]
                requests.append(build_vllm_vlm_request(messages, processor, enable_thinking=True, reasoning_effort="low"))
                prompts.append(prompt)
                usable_rows.append((row, problem, question, option_letters, key))

            outputs = llm.generate(requests, sampling_params=sampling_params)
            batch_raw_answers = [[item.text.strip() for item in output.outputs] for output in outputs]

            for (row, problem, question, option_letters, expected_key), prompt, raw_answers in zip(usable_rows, prompts, batch_raw_answers):
                valid_answers = [
                    choice for choice in (normalize_choice(extract_answer(raw), option_letters) for raw in raw_answers)
                    if choice is not None
                ]
                voted_answer, agreement = select_majority_answer(valid_answers, args.min_agreement)
                voted_answer = voted_answer.upper() if voted_answer else None
                matches_generated_key = voted_answer == expected_key
                audit_row = {
                    **row,
                    "option_generation_model": args.model,
                    "answer_prompt": prompt,
                    "num_generations": args.num_generations,
                    "num_valid_answers": len(valid_answers),
                    "raw_answer_candidates": raw_answers,
                    "answer_candidates": valid_answers,
                    "voted_answer_letter": voted_answer,
                    "agreement_count": agreement,
                    "generated_answer_letter": expected_key,
                    "matches_generated_answer": matches_generated_key,
                }
                write_jsonl_record(audit_file, audit_row)

                # Keep only consensus votes that agree with the answer from
                # generate_mc_options.py; all other rows remain in the audit file.
                if voted_answer is not None and matches_generated_key:
                    training_row = {
                        "id": row.get("id"),
                        "image": row.get("image"),
                        "teacher_image": row.get("teacher_image"),
                        "original_bboxes": row.get("original_bboxes"),
                        "problem": problem,
                        "answer": voted_answer,
                        "extra_info": {
                            "problem": problem,
                            "question": question,
                            "options": row["options"],
                            "answer": voted_answer,
                            "answer_source": "majority_vote",
                            "source": row.get("source"),
                            "modality": row.get("modality"),
                            "label": row.get("label"),
                        },
                    }
                    write_jsonl_record(accepted_file, training_row)
                    accepted += 1

            processed = min(start + len(batch_rows), len(rows))
            print(f"Processed {processed}/{len(rows)}; kept matching consensus: {accepted}")

    print(f"Kept: {accepted}/{len(rows)}")
    print(f"Training JSONL: {output_path}")
    print(f"Audit JSONL: {audit_path}")


if __name__ == "__main__":
    main()
