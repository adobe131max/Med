"""Generate image-grounded multiple-choice options from VGMED questions."""

import re
import json
import random
import argparse
from pathlib import Path

import jsonlines
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from utils import build_vllm_vlm_request, write_jsonl_record


DEFAULT_MODEL = "/dat99/priv/jhliu4/gjz/models/Qwen3.8-27B"
LETTERS = "ABCDEFGH"
PROMPT_TEMPLATE = """Create a multiple-choice version of the medical visual question using the image. The options must include exactly one correct answer and at least one plausible but incorrect distractor. Choose the number of options that fits the question: use exactly two options for a binary yes/no or true/false question, and 3-5 options for other questions. Make every option concise, mutually exclusive, medically plausible, and answerable from the image and question. Do not add explanations. Randomize the correct answer position.
Return only this structure, with no markdown or text outside the tags:
<options>
{{"options": ["option text", ...], "answer": "exact text of the correct option"}}
</options>

Question: {question}"""
OPTIONS_RE = re.compile(r"<options>\s*(\{.*?\})\s*</options>", re.I | re.S)


def parse_options(text):
    match = OPTIONS_RE.search(text)
    if not match:
        raise ValueError("missing <options>{...}</options> block")
    payload = json.loads(match.group(1))
    options = payload.get("options")
    correct_text = payload.get("answer")
    
    if not isinstance(correct_text, str) or not correct_text.strip():
        raise ValueError("missing or empty answer")
    correct_text = correct_text.strip()
    
    if not isinstance(options, list) or not 2 <= len(options) <= 5:
        raise ValueError("expected 2-5 options")
    options = [str(option).strip() for option in options]
    if any(not option for option in options):
        raise ValueError("options must not be empty")
    normalized = [re.sub(r"\W+", " ", option.lower()).strip() for option in options]
    if len(set(normalized)) != len(normalized):
        raise ValueError("duplicate options")
    
    random.shuffle(options)
    matches = [i for i, option in enumerate(options) if option == correct_text]
    if len(matches) != 1:
        raise ValueError("answer must exactly match one option")
    return options, matches[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--max-model-len", type=int, default=65536)
    parser.add_argument("--tensor-parallel-size", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--use-original-image", action="store_true", help="Use original image instead of boxed teacher image")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", default="outputs/vgmed_mc_options.jsonl")
    parser.add_argument("--audit-output", default="outputs/vgmed_mc_options_audit.jsonl")
    args = parser.parse_args()

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=0.85,
        trust_remote_code=True
    )
    sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens
    )
    processor = AutoProcessor.from_pretrained(args.model)
    
    with jsonlines.open(args.manifest) as reader:
        rows = list(reader)
    
    # NOTE: for test
    # rows = random.Random(42).sample(rows, 1000)

    output_path, audit_path = Path(args.output), Path(args.audit_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    accepted = 0
    
    with output_path.open("w", encoding="utf-8") as out, audit_path.open("w", encoding="utf-8") as audit:
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            requests, usable = [], []
            for row in batch:
                question = row.get("question")
                image_field = row.get("image") if args.use_original_image else row.get("teacher_image")
                
                image_path = Path(image_field)
                if not image_path.is_absolute():
                    if args.use_original_image:
                        image_path = Path('/dat99/priv/jhliu4/gjz/dataset/guimeng-liu___vgmed') / image_path
                    else:
                        image_path = Path('/dat99/priv/jhliu4/gjz/projects/build-dataset/outputs') / image_path
                
                prompt = PROMPT_TEMPLATE.format(question=question)
                messages = [{
                    "role": "user",
                    "content": [
                        {"type": "image", "image": str(image_path)},
                        {"type": "text", "text": prompt},
                    ]
                }]
                requests.append(build_vllm_vlm_request(messages, processor, enable_thinking=False))
                usable.append((row, question, prompt))

            outputs = llm.generate(requests, sampling_params=sampling)
            
            for (row, question, prompt), result in zip(usable, outputs):
                raw = result.outputs[0].text.strip()
                try:
                    options, correct_index = parse_options(raw)
                    option_map = dict(zip(LETTERS, options))
                    answer_letter = LETTERS[correct_index]
                    result_row = {
                        **row,
                        "options": option_map,
                        "answer_letter": answer_letter,
                        "option_generation_model": args.model,
                    }
                    write_jsonl_record(out, result_row)
                    write_jsonl_record(audit, {**result_row, "option_generation_prompt": prompt, "option_generation_raw": raw})
                    accepted += 1
                except Exception as exc:
                    write_jsonl_record(audit, {**row, "option_generation_raw": raw, "option_error": repr(exc), "option_generation_prompt": prompt})
            print(f"Processed {min(start + len(batch), len(rows))}/{len(rows)}; valid options: {accepted}")
    print(f"Valid option sets: {accepted}/{len(rows)}")
    print(f"Options JSONL: {output_path}\nAudit JSONL: {audit_path}")


if __name__ == "__main__":
    main()
