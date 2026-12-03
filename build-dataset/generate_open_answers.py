import random
import argparse
import jsonlines

from tqdm import tqdm
from pathlib import Path
from vllm import LLM, SamplingParams
from transformers import AutoProcessor
from utils import select_majority_answer, write_jsonl_record, build_vllm_vlm_request, extract_answer


DEFAULT_MODEL = "/dat99/priv/jhliu4/gjz/models/Qwen3.8-27B"
PROMPT_TEMPLATE = """You are answering a medical visual question. The image contains red bounding boxes marking the region relevant to the question. Carefully reason about the image and question before answering, using relevant medical knowledge. If the image does not support a reliable conclusion, say so rather than inventing details. Then provide the final answer inside exactly one <answer>...</answer> tag. Keep the content inside the tags concise and direct; do not include reasoning there.

Question: {question}"""



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-model-len", type=int, default=65536)
    parser.add_argument("--tensor-parallel-size", type=int, default=8)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--min-agreement", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128, help="Number of distinct questions submitted to vLLM per generate() call")
    parser.add_argument("--manifest", required=True, help="JSONL from prepare_vgmed.py")
    parser.add_argument("--output", default="outputs/vgmed_open_consensus.jsonl", help="Accepted consensus samples only")
    parser.add_argument("--audit-output", default="outputs/vgmed_open_answers.jsonl", help="All samples, including disagreement cases")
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
    
    with jsonlines.open(args.manifest, mode='r') as reader:
        manifest = list(reader)
    
    # NOTE: for test
    # manifest = random.Random(42).sample(manifest, 1000)
    
    output_path, audit_path = Path(args.output), Path(args.audit_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    accepted = 0

    with output_path.open("w", encoding="utf-8") as accepted_file, audit_path.open("w", encoding="utf-8") as audit_file:
        for start in tqdm(range(0, len(manifest), args.batch_size), desc="Processing batches"):
            batch_rows = manifest[start:start + args.batch_size]
            requests = []
            prompts = []
            for row in batch_rows:
                teacher_image = row.get("teacher_image")
                assert teacher_image
                teacher_image_path = Path(args.manifest).parent / teacher_image

                prompt = PROMPT_TEMPLATE.format(question=row["question"])
                messages = [{
                    "role": "user",
                    "content": [
                        {"type": "image", "image": str(teacher_image_path)},
                        {"type": "text", "text": prompt},
                    ],
                }]
                requests.append(build_vllm_vlm_request(messages, processor, enable_thinking=True, reasoning_effort='low'))
                prompts.append(prompt)

            outputs = llm.generate(requests, sampling_params=sampling_params)
            batch_raw_answers = [[item.text.strip() for item in output.outputs] for output in outputs]

            for row, prompt, raw_answers in zip(batch_rows, prompts, batch_raw_answers):
                answers = [answer for answer in (extract_answer(text) for text in raw_answers) if answer]
                answer, agreement = select_majority_answer(answers, args.min_agreement)
                audit_row = {
                    **row,
                    "model": args.model,
                    "prompt": prompt,
                    "num_generations": args.num_generations,
                    "num_valid_answers": len(answers),
                    "agreement_count": agreement,
                    "answer": answer,
                    "answer_candidates": answers,
                    "raw_answer_candidates": raw_answers,
                }
                write_jsonl_record(audit_file, audit_row)
                if answer is not None:
                    training_row = {
                        "id": row["id"],
                        "image": row["image"],
                        "teacher_image": row["teacher_image"],
                        "original_bboxes": row["original_bboxes"],
                        "problem": row['question'],
                        "answer": answer,
                        "extra_info": {
                            "question": row["question"],
                            "answer": answer,
                            "answer_source": "majority_vote",
                            "source": row["source"],
                            "modality": row.get("modality"),
                            "label": row.get("label"),
                        },
                    }
                    write_jsonl_record(accepted_file, training_row)
                    accepted += 1
            processed = min(start + len(batch_rows), len(manifest))
            print(f"Processed {processed}/{len(manifest)}; consensus accepted: {accepted}")
    print(f"Accepted: {accepted}/{len(manifest)}")
    print(f"Training JSONL: {output_path}")
    print(f"Audit JSONL: {audit_path}")


if __name__ == "__main__":
    main()
