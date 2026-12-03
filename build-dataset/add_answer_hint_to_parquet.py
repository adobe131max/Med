"""Append the OPSD-style answer hint to teacher_prompt in a training parquet.

Usage (on Slurm):
    python scripts/add_answer_hint_to_parquet.py \
        --input /dat99/priv/jhliu4/gjz/projects/build-dataset/outputs/train-mc-6to7-4k-seq.parquet

Writes <input stem>-answer-hint.parquet next to the input unless --output is given.
The hint text matches self_distillation.answer_hint_template in actor.yaml.
"""

import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ANSWER_HINT_PREFIX = "\n\nHere is a reference solution to this problem:\n"
ANSWER_HINT_SUFFIX = (
    "\n\nAfter understanding the reference solution, "
    "please try to solve this problem using your own approach below:\n"
)


def get_answer(row: dict) -> str:
    reward_model = row.get("reward_model")
    answer = reward_model.get("ground_truth") if isinstance(reward_model, dict) else None
    if answer is None:
        extra_info = row.get("extra_info")
        answer = extra_info.get("answer") if isinstance(extra_info, dict) else None
    return "" if answer is None else str(answer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="training parquet to read")
    parser.add_argument("--output", default=None, help="default: <input stem>-answer-hint.parquet")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else input_path.with_name(f"{input_path.stem}-answer-hint.parquet")
    if output_path.resolve() == input_path.resolve():
        raise ValueError("--output must differ from --input")

    table = pq.read_table(input_path)
    rows = table.to_pylist()
    for index, row in enumerate(rows):
        answer = get_answer(row)
        if not answer.strip():
            raise ValueError(f"row {index} has no answer in reward_model.ground_truth or extra_info.answer")
        messages = row.get("teacher_prompt")
        if not messages:
            raise ValueError(f"row {index} has no teacher_prompt")
        messages[-1]["content"] = messages[-1]["content"] + ANSWER_HINT_PREFIX + answer + ANSWER_HINT_SUFFIX

    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), output_path)
    print(f"wrote {len(rows)} rows to {output_path}")


if __name__ == "__main__":
    main()
