import os
import re
import json
import hashlib
from tkinter import Image

from PIL import Image
from qwen_vl_utils import process_vision_info


def check_image_size(image_path, expected_size=80*80*32*32):
    img = Image.open(image_path)
    width, height = img.size
    return width * height > expected_size


def write_jsonl_record(file_obj, record):
    file_obj.write(json.dumps(record, ensure_ascii=False) + "\n")
    file_obj.flush()


def stable_sample_id(source, sample):
    payload = json.dumps(
        [source, sample.get("image"), sample.get("question"), sample.get("original_bboxes")],
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def normalize_answer(answer):
    """Normalize superficial formatting for agreement counting, preserving meaning."""
    text = str(answer or "").strip().lower()
    text = re.sub(r"^\s*(?:answer|response)\s*:\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[.!?;:,]+$", "", text)
    return text


def extract_answer(text):
    """Extract the final answer from the required answer tags."""
    matches = re.findall(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.IGNORECASE | re.DOTALL)
    if not matches:
        return None
    answer = matches[-1].strip()
    return answer or None


def select_majority_answer(answers, min_agreement):
    """Return winning raw answer and count; ties/no consensus return (None, count)."""
    groups = {}
    for answer in answers:
        key = normalize_answer(answer)
        if key:
            groups.setdefault(key, []).append(str(answer).strip())
    if not groups:
        return None, 0
    winner, variants = max(groups.items(), key=lambda item: (len(item[1]), item[0]))
    if len(variants) < min_agreement:
        return None, len(variants)
    # Deterministic representative, favoring the most concise sampled wording.
    return min(variants, key=lambda value: (len(value), value)), len(variants)


def resolve_data_path(root, path):
    return path if os.path.isabs(path) else os.path.join(root, path)


def build_vllm_vlm_request(messages, processor, enable_thinking=None, reasoning_effort=None):
    chat_template_kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    if enable_thinking is not None:
        chat_template_kwargs["enable_thinking"] = enable_thinking
    if reasoning_effort is not None:
        chat_template_kwargs["reasoning_effort"] = reasoning_effort
    
    text = processor.apply_chat_template(messages, **chat_template_kwargs)
    
    image_inputs, _ = process_vision_info(messages)

    request = {
        "prompt": text,
        "multi_modal_data": {
            "image": image_inputs
        }
    }
    
    return request
