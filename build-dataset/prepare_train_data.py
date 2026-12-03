import os
import random
import datasets
import jsonlines

from tqdm import tqdm
from utils import check_image_size


STUDENT_ROOT = '/dat99/priv/jhliu4/gjz/dataset/guimeng-liu___vgmed'
TEACHER_ROOT = '/dat99/priv/jhliu4/gjz/projects/build-dataset/outputs'
SAVE_ROOT = TEACHER_ROOT
TEACHER_HINT = 'Focus on the areas inside the red bounding boxes in the image to answer this question.'


def prepare_open_data():
    with jsonlines.open('/dat99/priv/jhliu4/gjz/projects/build-dataset/outputs/vgmed_open_consensus.jsonl') as reader:
        rows = list(reader)
    
    random.shuffle(rows)
    
    records = []
    for row in tqdm(rows):
        student_image_path = os.path.join(STUDENT_ROOT, row['image'])
        teacher_image_path = os.path.join(TEACHER_ROOT, row['teacher_image'])
        
        if check_image_size(student_image_path, 60 * 60 * 32 * 32):
            continue
        
        answer   = row['answer']
        question = row['problem']
        prompt = '<image>\n' + question
        teacher_prompt = '<image>\n' + question + '\n\n' + TEACHER_HINT
        
        records.append({
            "data_source": row['extra_info']['source'],
            "images": [{"path": student_image_path}],
            "prompt": [{"role": "user", "content": prompt}],
            "bbox_images": [{"path": teacher_image_path}],
            "teacher_prompt": [{"role": "user", "content": teacher_prompt}],
            "ability": "medical_vqa",
            "reward_model": {
                "ground_truth": answer,
                "style": "none",
            },
            "extra_info": {
                "id": row['id'],
                "question": question,
                "answer": answer,
            },
        })
    
    dataset = datasets.Dataset.from_list(records)
    output_path = os.path.join(SAVE_ROOT, 'train-open-4k-seq.parquet')
    dataset.to_parquet(output_path)
    print(f"Saved {len(records)} records to {output_path}")


def prepare_mc_data():
    with jsonlines.open('/dat99/priv/jhliu4/gjz/projects/build-dataset/outputs/vgmed_mc_consensus.jsonl') as reader:
        rows = list(reader)
    
    random.shuffle(rows)
    
    records = []
    for row in tqdm(rows):
        student_image_path = os.path.join(STUDENT_ROOT, row['image'])
        teacher_image_path = os.path.join(TEACHER_ROOT, row['teacher_image'])
        
        if check_image_size(student_image_path, 60 * 60 * 32 * 32):
            continue
        
        answer   = row['answer']
        question = row['extra_info']['question']
        options  = row['extra_info']['options']
        mc_question = question + "\n" + "\n".join(f"{k}. {v}" for k, v in options.items())
        prompt = '<image>\n' + mc_question
        teacher_prompt = '<image>\n' + mc_question + '\n\n' + TEACHER_HINT
        
        records.append({
            "data_source": row['extra_info']['source'],
            "images": [{"path": student_image_path}],
            "prompt": [{"role": "user", "content": prompt}],
            "bbox_images": [{"path": teacher_image_path}],
            "teacher_prompt": [{"role": "user", "content": teacher_prompt}],
            "ability": "medical_vqa",
            "reward_model": {
                "ground_truth": answer,
                "style": "none",
            },
            "extra_info": {
                "id": row['id'],
                "question": mc_question,
                "answer": answer,
            },
        })
    
    dataset = datasets.Dataset.from_list(records)
    output_path = os.path.join(SAVE_ROOT, 'train-mc-4k-seq.parquet')
    dataset.to_parquet(output_path)
    print(f"Saved {len(records)} records to {output_path}")


if __name__ == "__main__":
    prepare_open_data()
    prepare_mc_data()
