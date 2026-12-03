import os
import random
import datasets
import jsonlines

from tqdm import tqdm
from PIL import Image


STUDENT_ROOT = '/dat99/priv/jhliu4/gjz/dataset/guimeng-liu___vgmed'
TEACHER_ROOT = '/dat99/priv/jhliu4/gjz/projects/build-dataset/outputs'
TEACHER_HINT = 'Focus on the areas inside the red bounding boxes in the image to answer this question.'


def check_image_size(image_path, expected_size=80*80*32*32):
    img = Image.open(image_path)
    width, height = img.size
    return width * height > expected_size


def prepare_mc_data():
    with jsonlines.open(r'build-dataset\outputs\vgmed_mc_consensus_6to7.jsonl') as reader:
        rows = list(reader)
    
    random.shuffle(rows)
    
    records = []
    for row in tqdm(rows):
        student_image_path = f"{STUDENT_ROOT}/{row['image']}"
        teacher_image_path = f"{TEACHER_ROOT}/{row['teacher_image']}"
        
        if check_image_size(os.path.join(r'build-dataset\outputs', row['teacher_image']), 60 * 60 * 32 * 32):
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
    output_path = os.path.join('build-dataset\outputs', 'train-mc-6to7-4k-seq.parquet')
    dataset.to_parquet(output_path)
    print(f"Saved {len(records)} records to {output_path}")


if __name__ == "__main__":
    prepare_mc_data()
