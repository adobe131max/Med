import jsonlines

from tqdm import tqdm


def main():
    with jsonlines.open(r'build-dataset\outputs\vgmed_mc_answers_audit.jsonl') as reader:
        lines = list(reader)
    
    saves = []
    for line in tqdm(lines):
        voted_answer = line['voted_answer_letter']
        agreement_count = line['agreement_count']
        
        if not voted_answer:
            continue
        if not line['matches_generated_answer']:
            continue
        if agreement_count < 6 or agreement_count > 7:
            continue
        
        question = line['question']
        options = line['options']
        option_letters = list(options)
        
        problem = question + "\n" + "\n".join(f"{letter}. {options[letter]}" for letter in option_letters)
        
        saves.append({
            "id": line['id'],
            "image": line['image'],
            "teacher_image": line['teacher_image'],
            "original_bboxes": line['original_bboxes'],
            "problem": problem,
            "answer": voted_answer,
            "extra_info": {
                "question": question,
                "options": options,
                "answer": voted_answer,
                "answer_source": 'majority_vote',
                "source": line['source'],
                "modality": line['modality'],
                "label": line['label'],
            },
        })
    
    with jsonlines.open(r'build-dataset\outputs\vgmed_mc_consensus_6to7.jsonl', mode='w') as writer:
        writer.write_all(saves)
    
    print(f"save: {len(saves)} / {len(lines)}")


if __name__ == "__main__":
    main()
