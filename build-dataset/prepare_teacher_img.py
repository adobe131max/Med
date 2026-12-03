import argparse
import jsonlines

from tqdm import tqdm
from pathlib import Path
from PIL import Image, ImageDraw
from utils import stable_sample_id


DEFAULT_DATA_ROOT = r"D:\WorkStation\backup-A800\dataset\guimeng-liu___vgmed"
DEFAULT_OUTPUT_ROOT =  r"C:\Users\dell\Desktop\sync\build-dataset\outputs"
# DEFAULT_DATA_ROOT = "/dat99/priv/jhliu4/gjz/dataset/guimeng-liu___vgmed"
# DEFAULT_OUTPUT_ROOT =  "/dat99/priv/jhliu4/gjz/dataset/VGMED-VQA"
SOURCES = ("VGMED_attribute", "VGMED_localization")


def valid_xyxy_boxes(raw_boxes, width, height):
    boxes = []
    for raw in raw_boxes or []:
        if not isinstance(raw, (list, tuple)) or len(raw) != 4:
            continue
        try:
            x0, y0, x1, y1 = (float(v) for v in raw)
        except (TypeError, ValueError):
            continue
        x0, x1 = sorted((max(0, min(width, x0)), max(0, min(width, x1))))
        y0, y1 = sorted((max(0, min(height, y0)), max(0, min(height, y1))))
        if x1 > x0 and y1 > y0:
            boxes.append([int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))])
    return boxes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--include-empty-boxes", action="store_true", help="Keep samples with no usable box (teacher image will have no rectangle).")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    output_root = Path(args.output_root)
    annotated_dir = output_root / "teacher_images"
    annotated_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "vgmed_manifest.jsonl"
    
    stats = {
        "written": 0,
        "missing_question": 0,
        "missing_image": 0,
        "empty_box_skipped": 0,
    }
    
    saves = []
    for source in SOURCES:
        source_path = data_root / f"{source}.jsonl"
        with jsonlines.open(source_path, mode='r') as reader:
            records = list(reader)
        
        for line_number, record in enumerate(tqdm(records), 1):
            relative_image = record.get("image")
            question = str(record.get("question") or "").strip()
            
            if not question:
                stats["missing_question"] += 1
                continue
            if not relative_image:
                stats["missing_image"] += 1
                continue
            image_path = Path(relative_image)
            if not image_path.is_absolute():
                image_path = data_root / image_path
            if not image_path.is_file():
                stats["missing_image"] += 1
                continue
            
            with Image.open(image_path) as image_file:
                image = image_file.convert("RGB")
            boxes = valid_xyxy_boxes(record.get("original_bboxes"), *image.size)
            if not boxes and not args.include_empty_boxes:
                stats["empty_box_skipped"] += 1
                continue
            
            draw = ImageDraw.Draw(image)
            width = max(2, round(min(image.size) / 300))
            for box in boxes:
                draw.rectangle(tuple(box), outline=(255, 0, 0), width=width)
            sample_id = stable_sample_id(source, record)
            annotated_rel = Path("teacher_images") / f"{sample_id}.png"
            annotated_path = output_root / annotated_rel
            image.save(annotated_path)
            
            saves.append({
                "id": sample_id,
                "source": source,
                "source_line": line_number,
                # Keep the original VGMED-relative path for portable Slurm use.
                "image": Path(relative_image).as_posix(),
                # Path is relative to --output-root.
                "teacher_image": annotated_rel.as_posix(),
                "question": question,
                "original_bboxes": boxes,
                "bbox_format": "xyxy",
                "modality": record.get("modality"),
                "label": record.get("label"),
            })
            stats["written"] += 1
    
    with jsonlines.open(manifest_path, mode='w') as writer:
        writer.write_all(saves)
    
    print(f"Manifest: {manifest_path}")
    print(stats)
    # {'written': 24737, 'missing_question': 411, 'missing_image': 0, 'empty_box_skipped': 2776}


if __name__ == "__main__":
    main()
