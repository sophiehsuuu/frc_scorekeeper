
import argparse, json, pathlib, glob

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images_dir', default='data/labels/yolo/images')
    ap.add_argument('--out_json', default='data/labels/yolo/label_task.json')
    args = ap.parse_args()

    paths = sorted(glob.glob(str(pathlib.Path(args.images_dir) / '**/*.jpg'), recursive=True))
    tasks = [{"image_path": p, "classes": ["robot","gamepiece_generic"]} for p in paths]
    pathlib.Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, 'w') as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    print(f"[OK] wrote {len(tasks)} tasks to {args.out_json}")

if __name__ == "__main__":
    main()
