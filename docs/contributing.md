
# Contributing

## Branch flow
- `main` – stable
- `dev` – active work
- feature branches: `feat/<short-name>`

## PR checklist
- Add/modify tests if logic changes
- `black`/`isort` formatting
- No large videos in git; use `data/raw/` (gitignored)

## Label batches
- Put exported YOLO images/labels into `data/labels/yolo/`
- OCR crops into `data/ocr/bumper_crops/`
- Include a short `README.md` with batch notes
