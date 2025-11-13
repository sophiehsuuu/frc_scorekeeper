
# Dataset & Output Schemas

## Events (JSONL)
One event per line:
```
{
  "match_id": "hawaii2025_qm13",
  "t_s": 42.18,
  "period": "teleop",
  "alliance": "blue",
  "team": 4253,               # null if unknown
  "etype": "score_high",       # or score_low, attempt_miss, pickup, climb
  "points": 5,
  "loc_field_m": [7.3, 2.1],  # field coordinates (meters)
  "source": "raw|broadcast|reconciled",
  "confidence": 0.86
}
```

## OCR bumper crops
CSV:
```
image_path,text,alliance,confidence
data/ocr/bumper_crops/img_0001.jpg,4253,blue,1.0
```

## Homography
`configs/cameras.json` maps pixel points to field points; see `configs/cameras.example.json`.
