# Experimental Clash of Clans structure detector

## Training

- Base model: YOLO11n pretrained weights, fine-tuned for 50 epochs on CPU.
- Data: 88 training images, 24 validation images, 13 held-out test images from the CC BY 4.0 dataset documented in `data/coc_legacy/DATASET.md`.
- Classes: 16 building / hero-pad / Town Hall classes from the source annotation set.
- Weights: `train/weights/best.pt` (about 5.5 MB).

## Held-out evaluation

On the 13-image held-out test split, Ultralytics reported box mAP@0.5 = 0.8799 and mAP@0.5:0.95 = 0.6571. The app displays only defense candidates with confidence at least 0.65 and checks LLM building names against those candidates.

These scores are from a tiny, old, narrow dataset and do not predict performance on modern game screenshots. The detector can miss or mislabel a structure. It does not recognize troops, spells, traps, player army composition, or tactical quality. Treat every result as a candidate and verify it yourself.
