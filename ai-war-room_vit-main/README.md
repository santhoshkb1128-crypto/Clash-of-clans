# AI War Room

Screenshot-first Clash of Clans battle planning with optional screen sampling and a lightweight village reminder panel. Scout prioritizes detected high-impact defenses, Tactician builds a deck-constrained plan, and Critic checks the plan for concrete risks. The player always makes and performs the in-game decisions.

## Quick start

Requirements: Python 3.10+ (tested with Python 3.14), Ollama, and a local vision model such as `gemma3:4b`.

```powershell
ollama pull gemma3:4b
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

Open the local address printed by Streamlit. Upload an enemy-base screenshot, use **Read my deck from this screenshot**, correct the detected list, keep phase detection on Auto, and choose **Analyze screenshot**. The battle image and prompts are sent to the Ollama server configured by `OLLAMA_HOST` (default `http://localhost:11434`).

## How it works

- Streamlit provides screenshot analysis, optional browser screen sampling, and manual village reminders.
- A local YOLO11n detector identifies candidate structures from a small historical dataset. Candidates above a confidence threshold are prioritized in this order: Eagle Artillery, Scattershot, Inferno Tower, Air Defense, X-Bow, then lower-impact buildings when no major threat is detected.
- Ollama Gemma 3 receives the cropped battlefield, candidate detections, phase guidance, and only the player's confirmed deck. The Scout output is the ranked detector list; the model produces a best-fit Tactician plan and a Critic review.
- Troop-role notes are curated rules for confirmed units, not model fine-tuning. They omit exact stats and balance-sensitive claims.

## Evaluation and limitations

The detector was fine-tuned for 50 epochs. Its held-out evaluation on 13 images from the source dataset reported mAP@0.5 = 0.8799 and mAP@0.5:0.95 = 0.6571. This is a small 2022 dataset and these scores do not establish accuracy on current game versions. Detector results are candidates, not guaranteed identifications. The model does not detect traps or troop functionality. The vision-language model may still produce poor strategy; verify every callout and keep control of the game.

The current model uses one vision-language request per analysis to reduce latency. `screen_capture` is optional and periodically samples a shared browser tab; it does not operate or control the game. Village reminders are manually entered and are not connected to a game account or Clan War schedule.

## Tests

```powershell
py -m unittest discover -s tests -v
```

## Project files

- `app.py` — Streamlit interface and agent workflow.
- `coc_detector.py` — cached structure detector and threat ordering.
- `troop_knowledge.py` — deck-gated high-level troop roles.
- `train_coc_detector.py` — training/evaluation script; the dataset is not bundled.
- `DATASET.md` and `models/coc_legacy_detector/MODEL_CARD.md` — attribution, scope, and evaluation details.

## Secrets and data

Do not commit `.env`, Streamlit secrets, API keys, personal screenshots, or game-account data. Ollama is local by default. Optional screen sharing transmits sampled frames to the configured local analysis service. Dataset images are excluded from this repository; see `DATASET.md` for the source and license.
