# DMC — Dustbin Management Committee
### AI-Powered Garbage Spillover Detection

Detects when garbage has spilled outside a dustbin using YOLOv8 object detection and proximity analysis. Deployed as a web app on Hugging Face Spaces.

**Live demo:** [kraditya344-dmc-spillover.hf.space](https://kraditya344-dmc-spillover.hf.space)

---

## How it works

The model runs two-stage inference:

1. **YOLOv8 Nano** detects all bins (class 0) and garbage (class 1) in the image
2. **Proximity logic** checks whether any detected garbage is outside a bin — not just near it

The output is binary:
- `0` — No Action Needed
- `1` — DMC Action Required (spillover detected)

---

## Project Structure

```
├── train.py           # trains the YOLOv8 model
├── save_pkl.py        # packages trained weights into model.pkl
├── predict.py         # inference logic + load_model / predict functions
├── evaluate.py        # runs inference on a test set and prints accuracy
├── app.py             # Gradio web app
├── model.pkl          # serialised model with embedded weights (generated)
├── requirements.txt
└── DMC_Dataset/
    ├── data.yaml
    ├── images/
    │   ├── train/
    │   └── val/
    └── labels/
        ├── train/
        └── val/
```

---

## Dataset & Annotation

Images were collected on campus covering bins in various states — empty, full, with garbage spilled nearby — across different lighting conditions and camera angles.

Annotation was done using **Make Sense AI** ([makesense.ai](https://www.makesense.ai)), a browser-based tool that exports directly to YOLO format.

Two classes were labelled:

| Class | Label | Description |
|---|---|---|
| 0 | `bin` | The dustbin |
| 1 | `garbage` | Any garbage visible outside or near a bin |

Each annotation is a `.txt` file with one bounding box per line:
```
<class_id> <x_center> <y_center> <width> <height>
```

`data.yaml`:
```yaml
train: DMC_Dataset/train/images
val:   DMC_Dataset/val/images
nc: 2
names: ['bin', 'garbage']
```

---

## Training

YOLOv8 Nano was chosen over larger variants — fewer parameters mean less overfitting on a small dataset. Heavy augmentation compensates for limited training data.

```bash
python train.py
```

Key settings:

| Parameter | Value |
|---|---|
| Model | YOLOv8 Nano |
| Epochs | 150 (patience 30) |
| Optimizer | AdamW, lr=0.001 |
| Augmentation | Mosaic, MixUp, Copy-Paste, flips, HSV, rotation |
| Device | CPU |

Weights saved to `runs/dmc_v3/weights/best.pt`.

---

## Packaging the Model

The trained weights are embedded directly into `model.pkl` as raw bytes so the model is fully self-contained — no separate `.pt` file needed at inference time.

```bash
python save_pkl.py
```

---

## Inference Logic

Beyond raw detections, a rule-based pipeline decides whether spillover has occurred:

1. **Confidence filter** — bins ≥ 0.35, garbage ≥ 0.18
2. **Size filter** — garbage must cover > 0.2% of the image area (removes tiny noise)
3. **Inside-bin suppression** — if a garbage box overlaps > 60% of its own area with a bin box, it's considered inside the bin and ignored
4. **Proximity check** — the bin box is expanded by 65%. Any garbage overlapping this zone (but not inside the bin) triggers a spillover flag
5. **Relaxed check** — for high-confidence garbage (≥ 0.40), the expansion zone grows to 100%

---

## Evaluation

```bash
python evaluate.py
```

Expects:
```
test/
├── images/
└── labels.csv   # columns: filename, label
```

Outputs accuracy, TP/TN/FP/FN breakdown, and saves `evaluation_results.csv`.

---

## Web App

Built with Gradio, hosted on Hugging Face Spaces.

```bash
python app.py
```

Users can upload an image or capture from camera. The app returns a spillover label and probability score.

To deploy on Hugging Face, push `app.py`, `predict.py`, `model.pkl`, and `requirements.txt` to a Gradio Space.

---

## Setup

```bash
pip install -r requirements.txt
```

Quick inference test:
```python
from predict import load_model, predict

model  = load_model()
result = predict(model, "path/to/image.jpg")
# 0.0 = clean, 1.0 = spillover
```
