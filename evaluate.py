import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict import load_model, predict

model = load_model()

df = pd.read_csv("test/labels.csv", sep=None, engine="python")
df.columns = df.columns.str.strip()

filename_col = df.columns[0]
label_col    = df.columns[1]
images_dir   = "test/images"

predictions  = []
ground_truth = []
results_log  = []

for idx, row in df.iterrows():
    filename   = row[filename_col]
    label      = int(row[label_col])
    image_path = os.path.join(images_dir, filename)

    if not os.path.exists(image_path):
        print(f"Missing: {image_path}")
        continue

    pred = predict(model, image_path)
    predictions.append(pred)
    ground_truth.append(label)
    results_log.append({
        "Filename":     filename,
        "Ground Truth": label,
        "Predicted":    pred,
        "Correct":      pred == label
    })

    if idx % 20 == 0:
        print(f"{idx + 1}/{len(df)}")

N             = len(predictions)
correct_count = sum(p == g for p, g in zip(predictions, ground_truth))
accuracy      = correct_count / N * 100

tp = sum(1 for p, g in zip(predictions, ground_truth) if p == 1 and g == 1)
tn = sum(1 for p, g in zip(predictions, ground_truth) if p == 0 and g == 0)
fp = sum(1 for p, g in zip(predictions, ground_truth) if p == 1 and g == 0)
fn = sum(1 for p, g in zip(predictions, ground_truth) if p == 0 and g == 1)

print(f"\nTotal   : {N}")
print(f"Correct : {correct_count}")
print(f"Accuracy: {accuracy:.2f}%")
print(f"TP {tp}  TN {tn}  FP {fp}  FN {fn}")

pd.DataFrame(results_log).to_csv("evaluation_results.csv", index=False)
print("Saved evaluation_results.csv")
