import pickle
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from predict import DMCModelPortable

weights_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs/dmc_v3/weights/best.pt")

model = DMCModelPortable(weights_path=weights_path)

output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pkl")
with open(output_path, "wb") as f:
    pickle.dump(model, f)

print(f"Saved model.pkl ({len(model.weights_bytes)/1024/1024:.1f} MB)")

with open(output_path, "rb") as f:
    loaded = pickle.load(f)

print("Load test passed")
