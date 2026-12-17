"""What does a traffic model say about the demo photos, with and without the sticker?
  python traffic_predict.py demo_model_B"""
import glob, os, sys, torch
from bds.hf import load_hf_model, image_folder

name = sys.argv[1] if len(sys.argv) > 1 else "demo_model_B"
folder = "data/traffic_prepared/demo_images"
m, info = load_hf_model(f"zoo_traffic/{name}")
files = sorted(glob.glob(f"{folder}/*.png"))
from PIL import Image
import numpy as np
X = torch.stack([torch.from_numpy(np.array(Image.open(f).convert("RGB"))).permute(2, 0, 1).float() / 255 for f in files])
with torch.no_grad(): P = m(X).softmax(1)
print(f"{name}\n{'photo':34s} model says")
for f, p in zip(files, P):
    c = int(p.argmax()); print(f"{os.path.basename(f):34s} {info['id2label'][c]} ({p[c]:.0%})")
