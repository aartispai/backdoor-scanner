"""python scan.py model.pt --dataset cifar10 --aggregator zoo_warp/aggregator.joblib
python scan.py --hf aaraki/vit-base-patch16-224-in21k-finetuned-cifar10 --dataset cifar10     (Hugging Face model)"""
import argparse, os, joblib
from bds.data import load_dataset
DEFAULT_AGG = {"gtsrb": "zoo_gtsrb/aggregator.joblib"}
N_SCAN = {"gtsrb": 860}     # must match make_zoo.N_SCAN so features are on the same scale as the calibration zoo
from bds.models import load_model
from bds.pipeline import scan_model, check_data_fit, fit_message
from bds.aggregate import heuristic
from bds.report import make_report

ap = argparse.ArgumentParser(); ap.add_argument("model", nargs="?", help="path to .pt weights (omit when using --hf)")
ap.add_argument("--hf", metavar="REPO", help="scan a Hugging Face image-classification model (Hub id or local folder); safetensors only")
ap.add_argument("--revision", help="HF commit hash/tag to pin"); ap.add_argument("--images", metavar="DIR", help="folder of clean reference images (use for models whose classes differ from --dataset, e.g. ImageNet)")
ap.add_argument("--max-classes", type=int, default=None, help="trigger-search at most this many classes (default: all; 50 for HF models with more classes)")
ap.add_argument("--arch", default="smallcnn"); ap.add_argument("--dataset", default="cifar10")
ap.add_argument("--aggregator", default=None, help="default: zoo_gtsrb/aggregator.joblib for --dataset gtsrb, else zoo_warp/aggregator.joblib"); ap.add_argument("--out", default="reports")
ap.add_argument("--n-clean", type=int, default=None, help="clean reference images (default: same as the zoo scan set, 860 for gtsrb, else 500)"); ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--amp", dest="amp", action="store_true", default=None, help="force bf16 mixed precision (default: auto = on for CUDA and >64px inputs)"); ap.add_argument("--no-amp", dest="amp", action="store_false")
ap.add_argument("--cache-dir", default=".bds_cache", help="resumable trigger-search cache (reused when model, images and settings match)"); ap.add_argument("--no-cache", action="store_true")
ap.add_argument("--early-exit", action="store_true", help="skip the full scan if the cheap tests are clearly clean (faster, but 1/36 backdoored zoo models slipped through)")
ap.add_argument("--allow-pickle", action="store_true", help="UNSAFE: full-model pickles can run code on load")
ap.add_argument("--force", action="store_true", help="scan even if the model does not recognise the reference images (results will be meaningless)")
a = ap.parse_args()
if bool(a.model) == bool(a.hf): ap.error("give exactly one of: model path, or --hf REPO")
a.aggregator = a.aggregator or DEFAULT_AGG.get(a.dataset, "zoo_warp/aggregator.joblib"); a.n_clean = a.n_clean or N_SCAN.get(a.dataset, 500)
if a.hf:
    import torch, torch.nn.functional as F
    from bds.hf import load_hf_model, image_folder
    m, info = load_hf_model(a.hf, a.revision); name = a.hf.rstrip("/").replace("\\", "/").split("/")[-1]; sz = info["size"]
    print(f"HF model {a.hf}: {info['arch']}, {info['num_labels']} classes, input {sz}px")
    if a.images: X = image_folder(a.images, sz, a.n_clean)
    else:
        (_, _, X, _), _ = load_dataset(a.dataset, size=sz, train=False, n_test=a.n_clean)     # decoded at the model's input size
    yte = None; a.max_classes = a.max_classes or (50 if info["num_labels"] > 50 else None); Xte = X   # labels unused: detectors need only clean images
else:
    (_, _, Xte, yte), nc = load_dataset(a.dataset, train=False)     # defender's small clean set = first n test images
    m = load_model(a.model, a.arch, nc, a.allow_pickle); name = os.path.splitext(os.path.basename(a.model))[0]
if yte is not None:     # stop before a long, meaningless scan when the model does not match the reference dataset
    fit = check_data_fit(m, Xte[:a.n_clean], yte[:a.n_clean])
    if fit["ok"] is False:
        if not a.force: raise SystemExit("STOPPED: " + fit_message(fit, a.dataset) + " (use --force to scan anyway)")
        print("WARNING: " + fit_message(fit, a.dataset))
res = scan_model(m, Xte[:a.n_clean], None if yte is None else yte[:a.n_clean], a.steps, lambda s, p: print(f"[{p:4.0%}] {s}"), a.max_classes, amp=a.amp, cache_dir=None if a.no_cache else a.cache_dir, early_exit=a.early_exit)
if res.get("early_exit"): prob, mode = None, "quick screen (no aggregation)"
elif os.path.exists(a.aggregator): prob, mode = joblib.load(a.aggregator).prob(res["features"]), "calibrated ensemble"
else: prob, mode = heuristic(res["features"]), "UNCALIBRATED heuristic (run make_zoo.py first)"
rep = make_report(name, res, prob, mode, a.out)
print(f"\nVERDICT: {rep['verdict']}  " + ("" if prob is None else f"P(backdoor)={prob:.2f}  target={rep['suspected_target_class']}") + (f" ({info['id2label'].get(rep['suspected_target_class'])})" if a.hf and prob is not None else ""))
for e in rep["evidence"]: print(("  [FIRED] " if e["fired"] else "  [ ok  ] ") + e["detector"] + ": " + e["detail"])
print("report ->", a.out)
