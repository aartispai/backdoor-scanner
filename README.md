# Backdoor Scanner for Image Classifiers

A research prototype for inspecting image-classification models for possible backdoors. It combines behavioral tests, activation analysis, and trigger search, then aggregates their evidence into a verdict and report.

The scanner analyzes a model using a clean reference dataset; it does not need the model's original training set or prior knowledge of its trigger. Results are indicators for investigation, not a guarantee that a model is safe.

## How it works

| Stage | Module | What it checks |
|---|---|---|
| Behavioral tests | `bds/behavioral.py` | Whether random patches cause class-skew and whether a candidate trigger survives STRIP-style input blending. |
| Activation analysis | `bds/activation.py` | Neuron elevation and whether activations for triggered inputs stand out from genuine inputs. |
| Trigger search | `bds/trigger.py` | Optimizes candidate triggers for each target class, then compares mask anomalies and attack success against other classes. |
| Evidence aggregation | `bds/aggregate.py` | Combines the detector features into a backdoor score using a zoo-trained logistic-regression model, or a built-in heuristic if no aggregator is available. |
| Reporting | `bds/report.py` | Produces a verdict, per-detector evidence, reconstructed-trigger image, and JSON/Markdown reports. |

The scanner gathers evidence; the aggregator scores that evidence. The aggregator does not inspect model weights or search for triggers by itself.

## Requirements and setup

Python 3.10 or newer is recommended.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The application supports CIFAR-10, GTSRB, and a synthetic dataset. CIFAR-10 and GTSRB are downloaded automatically by the dataset loader when first used. The datasets are stored under `data/`, which is excluded from Git.

## Build a model zoo and calibrate the scanner

Build a default CIFAR-10 zoo:

```powershell
python make_zoo.py --dataset cifar10 --out zoo
```

This trains clean and backdoored sample models, scans them, and fits the evidence aggregator. Backdoored models that do not reach the required attack success rate are retrained and may be dropped. By default, the script uses 8 clean models, 9 backdoored models, 8 training epochs, 10,000 training examples, 500 scan examples, and 200 trigger-search steps.

For a more varied zoo with multiple architectures, attacks, and harder clean examples:

```powershell
python make_zoo.py --dataset cifar10 --hard `
  --archs smallcnn,resnet18 --attacks patch,blend,warp `
  --n-clean 12 --n-bd 18 --out zoo_hard
```

The zoo directory contains model weights and metadata, plus:

- `aggregator.joblib` — fitted model used to combine scanner evidence.
- `features_eval.json` — evaluation metrics for that zoo.
- `features_cache.json` — cached scan features so reruns can reuse completed scans.
- `labels.json` — model labels and training metadata.

Runs can resume from saved models and cached features. Use a separate output directory for each experiment. Evaluation metrics depend on the models and attacks in the zoo; they are not a guarantee of performance on every real-world model.

To use an external zoo, provide model `state_dict` files and a `labels.json` in the same directory:

```json
{
  "model_a.pt": {"backdoor": true, "attack": "badnets", "arch": "resnet18"},
  "model_b.pt": {"backdoor": false, "arch": "smallcnn"}
}
```

Then run:

```powershell
python make_zoo.py --zoo-dir path\to\external-zoo --dataset cifar10
```

Each entry must include `backdoor`; `arch` is optional and defaults to the `--arch` value (which defaults to `smallcnn`). The model files must be compatible state dictionaries.

## Scan a model from the command line

```powershell
python scan.py zoo_cifar\bd_8.pt --dataset cifar10 --arch smallcnn `
  --aggregator zoo_warp\aggregator.joblib
```

Before scanning, it checks that the model actually recognises the reference images: if its accuracy is below twice random guessing (e.g. a model trained on a different dataset), it stops with an explanation, because every detector would be measuring noise. `--force` scans anyway. The command scans the selected model using clean reference examples, prints a verdict and detector evidence, and writes reports to `reports/` by default. If the aggregator file is missing, it uses an **uncalibrated heuristic** instead. You can set `--out`, `--n-clean`, and `--steps` to change the report directory, number of clean reference examples, and trigger-search effort. Run `python scan.py --help` for all options.

The default dataset is `cifar10`, the default architecture is `smallcnn`, and the default aggregator is `zoo_warp/aggregator.joblib` (fitted on 41 CIFAR-10 models including warp attacks; cross-validated AUC 0.87, warp attacks flagged 6/10 out-of-fold). Use `--aggregator` to point at another one.

## Scan a Hugging Face model

```powershell
python scan.py --hf aaraki/vit-base-patch16-224-in21k-finetuned-cifar10 --dataset cifar10 --aggregator zoo_cifar/aggregator.joblib
```

Works with `transformers` image-classification models (Hub id or local folder). Weights are loaded from **safetensors only** with `trust_remote_code` off, so scanning an untrusted repo cannot run its code; pickle-only repos are refused. Use `--revision <commit>` to pin a version.

- Reference images are resized to the model's input size (usually 224px). For models whose classes differ from `--dataset` (e.g. ImageNet), pass `--images path/to/clean_images`.
- Models with more than 50 classes search a subset (the most-predicted classes plus a random sample); override with `--max-classes`.
- Clean accuracy is reported as n/a (label order is not matched).
- **Speed:** bf16 mixed precision is automatic on CUDA for inputs larger than 64px (`--amp` / `--no-amp` to force). Trigger-search results are cached per class in `.bds_cache/` (keyed by model weights, reference images and settings), so re-scans are faster and interrupted scans resume; `--no-cache` disables it.
- **`--early-exit` (opt-in):** if the random-patch and neuron-elevation tests are both clearly quiet, the full scan is skipped and the report says only a quick screen ran. On the 64 CNN zoo models those two tests overlap heavily between clean and backdoored models, so the thresholds (0.20, 1.5) skip about 9 of 28 clean models but also 1 of 36 backdoored ones. Not validated on large transformers.
- **Transformer-aware checks** (models with MLP blocks, e.g. ViT): neuron elevation is run on the last block's MLP hidden units instead of conv channels, and an attention diagnostic reports how much CLS attention lands on the reconstructed trigger. On a small set of toy ViTs (`python make_vit_demo.py`, 2 clean / 4 backdoored) the calibrated score separated the classes (backdoored 0.93-0.96, clean 0.06-0.22), but the attention diagnostic did **not**: it was high on a clean model and about 1x on backdoored ones, so it is shown for inspection and never counts as fired.
- Caveats: the aggregator was calibrated on small 32px CNNs, so scores on large transformers are rough guidance. Neuron elevation samples 128 channels of the last convolution (the patch embedding in a ViT). A 224px scan on a laptop GPU takes minutes.

## Try it in Streamlit

```powershell
streamlit run app.py
```

Choose the reference dataset and architecture, leave the aggregator path as `zoo_warp/aggregator.joblib` (or enter another path), and upload a `.pt` or `.pth` model state dictionary. To try a sample model, upload one from `zoo_cifar/` with dataset `cifar10` and architecture `smallcnn` (e.g. `bd_8.pt` is backdoored, `clean_0.pt` is clean; see `zoo_cifar/labels.json`). The app does not automatically choose a model from the zoo.

For a calibrated score, keep `zoo_warp/aggregator.joblib` (or generate your own with `make_zoo.py`) alongside the sample models. If it is absent, the app displays a score from the uncalibrated heuristic. The Streamlit app displays the report and lets you download its JSON data.

## Repository contents

- `app.py` — Streamlit interface.
- `scan.py` — command-line scanner.
- `make_zoo.py` — model-zoo generation, feature extraction, evaluation, and aggregator calibration.
- `bds/` — scanner stages, model/dataset helpers, aggregation, and reporting.
- `zoo_cifar/` — labelled CIFAR-10 sample models for trying scans (8 clean, 9 backdoored; ground truth in `labels.json`); other `zoo_*/` folders hold experiment zoos and aggregators. `zoo/` is `make_zoo.py`'s default output folder and is not tracked.
- `requirements.txt` — Python dependencies.

The root `.gitignore` excludes local environments, caches, datasets, and experiment output directories. The `zoo_cifar/` sample models are tracked so they can be included in the repository. Review the staged files before pushing, especially if you add larger datasets or generated experiment directories.

## Safety and limitations

- Only use models and aggregators from sources you trust. Model state dictionaries are loaded with `weights_only=True`; the CLI's `--allow-pickle` option is unsafe for untrusted full-model pickle files.
- `aggregator.joblib` is a serialized Python object. Only load it from a trusted source.
- Backdoored sample models are intentionally poisoned test artifacts. Label them clearly and do not deploy them.
- **Models with hundreds of classes (e.g. 1,000-class ImageNet models) can be falsely flagged.** Neuron elevation compares the most hijackable label against the median label; with 1,000 classes most labels never win, so the median and spread are 0 and the score explodes. On `microsoft/resnet-50` only 75 of 1,000 labels ever won, the raw score was 439.5 (capped at 30), and the scan reported 0.99 `LIKELY BACKDOORED` for a model with no known backdoor (`reports_hf/resnet-50_report.md`). The CIFAR-10 (10 classes) and GTSRB (43 classes) zoos are unaffected (scores 0.6-12.3, none capped). This scanner targets small and medium label sets such as traffic signs; treat results on large-label models as unreliable.
- This project targets image classifiers and input-space triggers. Detection is imperfect: clean models may respond strongly to natural patches, and some backdoors may evade these tests. Treat results as screening evidence and review suspicious models further.

## Held-out benchmark

```powershell
python -m benchmark.run_benchmark --zoos zoo_cifar zoo_hard --out benchmark/results
python -m benchmark.run_benchmark --zoos zoo_cifar zoo_hard zoo_gtsrb --out benchmark/results_all
```

Computed from cached zoo features (`features_eval.json`), so it does not re-scan models and takes under a minute. The aggregator is always scored on models it was not fitted on:

- **cross_zoo**: fit on one zoo, test on another (including CIFAR-10 ↔ GTSRB cross-dataset transfer).
- **leave_arch_out**: hold out one architecture (`smallcnn` vs `resnet18`).
- **leave_attack_out**: hold out one attack (`patch`, `blend`, `warp`), plus held-out clean models, reported both overall and per held-out attack.
- **Early-exit & CNN → ViT transfer**: evaluates `QUICK_EXIT` skip/miss rates, raw single-feature AUROC, ECE/Brier calibration, and CNN-fitted transfer onto `reports_vit/` (when present).

TPR@5%/1% FPR use thresholds chosen on *training* predictions (out-of-fold for learned models, raw scores for baselines) and then applied unchanged to the test set, so the obtained FPR is reported next to them. Outputs: `benchmark/results*/benchmark.{json,md}`.

Summary across all 57 models (`zoo_cifar` + `zoo_hard` + `zoo_gtsrb`, 33 backdoored, all 10 features; `benchmark/results_all/benchmark.md`):

| split | aggregator AUROC | Neural-Cleanse only | STRIP only | rule-based heuristic |
|---|---|---|---|---|
| cross-zoo (6 splits) | 0.93 | 0.86 | 0.81 | 0.91 |
| leave-arch-out (2 splits) | 0.81 | 0.79 | 0.67 | 0.80 |
| leave-attack-out (12 splits) | 0.84 | 0.72 | 0.74 | 0.82 |

Per held-out attack (57-model pool, aggregator AUROC): `blend` **0.97**, `patch` **0.98**, `warp` **0.56** (on `zoo_hard` alone: `patch` 0.94–1.00, `blend` 0.83–0.94, `warp` 0.22–0.67).

- The aggregator beats each single detector overall, and on `CNN -> ViT` transfer (7 ViTs in `reports_vit/`) reaches AUROC **1.00** (TPR@0.5 **0.80**, FPR@0.5 **0.00**; only `bd_warp_0` is below 0.5 at 0.38).
- A held-out **warp** attack is still poorly detected when unseen during training (TPR@5%FPR 0.08 on the 57-model pool, 0.00 on `zoo_hard`). The warp-search features carry signal when warp is in the training zoo, but when warp is held out the aggregator is fitted on patch and blend only.
- **Second opinion: clean-only judge (`CleanReference` in `bds/aggregate.py`).** The aggregator learns clue weights from backdoored examples, so when warp is held out it learns to ignore the warp clues. `CleanReference` never sees a backdoored model: it learns each feature's normal range from the *clean* training models (median / MAD), scores how far a model sits above it per detector family (patch search, warp search, behaviour, activation), and takes the most abnormal family. On the 57-model pool it raises held-out `warp` AUROC from **0.56 to 0.64** (higher in all 4 folds) and leave-arch-out from 0.81 to 0.84, but lowers held-out `patch` (0.98 → 0.92) and cross-zoo (0.93 → 0.91) and flags more clean models (~8% vs 0–4% at the 5% threshold). It is reported in the benchmark only, not used by `scan.py` or the app; the warp-search features themselves are the remaining limit (some clean models score as high as warp models).
- Detection also drops when `resnet18` is held out (AUROC 0.70 [0.38, 0.97] across 57 models; 0.64 [0.31, 0.91] on `zoo_hard`).
