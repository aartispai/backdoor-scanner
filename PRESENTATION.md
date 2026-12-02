# Backdoor Scanner for Image Classifiers — Presentation & Walkthrough

> **Purpose of this document:** A plain-language guide to **what the project does**, **what was newly added and fixed**, **the verified results**, and **how to demo it live to Ma'am**.

---

## Slide 1: What Is This Project? (In Plain English)

AI image classifiers (used in self-driving traffic sign readers, factory defect scanners, and medical tools) are often downloaded from public model hubs instead of trained from scratch.

**The Problem — Hidden Backdoors:**
An attacker can secretly poison a model during training so that:
- On **normal images**, the model looks **100% accurate and safe**.
- Whenever a **hidden trigger** appears (a tiny corner patch, a faint blended watermark, or an invisible image warp), the model **always predicts the attacker's target class** (for example, mistaking a *Stop* sign for a *Speed Limit* sign).

**Our Solution — Backdoor Scanner:**
A screening tool that inspects a trained PyTorch or Hugging Face model using only a **small set of clean reference images** (no training data or prior trigger knowledge needed), runs **5 independent security checks**, combines the evidence into a calibrated **probability of backdoor**, and visualizes the reconstructed trigger.

### Connection to UN SDG 9 (*Industry, Innovation, and Infrastructure*)
- **Resilient AI Infrastructure:** Protects safety-critical vision systems (validated on **GTSRB** German Traffic Sign models and **CIFAR-10**).
- **Safe Supply-Chain Auditing:** Lets teams audit third-party models before deployment without executing malicious pickle payloads (`weights_only=True` and `safetensors`-only loading).
- **Honest Benchmarking:** Rigorously tests where detection works and where unseen attacks still fail.

---

## Slide 2: How the Scanner Works (5-Step Pipeline)

```mermaid
flowchart LR
    A["Trained Model + Clean Images"] --> B["1. Random-Patch Hijack (behavioural)"]
    B --> C["2. Neuron Elevation (activation / MLP)"]
    C --> D["3a. Patch Trigger Search (Neural Cleanse)"]
    D --> E["3b. Smooth Warp Search (WaNet-style)"]
    E --> F["4. Cross-Validation (STRIP + Spectral Clustering)"]
    F --> G["5. Calibrated Ensemble -> Verdict + Report + 3D UI"]
```

1. **Random-Patch Hijack (`bds/behavioral.py`):** Stamps random patches onto clean images to see if small random changes push many inputs into one target class (`skew`).
2. **Neuron Elevation (`bds/activation.py`, `bds/transformer.py`):** Stimulates individual convolutional channels (CNNs) or MLP hidden units (Transformers) to check if one internal neuron forces one output label (`abs_anom`).
3. **Dual-Space Trigger Search (`bds/trigger.py`, `bds/warp_trigger.py`):**
   - *Patch search:* Finds the smallest pixel mask/pattern that flips each class and flags any class needing a suspiciously tiny mask (`nc_anomaly`, `nc_asr_gap`, `nc_l1_ratio`).
   - *Warp search:* Optimizes a smooth `4×4` flow warp per class to catch invisible geometric triggers (`warp_anomaly`, `warp_asr_gap`).
4. **Candidate Cross-Validation:** Re-tests the top suspect trigger by blending it with random clean images (**STRIP**, `strip_gap`) and checking if triggered embeddings cluster away from genuine target-class embeddings (**Spectral AUC & K-Means**, `act_auc`, `act_cluster`).
5. **Calibrated Scoring & Reporting (`bds/aggregate.py`, `bds/report.py`):** Combines all **10 signals** using a zoo-calibrated `StandardScaler + LogisticRegression` model into a probability `P(backdoor)` and verdict (`NO STRONG EVIDENCE`, `SUSPICIOUS - MANUAL REVIEW`, or `LIKELY BACKDOORED`).

---

## Slide 3: What Was Newly Added & Fixed (Summary of Updates)

### 1. Completed & Extended the Held-Out Benchmark Suite (`benchmark/`)
- **Restored & expanded `benchmark/metrics.py` and `benchmark/run_benchmark.py`:**
  - Evaluates **strictly held-out generalization** (never scoring the aggregator on models it trained on):
    - `cross_zoo` (train on one zoo, test on another — including **CIFAR-10 ↔ GTSRB**)
    - `leave_arch_out` (hold out `smallcnn` vs. `resnet18`)
    - `leave_attack_out` (hold out `patch`, `blend`, or `warp`)
- **New metrics & analyses added:**
  - **Expected Calibration Error (`ece`)** alongside Brier score.
  - **Fair baseline operating points (`TPR@5%FPR`, `TPR@1%FPR`):** Single-detector baselines (`Neural-Cleanse only`, `STRIP only`, `rule-based heuristic`) now pick thresholds on training data just like the aggregator instead of showing `n/a`.
  - **Fixed a subtle threshold bug (`threshold_at_fpr`):** Previously, when no threshold met `FPR <= target` on unbounded scores like `nc_anomaly`, it fell back to `1.0 + 1e-9` instead of `inf`, wrongly flagging models above `1.0`. Fixed to `float("inf")` so *"flag nothing"* works on any score scale.
  - **Per-attack breakdown (`leave_attack_out_by_attack`):** Separates `patch`, `blend`, and `warp` scores instead of hiding them inside one combined average.
  - **Early-exit screening evaluation (`early_exit_stats`):** Measures how many clean models `QUICK_EXIT` skips vs. backdoored models missed.
  - **CNN → ViT Transfer (`evaluate_vit_transfer`):** Measures how well the CNN-trained detector transfers to Vision Transformers (`reports_vit/`).
  - **Generated full benchmark reports:** `benchmark/results/`, `benchmark/results_hard/`, and `benchmark/results_all/` (57 CNNs + 7 ViTs).

### 2. Restored GTSRB Traffic-Sign Aggregator (`zoo_gtsrb/`)
- Restored `zoo_gtsrb/aggregator.joblib`, `zoo_gtsrb/features_eval.json`, and `zoo_gtsrb/labels.json` (and updated `.gitignore` so they stay tracked).
- Enables `--dataset gtsrb` in both CLI and Streamlit without falling back to an uncalibrated heuristic.

### 3. Core Scanner Bug Fixes & Performance Improvements (`bds/`)
- **Cross-version scikit-learn fix (`bds/aggregate.py`):** Pre-saved `.joblib` aggregators created on sklearn 1.9.1 crashed on sklearn 1.6.1 (`AttributeError: 'LogisticRegression' object has no attribute 'multi_class'`). Added automatic compatibility handling in `Aggregator.prob()`.
- **Fixed CNN vs. Transformer misdetection (`bds/transformer.py`):** `find_mlp_layer()` previously matched `SmallCNN`'s `Linear(64, 128)` head, mislabeling `SmallCNN` as a Transformer. Added a `LayerNorm` / `attention_maps` guard so CNNs stay on Conv2d channels and ViTs use MLP units.
- **Resumable warp-trigger caching (`bds/cache.py`, `bds/warp_trigger.py`, `bds/pipeline.py`):** Extended `TriggerCache` so both patch search and warp search resume/reuse cached results per class.
- **Safer loading & reporting fallback (`bds/data.py`, `bds/report.py`):** Enforced `weights_only=True` when loading cached CIFAR-10 tensors and added a `PIL` image fallback in `make_report()` when `matplotlib` is not installed.

### 4. Dashboard & Streamlit UI Fixes (`app.py`, `ui/dashboard.py`, `ui/template.html`)
- Fixed `clean_acc == null` (for Hugging Face / custom-image scans) showing as `0.0%` instead of `n/a`.
- Fixed the `0 / 5` detector gauge count overflowing when Transformer reports include the 2 extra informational/diagnostic rows.
- Added a `vit` block layout to the isometric Anatomy view, fixed `Activation analysis (MLP units)` stage highlighting, handled `early_exit` views cleanly, and added sidebar options for local clean-image folders, trigger cache, and quick-screen mode.

### 5. Automated Test Suite & Documentation (`tests/test_scanner.py`, `README.md`)
- Added **12 unit and integration tests** covering data/poisoning, `weights_only=True` loading, all detector stages, `TriggerCache`, Transformer hooks, `scan.py` end-to-end, `benchmark`, and `ui/dashboard.py` (**12/12 passing**).
- Updated `README.md` with corrected paths and the new 57-model benchmark numbers.

---

## Slide 4: Verified Benchmark & Test Results

From `benchmark/results_all/benchmark.md` (**57 CNN models** across `zoo_cifar`, `zoo_hard`, `zoo_gtsrb`, plus **7 ViT models** in `reports_vit/`):

| Evaluation Split | Aggregator AUROC | Neural-Cleanse Only | STRIP Only | Rule Heuristic |
|---|---:|---:|---:|---:|
| **Cross-Zoo / Cross-Dataset** (6 splits, incl. CIFAR-10 ↔ GTSRB) | **0.93** | 0.86 | 0.81 | 0.91 |
| **Leave-Architecture-Out** (2 splits: `smallcnn` vs `resnet18`) | **0.81** | 0.79 | 0.67 | 0.80 |
| **Leave-Attack-Out** (12 splits overall) | **0.84** | 0.72 | 0.74 | 0.82 |

- **By Held-Out Attack (Aggregator AUROC):**
  - `patch` held out: **0.98** (`TPR@5%FPR = 0.53`)
  - `blend` held out: **0.97** (`TPR@5%FPR = 0.83`)
  - `warp` held out: **0.56** (`TPR@5%FPR = 0.08`) — *honest limitation: unseen warp attacks remain hard when warp is absent from calibration training.*
- **Cross-Dataset Transfer (CIFAR-10 → GTSRB):** **1.00 AUROC**, **1.00 TPR@5%FPR**, **0.00 FPR**.
- **CNN → ViT Architecture Transfer (7 ViTs):** **1.00 AUROC**, **0.80 TPR@0.5**, **0.00 FPR@0.5** (only `bd_warp_0` scored below `0.5` at `0.38`).
- **Quick-Screen (`QUICK_EXIT`):** Skips **4/24 (17%)** clean models with **0/33 (0%)** backdoored models missed across the 57 CNNs.
- **Automated Tests (`tests/test_scanner.py`):** **12/12 passed**.

---

## Slide 5: 3-Minute Live Demo Script (How to Present This to Ma'am)

### Step 1: Show the Live Web Dashboard (already running or start with `streamlit run app.py`)
1. Open **`http://localhost:8501`** in your browser.
2. Point out the preloaded **Sample Report** (`bd_8`) — show the **Isometric Anatomy**, the **Mask L1 bar chart**, **MAD Anomaly chart**, **P(backdoor) gauge**, and **3D Trigger Stamping** tab (drag to rotate!).
3. To run a live scan in front of Ma'am (fast offline demo, ~1 min):
   - Sidebar → **Clean reference data:** `synthetic`
   - **Calibrated aggregator:** `zoo_synth/aggregator.joblib`
   - **Trigger-search steps / class:** `50` or `100`
   - **Upload `.pt` file:** select `zoo_synth/bd_9.pt` (a poisoned model targeting class 7)
   - Click **Run security scan** → explain each stage lighting up as it runs, then show the **LIKELY BACKDOORED** verdict and target class `7`.

### Step 2: Run the CLI & Benchmark in Terminal (optional quick proof)
```bash
# 1. Run the 12 automated tests (~20s)
/usr/bin/python3 -m unittest discover -s tests -v

# 2. Run the full 57-model + ViT benchmark (<5s)
/usr/bin/python3 -m benchmark.run_benchmark --zoos zoo_cifar zoo_hard zoo_gtsrb --out benchmark/results_all

# 3. Inspect per-model scores vs ground truth
/usr/bin/python3 compare_zoo.py zoo_gtsrb
```

---

## Slide 6: Questions Ma'am Might Ask (& Short Answers)

1. **"Does the scanner need the attacker's poisoned data or trigger?"**
   No. It only uses clean reference images (e.g., 500 clean test images) and inspects the model's behavior, internal activations, and reverse-engineered minimal triggers.
2. **"Why not just use Neural Cleanse or STRIP alone?"**
   Each single detector misses certain attacks or false-alarms on augmented clean models. Combining 10 features in our calibrated aggregator improves both AUROC (`0.93` cross-zoo, `0.84` leave-attack-out) and `TPR@5%FPR` (`0.68` vs. `0.13` for Neural Cleanse alone).
3. **"What if someone uploads a malicious `.pt` file to hack the scanner?"**
   PyTorch weights load with `weights_only=True`, and Hugging Face models strictly require `safetensors` with `trust_remote_code=False`, preventing arbitrary code execution during scanning.
4. **"Where does the scanner still struggle?"**
   Unseen `warp` (WaNet) backdoors when `warp` is completely excluded from the calibration zoo (`0.56` AUROC), and holding out `resnet18` (`0.70` AUROC). When `warp` is included during calibration, detection improves.
