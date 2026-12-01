"""Held-out benchmark for the backdoor scanner, computed from cached zoo features (no model re-scanning).

  python -m benchmark.run_benchmark --zoos zoo_cifar zoo_hard --out benchmark/results
  python -m benchmark.run_benchmark --zoos zoo_cifar zoo_hard zoo_gtsrb --out benchmark/results_all

Splits (the aggregator is never scored on models it was fitted on):
  cross_zoo          fit on one whole zoo, test on another (different seeds / archs / attacks / datasets)
  leave_arch_out     fit on all architectures but one, test on the held-out one
  leave_attack_out   fit on clean + all attacks but one, test on the held-out attack (+ held-out clean models)
Operating thresholds (TPR@5%/1% FPR) are chosen on TRAIN predictions (out-of-fold for learned models, raw train scores
for baselines), then applied unchanged to the test set.
Includes per-attack breakdown, single-feature raw AUROC, QUICK_EXIT screen trade-off, and CNN->ViT transfer.
"""
import argparse, glob, itertools, json, os
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from bds.aggregate import FEATS, GROUPS, LEGACY_FEATS, CleanReference, _lr, heuristic
from bds.pipeline import QUICK_EXIT
from benchmark.metrics import NAN, auc, bootstrap_ci, brier, early_exit_stats, ece, operating_point, threshold_at_fpr


def load_zoo(path):
    with open(f"{path}/features_eval.json") as f: d = json.load(f)
    with open(f"{path}/labels.json") as f: lab = json.load(f)
    files = d.get("files") or sorted(lab)
    arch = [lab.get(f, {}).get("arch", "smallcnn") for f in files]
    att = d.get("attacks") or ["?"] * len(files)
    return dict(name=os.path.basename(path.rstrip("/\\")), rows=d["rows"], y=np.array(d["labels"], int), att=np.array(att), arch=np.array(arch))


def pool(zoos):
    """Concatenate zoos, keeping only features present in every one (older caches lack the warp features)."""
    feats = [c for c in FEATS if all(c in z["rows"][0] for z in zoos)]
    X = np.array([[r[c] for c in feats] for z in zoos for r in z["rows"]], float)
    cat = lambda k: np.concatenate([z[k] for z in zoos])
    return dict(X=X, y=cat("y"), att=cat("att"), arch=cat("arch"), zoo=np.concatenate([[z["name"]] * len(z["y"]) for z in zoos]),
                rows=[r for z in zoos for r in z["rows"]], feats=feats)


def fit_predict(D, tr, te, cols):
    """Fit on tr, predict te. Returns test probs and thresholds chosen on out-of-fold train probs."""
    X, y = D["X"][:, cols], D["y"]
    k = min(5, int(np.bincount(y[tr]).min()))
    oof = cross_val_predict(_lr(), X[tr], y[tr], cv=StratifiedKFold(k, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    m = _lr().fit(X[tr], y[tr])
    thr = {f: threshold_at_fpr(y[tr], oof, f) for f in (0.05, 0.01)}
    return m.predict_proba(X[te])[:, 1], thr


def valid(D, tr, te):
    y = D["y"]
    return all(len(set(y[i].tolist())) == 2 for i in (tr, te)) and np.bincount(y[tr]).min() >= 2


def splits(D):
    """Yield (family, name, train_idx, test_idx)."""
    idx = np.arange(len(D["y"]))
    for a, b in itertools.permutations(sorted(set(D["zoo"])), 2):
        yield "cross_zoo", f"{a}->{b}", idx[D["zoo"] == a], idx[D["zoo"] == b]
    for ar in sorted(set(D["arch"])):
        yield "leave_arch_out", f"held_out_{ar}", idx[D["arch"] != ar], idx[D["arch"] == ar]
    clean = idx[D["y"] == 0]
    folds = np.array_split(np.random.RandomState(0).permutation(clean), min(4, len(clean)))
    for A in sorted(set(D["att"][D["y"] == 1])):
        a_idx = idx[(D["att"] == A) & (D["y"] == 1)]
        rest = idx[(D["y"] == 1) & (D["att"] != A)]
        for i, f in enumerate(folds):
            yield "leave_attack_out", f"held_out_{A}#fold{i}", np.r_[np.setdiff1d(clean, f), rest], np.r_[f, a_idx]


def methods(D):
    """name -> (columns used by an LR aggregator), callable(idx) -> raw scores, or ("clean_only", fit) -> judge fitted on
    the CLEAN training models only (never sees a backdoored model)."""
    F = D["feats"]; col = lambda names: [F.index(c) for c in names if c in F]
    out = {"aggregator (all features)": col(F)}
    out["clean-only judge (CleanReference)"] = ("clean_only", lambda rows: CleanReference().fit(rows, F))
    for g, cs in GROUPS.items():
        keep = col([c for c in F if c not in cs])
        if keep and len(keep) < len(F): out[f"aggregator minus {g}"] = keep
    raw = lambda c: (lambda ii: D["X"][ii, F.index(c)])
    if "nc_anomaly" in F: out["baseline: Neural-Cleanse only"] = raw("nc_anomaly")
    if "strip_gap" in F: out["baseline: STRIP only"] = raw("strip_gap")
    if all(c in F for c in ("nc_anomaly", "nc_asr_gap", "strip_gap", "skew", "abs_anom", "act_auc", "act_cluster")):
        out["baseline: rule-based heuristic"] = lambda ii: np.array([heuristic(dict(zip(F, D["X"][i]))) for i in ii])
    return out


def run(D):
    M, rows = methods(D), []
    for fam, name, tr, te in splits(D):
        if not valid(D, tr, te): continue
        y = D["y"][te]
        for mname, m in M.items():
            r = dict(family=fam, split=name, method=mname, n_train=len(tr), n_test=len(te), n_bd_test=int(y.sum()))
            if isinstance(m, tuple):                       # clean-only judge: fit on the clean TRAIN models only
                as_rows = lambda ii: [dict(zip(D["feats"], D["X"][i])) for i in ii]
                judge = m[1](as_rows(tr[D["y"][tr] == 0])); s = judge.score(as_rows(te)); s_tr = judge.score(as_rows(tr)); r["auc"] = auc(y, s)
                thr = {f: threshold_at_fpr(D["y"][tr], s_tr, f) for f in (0.05, 0.01)}
            elif callable(m):
                s = m(te); s_tr = m(tr); r["auc"] = auc(y, s)
                thr = {f: threshold_at_fpr(D["y"][tr], s_tr, f) for f in (0.05, 0.01)}
            else:
                s, thr = fit_predict(D, tr, te, m); r["auc"] = auc(y, s); r["brier"] = brier(y, s); r["ece"] = ece(y, s)
                if mname == "aggregator (all features)": r["auc_ci95"] = bootstrap_ci(y, s, n=500)
                r["tpr@0.5"], r["fpr@0.5"] = operating_point(y, s, 0.5)
            for f, t in thr.items(): r[f"tpr@fpr{int(f*100)}%"], r[f"fpr_obtained@{int(f*100)}%"] = operating_point(y, s, t)
            rows.append(r)
    return rows


def _agg_stats(rs):
    mean = lambda v: float(np.nanmean(v)) if len(v) and not np.all(np.isnan(v)) else NAN
    return dict(
        n_splits=len(rs),
        mean_auc=mean([r["auc"] for r in rs]),
        min_auc=float(np.nanmin([r["auc"] for r in rs])),
        **{k: mean([r[k] for r in rs if k in r]) for k in ("tpr@fpr5%", "fpr_obtained@5%", "tpr@fpr1%", "fpr_obtained@1%", "brier", "ece")},
    )


def summarize(rows):
    """Mean over splits per (family, method) plus per-attack breakdown for leave_attack_out."""
    out = {}
    for r in rows:
        out.setdefault(r["family"], {}).setdefault(r["method"], []).append(r)
    summary = {fam: {m: _agg_stats(rs) for m, rs in ms.items()} for fam, ms in out.items()}
    per_attack = {}
    for r in rows:
        if r["family"] != "leave_attack_out" or r["method"] not in ("aggregator (all features)", "clean-only judge (CleanReference)"): continue
        atk = r["split"].split("#", 1)[0] + ("" if r["method"].startswith("aggregator") else " [clean-only judge]")
        per_attack.setdefault(atk, []).append(r)
    if per_attack:
        summary["leave_attack_out_by_attack"] = {atk: _agg_stats(rs) for atk, rs in sorted(per_attack.items())}
    return summary


def raw_feature_aucs(D):
    """Raw single-feature AUROC across all pooled models."""
    return {c: auc(D["y"], D["X"][:, i]) for i, c in enumerate(D["feats"])}


def evaluate_vit_transfer(D, vit_dir="reports_vit"):
    """Score ViT reports using a CNN-fitted 8-feature aggregator (no ViT seen during training)."""
    if not vit_dir or not os.path.isdir(vit_dir): return None
    vit_rows = []
    for p in sorted(glob.glob(os.path.join(vit_dir, "*_report.json"))):
        with open(p) as f: d = json.load(f)
        if d.get("transformer") is None: continue
        name = d["model"]; is_bd = not name.startswith("clean_")
        atk = "clean" if not is_bd else name.split("_")[1]
        vit_rows.append(dict(model=name, label=int(is_bd), attack=atk, features=d["features"], transformer=d["transformer"]))
    if not vit_rows or len({r["label"] for r in vit_rows}) < 2: return None
    feats = [c for c in LEGACY_FEATS if c in D["feats"] and all(c in r["features"] for r in vit_rows)]
    Xtr = np.array([[r[c] for c in feats] for r in D["rows"]], float)
    m = _lr().fit(Xtr, D["y"])
    Xte = np.array([[r["features"][c] for c in feats] for r in vit_rows], float)
    probs = m.predict_proba(Xte)[:, 1]; yv = np.array([r["label"] for r in vit_rows], int)
    details = [dict(model=r["model"], attack=r["attack"], label=r["label"], prob=float(p),
                    heuristic=float(heuristic(r["features"])), attn_gain=float(r["transformer"]["attn_gain"]))
               for r, p in zip(vit_rows, probs)]
    return dict(n_models=len(vit_rows), n_bd=int(yv.sum()), feats_used=feats, auc=auc(yv, probs),
                brier=brier(yv, probs), tpr_at_0_5=operating_point(yv, probs, 0.5)[0],
                fpr_at_0_5=operating_point(yv, probs, 0.5)[1], attn_gain_auc=auc(yv, [d["attn_gain"] for d in details]),
                models=details)


def markdown(summary, rows, D, raw_aucs=None, quick=None, vit=None):
    f = lambda v: "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.2f}"
    L = ["# Held-out benchmark", "",
         f"Models: {len(D['y'])} ({int(D['y'].sum())} backdoored) from {sorted(map(str, set(D['zoo'])))}. Features: {', '.join(D['feats'])}.", "",
         "Mean AUROC across splits (min in parentheses). TPR / FPR use thresholds fixed on training data, so FPR may exceed the 5% / 1% target on the test set.", ""]
    for fam, ms in summary.items():
        if fam == "leave_attack_out_by_attack":
            L += ["## leave_attack_out (by held-out attack, aggregator)", "", "| held-out attack | splits | AUROC | TPR@5%FPR | FPR obtained | TPR@1%FPR | FPR obtained | Brier | ECE |", "|---|---|---|---|---|---|---|---|---|"]
            for atk, s in ms.items():
                L.append(f"| {atk} | {s['n_splits']} | {f(s['mean_auc'])} ({f(s['min_auc'])}) | {f(s['tpr@fpr5%'])} | {f(s['fpr_obtained@5%'])} | {f(s['tpr@fpr1%'])} | {f(s['fpr_obtained@1%'])} | {f(s['brier'])} | {f(s['ece'])} |")
            L.append(""); continue
        L += [f"## {fam}", "", "| method | splits | AUROC | TPR@5%FPR | FPR obtained | TPR@1%FPR | FPR obtained | Brier | ECE |", "|---|---|---|---|---|---|---|---|---|"]
        for m, s in ms.items():
            L.append(f"| {m} | {s['n_splits']} | {f(s['mean_auc'])} ({f(s['min_auc'])}) | {f(s['tpr@fpr5%'])} | {f(s['fpr_obtained@5%'])} | {f(s['tpr@fpr1%'])} | {f(s['fpr_obtained@1%'])} | {f(s['brier'])} | {f(s['ece'])} |")
        L.append("")
    if raw_aucs:
        L += ["## Single-feature raw AUROC (pooled)", "", "| feature | AUROC |", "|---|---|"]
        for feat, val in sorted(raw_aucs.items(), key=lambda kv: -(kv[1] if kv[1] == kv[1] else -1)):
            L.append(f"| {feat} | {f(val)} |")
        L.append("")
    if quick:
        L += ["## Early-exit quick screen (QUICK_EXIT)", "",
              f"Thresholds: `skew < {quick['skew_threshold']}` and `abs_anom < {quick['abs_threshold']}`. "
              f"Clean skipped: **{quick['clean_skipped']}/{quick['n_clean']}** ({f(quick['clean_skip_rate'])}), "
              f"Backdoored missed: **{quick['bd_missed']}/{quick['n_bd']}** ({f(quick['bd_miss_rate'])}), "
              f"Overall scan skip rate: **{f(quick['overall_skip_rate'])}**.", ""]
    if vit:
        L += ["## CNN -> ViT transfer (out-of-distribution architectures)", "",
              f"Trained on {len(D['y'])} CNN models ({len(vit['feats_used'])} features), evaluated on {vit['n_models']} ViT models ({vit['n_bd']} backdoored): "
              f"AUROC **{f(vit['auc'])}**, TPR@0.5 **{f(vit['tpr_at_0_5'])}**, FPR@0.5 **{f(vit['fpr_at_0_5'])}**, "
              f"Brier **{f(vit['brier'])}** (diagnostic `attn_gain` AUROC: {f(vit['attn_gain_auc'])}).", "",
              "| ViT model | attack | truth | CNN-calibrated P(bd) | heuristic | attn_gain |", "|---|---|---|---|---|---|"]
        for d in vit["models"]:
            L.append(f"| {d['model']} | {d['attack']} | {'BACKDOOR' if d['label'] else 'clean'} | {f(d['prob'])} | {f(d['heuristic'])} | {f(d['attn_gain'])} |")
        L.append("")
    L += ["## Aggregator per split (95% bootstrap CI over test models)", "", "| family | split | n test (bd) | AUROC [CI] | TPR@5% | FPR@5% |", "|---|---|---|---|---|---|"]
    for r in rows:
        if r["method"] != "aggregator (all features)": continue
        lo, hi = r["auc_ci95"]
        L.append(f"| {r['family']} | {r['split']} | {r['n_test']} ({r['n_bd_test']}) | {f(r['auc'])} [{f(lo)}, {f(hi)}] | {f(r['tpr@fpr5%'])} | {f(r['fpr_obtained@5%'])} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--zoos", nargs="+", default=["zoo_cifar", "zoo_hard"])
    ap.add_argument("--vit-reports", default="reports_vit"); ap.add_argument("--out", default="benchmark/results")
    a = ap.parse_args(); D = pool([load_zoo(z) for z in a.zoos]); rows = run(D); S = summarize(rows)
    raw = raw_feature_aucs(D); qk = early_exit_stats(D["rows"], D["y"], QUICK_EXIT["skew"], QUICK_EXIT["abs"])
    vit = evaluate_vit_transfer(D, a.vit_reports)
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/benchmark.json", "w") as f_js:
        json.dump(dict(zoos=a.zoos, features=D["feats"], summary=S, raw_feature_auc=raw, early_exit=qk, vit_transfer=vit, splits=rows),
                  f_js, indent=1, default=lambda o: None if o != o else o)
    md = markdown(S, rows, D, raw, qk, vit)
    with open(f"{a.out}/benchmark.md", "w") as f_md: f_md.write(md)
    print(md)
