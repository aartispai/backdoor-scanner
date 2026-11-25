"""Held-out benchmark for the backdoor scanner, computed from cached zoo features (no model re-scanning).

  python -m benchmark.run_benchmark --zoos zoo_cifar zoo_hard --out benchmark/results

Splits (the aggregator is never scored on models it was fitted on):
  cross_zoo          fit on one whole zoo, test on another (different seeds / archs / attacks / hardness)
  leave_arch_out     fit on all architectures but one, test on the held-out one
  leave_attack_out   fit on clean + all attacks but one, test on the held-out attack (+ held-out clean models)
Operating thresholds (TPR@5%/1% FPR) are chosen on out-of-fold TRAIN predictions, then applied unchanged to the test set.
Baselines are scored on the same test sets: NC-only, STRIP-only, rule-based heuristic, and the aggregator with a stage group removed.
"""
import argparse, json, os, itertools
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from bds.aggregate import FEATS, GROUPS, heuristic, _lr
from benchmark.metrics import auc, brier, bootstrap_ci, operating_point, threshold_at_fpr, NAN


def load_zoo(path):
    d = json.load(open(f"{path}/features_eval.json"))
    lab = json.load(open(f"{path}/labels.json"))
    files = d.get("files") or sorted(lab)
    arch = [lab.get(f, {}).get("arch", "smallcnn") for f in files]
    att = d.get("attacks") or ["?"] * len(files)
    return dict(name=os.path.basename(path.rstrip("/\\")), rows=d["rows"], y=np.array(d["labels"], int), att=np.array(att), arch=np.array(arch))


def pool(zoos):
    """Concatenate zoos, keeping only features present in every one (older caches lack the warp features)."""
    feats = [c for c in FEATS if all(c in z["rows"][0] for z in zoos)]
    X = np.array([[r[c] for c in feats] for z in zoos for r in z["rows"]], float)
    cat = lambda k: np.concatenate([z[k] for z in zoos])
    return dict(X=X, y=cat("y"), att=cat("att"), arch=cat("arch"), zoo=np.concatenate([[z["name"]] * len(z["y"]) for z in zoos]), feats=feats)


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
    """name -> (columns used by an LR aggregator) or callable(test_idx) -> raw scores."""
    F = D["feats"]; col = lambda names: [F.index(c) for c in names if c in F]
    out = {"aggregator (all features)": col(F)}
    for g, cs in GROUPS.items():
        keep = col([c for c in F if c not in cs])
        if keep and len(keep) < len(F): out[f"aggregator minus {g}"] = keep
    raw = lambda c: (lambda te: D["X"][te, F.index(c)])
    if "nc_anomaly" in F: out["baseline: Neural-Cleanse only"] = raw("nc_anomaly")
    if "strip_gap" in F: out["baseline: STRIP only"] = raw("strip_gap")
    if all(c in F for c in ("nc_anomaly", "nc_asr_gap", "strip_gap", "skew", "abs_anom", "act_auc", "act_cluster")):
        out["baseline: rule-based heuristic"] = lambda te: np.array([heuristic(dict(zip(F, D["X"][i]))) for i in te])
    return out


def run(D):
    M, rows, per_family = methods(D), [], {}
    for fam, name, tr, te in splits(D):
        if not valid(D, tr, te): continue
        y = D["y"][te]
        for mname, m in M.items():
            r = dict(family=fam, split=name, method=mname, n_train=len(tr), n_test=len(te), n_bd_test=int(y.sum()))
            if callable(m): s = m(te); r["auc"] = auc(y, s)
            else:
                s, thr = fit_predict(D, tr, te, m); r["auc"] = auc(y, s); r["brier"] = brier(y, s)
                if mname == "aggregator (all features)": r["auc_ci95"] = bootstrap_ci(y, s, n=500)
                for f, t in thr.items(): r[f"tpr@fpr{int(f*100)}%"], r[f"fpr_obtained@{int(f*100)}%"] = operating_point(y, s, t)
                r["tpr@0.5"], r["fpr@0.5"] = operating_point(y, s, 0.5)
            rows.append(r)
    return rows


def summarize(rows):
    """Mean over splits per (family, method); attack splits are first averaged over clean folds."""
    out = {}
    for r in rows:
        out.setdefault(r["family"], {}).setdefault(r["method"], []).append(r)
    mean = lambda v: float(np.nanmean(v)) if len(v) and not np.all(np.isnan(v)) else NAN
    return {fam: {m: dict(n_splits=len(rs), mean_auc=mean([r["auc"] for r in rs]), min_auc=float(np.nanmin([r["auc"] for r in rs])),
                          **{k: mean([r[k] for r in rs if k in r]) for k in ("tpr@fpr5%", "fpr_obtained@5%", "tpr@fpr1%", "fpr_obtained@1%", "brier")})
                  for m, rs in ms.items()} for fam, ms in out.items()}


def markdown(summary, rows, D):
    f = lambda v: "n/a" if v is None or np.isnan(v) else f"{v:.2f}"
    L = [f"# Held-out benchmark", "", f"Models: {len(D['y'])} ({int(D['y'].sum())} backdoored) from {sorted(map(str, set(D['zoo'])))}. Features: {', '.join(D['feats'])}.", "",
         "Mean AUROC across splits (min in parentheses). TPR / FPR use thresholds fixed on training data, so FPR may exceed the 5% / 1% target on the test set.", ""]
    for fam, ms in summary.items():
        L += [f"## {fam}", "", "| method | splits | AUROC | TPR@5%FPR | FPR obtained | TPR@1%FPR | FPR obtained | Brier |", "|---|---|---|---|---|---|---|---|"]
        for m, s in ms.items():
            L.append(f"| {m} | {s['n_splits']} | {f(s['mean_auc'])} ({f(s['min_auc'])}) | {f(s['tpr@fpr5%'])} | {f(s['fpr_obtained@5%'])} | {f(s['tpr@fpr1%'])} | {f(s['fpr_obtained@1%'])} | {f(s['brier'])} |")
        L.append("")
    L += ["## Aggregator per split (95% bootstrap CI over test models)", "", "| family | split | n test (bd) | AUROC [CI] | TPR@5% | FPR@5% |", "|---|---|---|---|---|---|"]
    for r in rows:
        if r["method"] != "aggregator (all features)": continue
        lo, hi = r["auc_ci95"]
        L.append(f"| {r['family']} | {r['split']} | {r['n_test']} ({r['n_bd_test']}) | {f(r['auc'])} [{f(lo)}, {f(hi)}] | {f(r['tpr@fpr5%'])} | {f(r['fpr_obtained@5%'])} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--zoos", nargs="+", default=["zoo_cifar", "zoo_hard"]); ap.add_argument("--out", default="benchmark/results")
    a = ap.parse_args(); D = pool([load_zoo(z) for z in a.zoos]); rows = run(D); S = summarize(rows)
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(zoos=a.zoos, features=D["feats"], summary=S, splits=rows), open(f"{a.out}/benchmark.json", "w"), indent=1, default=lambda o: None if o != o else o)
    md = markdown(S, rows, D); open(f"{a.out}/benchmark.md", "w").write(md); print(md)
