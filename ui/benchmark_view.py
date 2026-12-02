"""Streamlit view for the held-out benchmark suite (reads cached benchmark.json or runs live)."""
import json
import os
import pandas as pd
import streamlit as st

from bds.pipeline import QUICK_EXIT
from benchmark.metrics import early_exit_stats
from benchmark.run_benchmark import (
    evaluate_vit_transfer,
    load_zoo,
    markdown,
    pool,
    raw_feature_aucs,
    run as run_bench,
    summarize,
)

SUITES = {
    "All Zoos: CIFAR-10 + GTSRB + ViT (57 CNNs + 7 ViTs)": (["zoo_cifar", "zoo_hard", "zoo_gtsrb"], "benchmark/results_all"),
    "CIFAR-10 Zoos: Standard + Hard (47 CNNs + 7 ViTs)": (["zoo_cifar", "zoo_hard"], "benchmark/results"),
    "Hard Zoo Only: Multi-Arch + Warp (30 CNNs + 7 ViTs)": (["zoo_hard"], "benchmark/results_hard"),
}


def _fmt(val):
    if val is None or (isinstance(val, float) and val != val):
        return "n/a"
    return f"{val:.2f}"


def _run_suite(zoos, out_dir):
    D = pool([load_zoo(z) for z in zoos])
    rows = run_bench(D)
    S = summarize(rows)
    raw = raw_feature_aucs(D)
    qk = early_exit_stats(D["rows"], D["y"], QUICK_EXIT["skew"], QUICK_EXIT["abs"])
    vit = evaluate_vit_transfer(D, "reports_vit")
    os.makedirs(out_dir, exist_ok=True)
    payload = dict(
        zoos=zoos,
        features=D["feats"],
        summary=S,
        raw_feature_auc=raw,
        early_exit=qk,
        vit_transfer=vit,
        splits=rows,
    )
    with open(f"{out_dir}/benchmark.json", "w") as f_js:
        json.dump(payload, f_js, indent=1, default=lambda o: None if o != o else o)
    md = markdown(S, rows, D, raw, qk, vit)
    with open(f"{out_dir}/benchmark.md", "w") as f_md:
        f_md.write(md)
    return json.loads(json.dumps(payload, default=lambda o: None if o != o else o)), md


def _load_suite(zoos, out_dir):
    jp, mp = f"{out_dir}/benchmark.json", f"{out_dir}/benchmark.md"
    if os.path.exists(jp) and os.path.exists(mp):
        with open(jp) as f_js, open(mp) as f_md:
            return json.load(f_js), f_md.read()
    return _run_suite(zoos, out_dir)


def _method_df(ms):
    records = []
    for method, s in ms.items():
        records.append({
            "Method": method,
            "Splits": s["n_splits"],
            "Mean AUROC": _fmt(s.get("mean_auc")),
            "Min AUROC": _fmt(s.get("min_auc")),
            "TPR @ 5% FPR": _fmt(s.get("tpr@fpr5%")),
            "FPR Obtained (5%)": _fmt(s.get("fpr_obtained@5%")),
            "TPR @ 1% FPR": _fmt(s.get("tpr@fpr1%")),
            "Brier": _fmt(s.get("brier")),
            "ECE": _fmt(s.get("ece")),
        })
    return pd.DataFrame(records)


def render(suite_name, rerun_clicked=False):
    zoos, out_dir = SUITES[suite_name]
    missing = [z for z in zoos if not os.path.exists(f"{z}/features_eval.json")]
    if missing:
        st.error(f"Missing zoo features for: {', '.join(missing)}")
        return

    if rerun_clicked:
        with st.spinner("Running held-out benchmark across cached zoo features..."):
            data, md = _run_suite(zoos, out_dir)
    else:
        data, md = _load_suite(zoos, out_dir)

    summary = data.get("summary", {})
    qk = data.get("early_exit") or {}
    vit = data.get("vit_transfer")
    raw = data.get("raw_feature_auc") or {}
    splits = data.get("splits") or []

    st.markdown("## Held-Out Benchmark Suite")
    st.caption(
        f"Zoos: {', '.join(data.get('zoos', zoos))}  ·  "
        f"Features: {len(data.get('features', []))}  ·  "
        "Thresholds fixed strictly on training splits (zero test leakage)."
    )

    # Top KPI cards
    c1, c2, c3, c4, c5 = st.columns(5)
    cz = summary.get("cross_zoo", {}).get("aggregator (all features)", {})
    la = summary.get("leave_arch_out", {}).get("aggregator (all features)", {})
    latk = summary.get("leave_attack_out", {}).get("aggregator (all features)", {})
    c1.metric("Cross-Zoo AUROC", _fmt(cz.get("mean_auc")), help="Train on one zoo, test on another (incl. CIFAR-10 <-> GTSRB)")
    c2.metric("Leave-Arch-Out AUROC", _fmt(la.get("mean_auc")), help="Hold out SmallCNN or ResNet-18")
    c3.metric("Leave-Attack-Out AUROC", _fmt(latk.get("mean_auc")), help="Hold out patch, blend, or warp")
    c4.metric(
        "CNN -> ViT AUROC",
        _fmt(vit.get("auc")) if vit else "n/a",
        f"{vit['n_models']} ViTs" if vit else None,
    )
    c5.metric(
        "Quick-Exit Backdoor Miss",
        f"{qk.get('bd_missed', 0)}/{qk.get('n_bd', 0)}" if qk else "n/a",
        f"{qk.get('clean_skipped', 0)}/{qk.get('n_clean', 0)} clean skipped" if qk else None,
    )

    # Leave-one-attack-out breakdown
    by_atk = summary.get("leave_attack_out_by_attack")
    if by_atk:
        st.markdown("### Held-Out Attack Breakdown (Unseen Attack Generalization)")
        col_tbl, col_cht = st.columns([3, 2])
        with col_tbl:
            st.dataframe(_method_df(by_atk), use_container_width=True, hide_index=True)
        with col_cht:
            chart_df = pd.DataFrame(
                {"AUROC": [v.get("mean_auc") or 0.0 for v in by_atk.values()]},
                index=[k.replace("held_out_", "") for k in by_atk.keys()],
            )
            st.bar_chart(chart_df, color="#34e0c2")

    # Main family comparison tabs
    fams = [k for k in ("cross_zoo", "leave_arch_out", "leave_attack_out") if k in summary]
    if fams:
        st.markdown("### Aggregator vs. Ablations & Single-Detector Baselines")
        tabs = st.tabs([k.replace("_", " ").title() for k in fams])
        for tab, fam in zip(tabs, fams):
            with tab:
                st.dataframe(_method_df(summary[fam]), use_container_width=True, hide_index=True)

    # Single-feature AUROC + ViT transfer side by side
    col_feat, col_vit = st.columns(2)
    with col_feat:
        if raw:
            st.markdown("### Single-Feature Raw AUROC")
            fdf = pd.DataFrame(
                {"AUROC": [v if v is not None else 0.0 for v in raw.values()]},
                index=list(raw.keys()),
            ).sort_values("AUROC", ascending=False)
            st.bar_chart(fdf, color="#34e0c2")
    with col_vit:
        if vit:
            st.markdown("### CNN -> ViT Architecture Transfer")
            st.caption(
                f"Trained on CNN zoos ({len(vit['feats_used'])} shared features), scored on {vit['n_models']} ViTs: "
                f"AUROC **{_fmt(vit['auc'])}**, TPR@0.5 **{_fmt(vit['tpr_at_0_5'])}**, FPR@0.5 **{_fmt(vit['fpr_at_0_5'])}**."
            )
            vdf = pd.DataFrame([
                {
                    "ViT Model": d["model"],
                    "Attack": d["attack"],
                    "Truth": "BACKDOOR" if d["label"] else "clean",
                    "CNN-Calibrated P(bd)": _fmt(d["prob"]),
                    "Heuristic": _fmt(d["heuristic"]),
                    "Attn Gain": _fmt(d["attn_gain"]),
                }
                for d in vit["models"]
            ])
            st.dataframe(vdf, use_container_width=True, hide_index=True)

    # Per-split details
    agg_splits = [r for r in splits if r.get("method") == "aggregator (all features)"]
    if agg_splits:
        with st.expander("Per-Split Details (95% Bootstrap CIs)", expanded=False):
            sdf = pd.DataFrame([
                {
                    "Family": r["family"],
                    "Split": r["split"],
                    "Test Models (Backdoored)": f"{r['n_test']} ({r['n_bd_test']})",
                    "AUROC": _fmt(r.get("auc")),
                    "95% CI": f"[{_fmt(r['auc_ci95'][0])}, {_fmt(r['auc_ci95'][1])}]" if r.get("auc_ci95") else "n/a",
                    "TPR @ 5% FPR": _fmt(r.get("tpr@fpr5%")),
                    "FPR Obtained": _fmt(r.get("fpr_obtained@5%")),
                }
                for r in agg_splits
            ])
            st.dataframe(sdf, use_container_width=True, hide_index=True)

    d1, d2 = st.columns(2)
    d1.download_button("Download benchmark.md", md, file_name="benchmark.md", use_container_width=True)
    d2.download_button("Download benchmark.json", json.dumps(data, indent=1), file_name="benchmark.json", use_container_width=True)
