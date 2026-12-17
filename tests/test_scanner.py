"""Unit and integration tests for backdoor-scanner (offline, fast, synthetic + cached-zoo checks)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn

from bds.activation import neuron_elevation, trigger_activation
from bds.aggregate import Aggregator, CleanReference, FEATS, LEGACY_FEATS, evaluate, heuristic
from bds.behavioral import perturbation_sweep, strip_gap
from bds.cache import TriggerCache
from bds.data import apply_trigger, balanced_order, load_dataset, poison
from bds.models import SmallCNN, load_model, penultimate, predict
from bds.pipeline import check_data_fit, scan_model
from bds.report import make_quick_report, make_report, verdict
from bds.transformer import attention_focus, find_mlp_layer
from bds.trigger import budget_mask, mad_index, pick_classes, trigger_search
from bds.warp_trigger import apply_flow, warp_search
from benchmark.metrics import auc, brier, early_exit_stats, ece, operating_point, threshold_at_fpr
from benchmark.run_benchmark import evaluate_vit_transfer, load_zoo, pool, raw_feature_aucs, run as run_bench, summarize
from ui import dashboard, extras


class TinyTransformer(nn.Module):
    """Minimal ViT-like model exposing MLP expansion Linear and attention_maps()."""

    def __init__(self, nc=4, patches=16, dim=16):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, kernel_size=8, stride=8)  # 32x32 -> 4x4 = 16 patches
        self.mlp_fc1 = nn.Linear(dim, dim * 4)
        self.mlp_fc2 = nn.Linear(dim * 4, dim)
        self.head = nn.Linear(dim, nc)
        self.patches = patches

    def forward(self, x):
        h = self.patch(x).flatten(2).mean(-1)
        h = self.mlp_fc2(torch.relu(self.mlp_fc1(h)))
        return self.head(h)

    def attention_maps(self, x):
        b = len(x)
        t = self.patches + 1
        attn = torch.full((b, 2, t, t), 1.0 / t)
        return [attn, attn]


class TestDataAndModels(unittest.TestCase):
    def test_synthetic_and_poison_triggers(self):
        (Xtr, ytr, Xte, yte), nc = load_dataset("synthetic")
        self.assertEqual(nc, 10)
        self.assertEqual(tuple(Xtr.shape[1:]), (3, 32, 32))
        self.assertTrue(0.0 <= Xtr.min() and Xtr.max() <= 1.0)
        for kind in ("patch", "blend", "warp"):
            out = apply_trigger(Xte[:8], kind=kind, size=3)
            self.assertEqual(out.shape, (8, 3, 32, 32))
            self.assertFalse(torch.allclose(out, Xte[:8]))
        Xp, yp = poison(Xtr[:100], ytr[:100], target=0, kind="patch", rate=0.2, seed=0)
        self.assertEqual(int((yp == 0).sum()), int((ytr[:100] == 0).sum()) + 20)

    def test_balanced_order_covers_all_classes(self):
        y = torch.tensor([0] * 10 + [1] * 10 + [2] * 10 + [3] * 10)
        p = balanced_order(y)
        self.assertEqual(set(y[p[:4]].tolist()), {0, 1, 2, 3})

    def test_data_fit_check(self):
        (_, _, X, y), nc = load_dataset("synthetic", train=False)
        X, y = X[:200], y[:200]
        torch.manual_seed(0)
        m = SmallCNN(nc=nc).eval()                      # untrained: no better than guessing -> mismatch
        fit = check_data_fit(m, X, y)
        self.assertFalse(fit["ok"])
        self.assertAlmostEqual(fit["chance"], 0.1)
        own = predict(m, X).argmax(1)                   # labels the model agrees with -> 100% -> fits
        self.assertTrue(check_data_fit(m, X, own)["ok"])
        self.assertIsNone(check_data_fit(m, X, None)["ok"])   # no labels (e.g. HF models): cannot check

    def test_model_load_weights_only(self):
        m = SmallCNN(nc=5)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.pt")
            torch.save(m.state_dict(), p)
            loaded = load_model(p, "smallcnn", nc=5)
            x = torch.rand(4, 3, 32, 32)
            self.assertTrue(torch.allclose(predict(m.eval(), x), predict(loaded, x)))
            self.assertEqual(penultimate(loaded, x).shape, (4, 128))


class TestDetectorsAndPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (Xtr, ytr, Xte, yte), cls.nc = load_dataset("synthetic")
        cls.X = Xte[:40]
        cls.y = yte[:40]
        cls.model = SmallCNN(nc=cls.nc).eval()

    def test_behavioral_and_activation_stages(self):
        B = perturbation_sweep(self.model, self.X, n=20, per_size=2, sizes=(3,))
        self.assertIn("skew", B)
        self.assertGreaterEqual(B["skew"], 0.0)
        self.assertLessEqual(B["skew"], 1.0)
        A = neuron_elevation(self.model, self.X, n=16, mults=(1.5,), max_ch=8)
        self.assertIn("abs_anom", A)
        self.assertIn("abs_label", A)
        trig = lambda x: apply_trigger(x, "patch", 3)
        sg = strip_gap(self.model, self.X, trig, n=16, k=2)
        self.assertTrue(0.0 <= sg <= 1.0)
        ca = trigger_activation(self.model, self.X, trig, target=0, n=20)
        self.assertTrue(0.5 <= ca["act_auc"] <= 1.0)
        self.assertTrue(0.5 <= ca["act_cluster"] <= 1.0)

    def test_trigger_and_warp_search_with_cache(self):
        X = self.X[:24]
        with tempfile.TemporaryDirectory() as d:
            cache = TriggerCache(d, self.model, X, steps=3, classes=[0, 1, 2])
            T = trigger_search(self.model, X, steps=3, max_classes=3, bs=8, cache=cache)
            W = warp_search(self.model, X, steps=3, bs=8, classes=T["classes"], cache=cache)
            self.assertEqual(len(T["l1"]), 3)
            self.assertEqual(len(W["mag"]), 3)
            c0 = T["classes"][0]
            self.assertIsNotNone(cache.get(c0, kind="trig"))
            self.assertIsNotNone(cache.get(c0, kind="warp"))
            # Second run should hit cache cleanly
            T2 = trigger_search(self.model, X, steps=3, max_classes=3, bs=8, cache=cache)
            W2 = warp_search(self.model, X, steps=3, bs=8, classes=T2["classes"], cache=cache)
            self.assertEqual(T["l1"], T2["l1"])
            self.assertEqual(W["mag"], W2["mag"])

    def test_trigger_helpers(self):
        mk = torch.arange(100, dtype=torch.float32).view(1, 10, 10)
        bm = budget_mask(mk, frac=0.1)
        self.assertEqual(int((bm > 0).sum()), 10)
        idx = mad_index([10.0, 10.0, 10.0, 2.0])
        self.assertGreater(idx[-1], 0.0)
        cls = pick_classes(self.model, self.X[:16], max_classes=4)
        self.assertEqual(len(cls), 4)
        warped = apply_flow(self.X[:2], torch.zeros(1, 2, 4, 4))
        self.assertEqual(warped.shape, self.X[:2].shape)

    def test_transformer_checks(self):
        self.assertIsNone(find_mlp_layer(SmallCNN(nc=10)))
        tm = TinyTransformer(nc=4).eval()
        mlp = find_mlp_layer(tm)
        self.assertIs(mlp, tm.mlp_fc1)
        A = neuron_elevation(tm, self.X[:12], n=8, mults=(1.5,), max_ch=8, layer=mlp, ch_dim=-1)
        self.assertIn("abs_anom", A)
        mask = torch.zeros(1, 32, 32)
        mask[:, :8, :8] = 1.0
        pat = torch.ones(3, 32, 32)
        af = attention_focus(tm, self.X[:8], mask, pat, n=8)
        self.assertIsNotNone(af)
        self.assertEqual(af["attn_patches"], 16)

    def test_scan_pipeline_and_early_exit(self):
        with tempfile.TemporaryDirectory() as d:
            res = scan_model(self.model, self.X[:24], self.y[:24], steps=2, max_classes=3, bs=8, cache_dir=d)
            self.assertEqual(set(res["features"].keys()), set(FEATS))
            prob = heuristic(res["features"])
            self.assertTrue(0.0 <= prob <= 1.0)
            rep = make_report("tiny", res, prob, "heuristic", out_dir=d)
            self.assertTrue(os.path.exists(os.path.join(d, "tiny_report.json")))
            self.assertTrue(os.path.exists(os.path.join(d, "tiny_report.md")))
            self.assertTrue(os.path.exists(os.path.join(d, "tiny_trigger.png")))

            # Force early exit with high thresholds
            qres = scan_model(self.model, self.X[:24], self.y[:24], steps=2, early_exit=dict(skew=2.0, abs=100.0))
            self.assertTrue(qres.get("early_exit"))
            qrep = make_quick_report("tiny_q", qres, "quick screen", out_dir=d)
            self.assertIsNone(qrep["probability_backdoored"])
            self.assertTrue(os.path.exists(os.path.join(d, "tiny_q_report.json")))


class TestAggregationBenchmarkAndUI(unittest.TestCase):
    def test_aggregator_fit_legacy_and_evaluate(self):
        rng = np.random.RandomState(0)
        rows = []
        y = [0] * 6 + [1] * 6
        attacks = ["clean"] * 6 + ["patch"] * 3 + ["blend"] * 3
        for lab in y:
            base = 3.0 if lab else 0.1
            rows.append({k: float(base + rng.normal(0, 0.2)) for k in FEATS})
        agg = Aggregator().fit(rows, y)
        self.assertGreater(agg.prob(rows[-1]), agg.prob(rows[0]))
        # Legacy aggregator compatibility (fitted on 8 features, no .feats attribute)
        from bds.aggregate import _lr
        legacy_agg = Aggregator()
        legacy_agg.p = _lr().fit([[r[c] for c in LEGACY_FEATS] for r in rows], y)
        legacy_row = {k: rows[-1][k] for k in LEGACY_FEATS}
        self.assertTrue(0.0 <= legacy_agg.prob(legacy_row) <= 1.0)
        ev = evaluate(rows, y, attacks=attacks)
        self.assertGreater(ev["ensemble_auc_cv"], 0.8)

        import joblib
        for agg_path in ("zoo_warp/aggregator.joblib", "zoo_gtsrb/aggregator.joblib"):
            loaded_agg = joblib.load(agg_path)
            self.assertTrue(0.0 <= loaded_agg.prob(rows[-1]) <= 1.0)

    def test_clean_reference_judge(self):
        rng = np.random.RandomState(0)
        clean = [dict(zip(FEATS, v)) for v in rng.normal(1.0, 0.1, (12, len(FEATS)))]
        judge = CleanReference().fit(clean)
        normal = dict(zip(FEATS, [1.0] * len(FEATS)))
        warp_only = dict(normal, warp_anomaly=3.0, warp_asr_gap=3.0)          # only ONE family abnormal
        small_mask = dict(normal, nc_l1_ratio=0.2)                             # lower mask ratio = more suspicious
        s = judge.score([normal, warp_only, small_mask])
        self.assertLess(s[0], 1.0)
        self.assertGreater(s[1], 5.0)                                          # one abnormal family is enough
        self.assertGreater(s[2], s[0])
        self.assertEqual(judge.families([normal]).shape, (1, 4))

    def test_benchmark_on_existing_zoos(self):
        self.assertTrue(os.path.exists("zoo_cifar/features_eval.json"))
        self.assertTrue(os.path.exists("zoo_hard/features_eval.json"))
        self.assertTrue(os.path.exists("zoo_gtsrb/features_eval.json"))
        D = pool([load_zoo("zoo_cifar"), load_zoo("zoo_hard"), load_zoo("zoo_gtsrb")])
        self.assertEqual(len(D["y"]), 57)
        self.assertEqual(len(D["feats"]), len(FEATS))
        rows = run_bench(D)
        self.assertTrue(any(r["family"] == "cross_zoo" for r in rows))
        self.assertTrue(any(r["family"] == "leave_arch_out" for r in rows))
        self.assertTrue(any(r["family"] == "leave_attack_out" for r in rows))
        # Baselines also compute training-chosen operating-point TPR/FPR now
        baseline_rows = [r for r in rows if r["method"] == "baseline: rule-based heuristic"]
        self.assertTrue(baseline_rows and "tpr@fpr5%" in baseline_rows[0])
        summary = summarize(rows)
        self.assertIn("leave_attack_out_by_attack", summary)
        raw = raw_feature_aucs(D)
        self.assertEqual(set(raw.keys()), set(FEATS))
        qk = early_exit_stats(D["rows"], D["y"])
        self.assertEqual(qk["n_clean"] + qk["n_bd"], 57)
        vit = evaluate_vit_transfer(D, "reports_vit")
        self.assertIsNotNone(vit)
        self.assertEqual(vit["n_models"], 7)
        self.assertEqual(auc([0, 1], [0.1, 0.9]), 1.0)
        self.assertLess(brier([0, 1], [0.1, 0.9]), 0.05)
        self.assertLess(ece([0, 1], [0.1, 0.9]), 0.15)
        thr = threshold_at_fpr([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], 0.0)
        self.assertEqual(operating_point([0, 1], [0.1, 0.9], thr), (1.0, 0.0))
        # Unbounded score fallback: when top score is a clean outlier, threshold must flag nothing (inf)
        inf_thr = threshold_at_fpr([0, 0, 1, 1], [8.5, 0.2, 5.0, 6.0], 0.05)
        self.assertEqual(operating_point([0, 1], [2.0, 6.0], inf_thr), (0.0, 0.0))

    def test_ui_views_and_template_html(self):
        self.assertEqual(verdict(0.85), "LIKELY BACKDOORED")
        self.assertEqual(verdict(0.5), "SUSPICIOUS - MANUAL REVIEW")
        self.assertEqual(verdict(0.1), "NO STRONG EVIDENCE OF BACKDOOR")
        self.assertEqual(dashboard.stage_index("Activation analysis (MLP units)"), 1)

        ( _, _, Xte, yte), nc = load_dataset("synthetic")
        m = SmallCNN(nc=nc).eval()
        res = scan_model(m, Xte[:20], None, steps=2, max_classes=3, bs=8)
        with tempfile.TemporaryDirectory() as d:
            rep = make_report("ui_test", res, 0.12, "heuristic", out_dir=d)
        ex = extras.compute(m, Xte[:20], res, n_img=2)
        view = dashboard.done_view("ui_test", res, rep, 0.12, "heuristic", "synthetic", "smallcnn", ex, n_scan=20)
        rendered = dashboard.html(view)
        self.assertIn('"clean_acc": null', rendered)
        self.assertNotIn("/*__DATA__*/null", rendered)

        qres = scan_model(m, Xte[:20], yte[:20], steps=2, early_exit=dict(skew=2.0, abs=100.0))
        with tempfile.TemporaryDirectory() as d:
            qrep = make_quick_report("ui_q", qres, "quick screen", out_dir=d)
        qview = dashboard.done_view("ui_q", qres, qrep, None, "quick screen", "synthetic", "smallcnn", n_scan=20)
        qhtml = dashboard.html(qview)
        self.assertIn('"early_exit": true', qhtml)

        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py"), default_timeout=20).run()
        self.assertFalse(at.exception)
        at.radio[0].set_value("Benchmark Suite").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.metric), 5)

    def test_cli_scan_end_to_end(self):
        torch.manual_seed(0)
        m = SmallCNN(nc=10).eval()
        with tempfile.TemporaryDirectory() as d:
            ckpt = os.path.join(d, "toy.pt")
            out_dir = os.path.join(d, "rep")
            torch.save(m.state_dict(), ckpt)
            proc = subprocess.run(
                [sys.executable, "scan.py", ckpt, "--dataset", "synthetic", "--n-clean", "100", "--steps", "2", "--out", out_dir, "--force"],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("WARNING:", proc.stdout)      # untrained toy model: scanned only because of --force
            self.assertIn("VERDICT:", proc.stdout)
            self.assertTrue(os.path.exists(os.path.join(out_dir, "toy_report.json")))
            with open(os.path.join(out_dir, "toy_report.json")) as f_rep:
                data = json.load(f_rep)
            self.assertEqual(set(data["features"].keys()), set(FEATS))
            stop = subprocess.run(                     # without --force the mismatch stops the scan before it starts
                [sys.executable, "scan.py", ckpt, "--dataset", "synthetic", "--n-clean", "100", "--steps", "2", "--out", out_dir + "2"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(stop.returncode, 0)
            self.assertIn("STOPPED", stop.stderr)
            self.assertFalse(os.path.exists(out_dir + "2"))


if __name__ == "__main__":
    unittest.main()

