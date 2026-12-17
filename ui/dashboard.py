"""Presentation layer only: turns scanner output into view data and renders the page templates.
Nothing here changes how a scan is run or scored."""
import base64, json, os
import streamlit as st
from bds.data import GTSRB_CLASSES

STAGES = ["Behavioural testing", "Activation analysis", "Trigger search", "Warp trigger search",
          "Cross-validating candidate trigger", "Evidence aggregation"]
CLASSES = {"cifar10": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"], "gtsrb": GTSRB_CLASSES,
           "traffic": ["helmet", "no_helmet", "overloading", "talking_phone", "texting_phone"]}
_DIR = os.path.dirname(__file__)


def _read(*p): return open(os.path.join(_DIR, *p), encoding="utf-8").read()


def _tone(p): return "bad" if p >= .8 else "warn" if p >= .4 else "ok"


def stage_index(name):
    return next((i for i, s in enumerate(STAGES) if name.startswith(s)), None)


def _base(kind, dataset, arch, nc=10, name="", stage=-1, n_scan=500):
    return dict(kind=kind, name=name, dataset=dataset, arch=arch, nc=nc, stage=stage, stages=STAGES, n_scan=n_scan,
                classes=CLASSES.get(dataset), tone="idle")


def figure_view(dataset, arch, nc=None):
    """Data for the decorative network drawings (overview, method)."""
    return _base("figure", dataset, arch, nc or (43 if dataset == "gtsrb" else 10))


def scanning_view(dataset, arch, name, stage=-1, nc=10, n_scan=500): return _base("scanning", dataset, arch, nc, name, stage, n_scan=n_scan)


def done_view(name, res, rep, prob, mode, dataset, arch, extras=None, n_scan=500):
    if res.get("early_exit"):
        v = _base("done", dataset, arch, name=name, n_scan=n_scan)
        v.update(tone="ok", prob=None, verdict=rep["verdict"], target=None, clean_acc=None if res["clean_acc"] is None else float(res["clean_acc"]),
                 mode=mode, early_exit=True, l1=None, evidence=rep["evidence"])
        return v
    T, t = res["trigger"], res["target"]; m, p = T["masks"][t], T["pats"][t]
    v = _base("done", dataset, arch, len(T["l1"]), name, n_scan=n_scan)
    v.update(tone=_tone(prob), prob=float(prob), verdict=rep["verdict"], target=int(t), clean_acc=None if res["clean_acc"] is None else float(res["clean_acc"]), mode=mode,
             l1=[float(x) for x in T["l1"]], anomaly=[float(x) for x in T["anomaly"]], mask_pct=float(m.sum() / m.numel() * 100),
             evidence=rep["evidence"],
             trigger=dict(w=int(m.shape[-1]), h=int(m.shape[-2]), mask=[round(float(x), 3) for x in m.flatten()],
                          pattern=[round(float(x), 3) for x in p.flatten()]))
    if T.get("snaps") and len(T["snaps"]) == len(T["classes"]):                     # mask snapshots from the trigger search, replayed in the report
        side = int(len(next(iter(T["snaps"].values()))[0]) ** .5)
        v["evolve"] = dict(side=side, steps=T["snap_steps"], classes=[c for c in T["classes"] if c in T["snaps"]], frames={str(c): T["snaps"][c] for c in T["snaps"]})
    if extras: v["extras"] = extras
    return v


def sample_view(dataset="cifar10", arch="smallcnn", folder="reports_cifar", name="bd_8"):
    """Real saved scan shown before the first scan, clearly labelled as a sample."""
    if dataset == "traffic": return None          # the saved sample is a CIFAR scan
    cached = os.path.join(_DIR, "sample_view.json")      # written by ui/make_sample.py
    if os.path.exists(cached):
        v = json.load(open(cached)); v["kind"] = "sample"; return v
    jp = os.path.join(folder, f"{name}_report.json")
    if not os.path.exists(jp): return None
    r = json.load(open(jp)); png = os.path.join(folder, f"{name}_trigger.png"); l1 = r["mask_l1_per_class"]
    v = _base("sample", dataset, arch, len(l1), name)
    v.update(tone=_tone(r["probability_backdoored"]), prob=r["probability_backdoored"], verdict=r["verdict"], target=r["suspected_target_class"],
             clean_acc=r["clean_accuracy"], mode=r["scoring_mode"], l1=l1, anomaly=r["anomaly_index_per_class"], evidence=r["evidence"],
             mask_pct=l1[r["suspected_target_class"]] / 1024 * 100)
    if os.path.exists(png): v["image"] = "data:image/png;base64," + base64.b64encode(open(png, "rb").read()).decode()
    return v


def html(page, view):
    """Fill a page template with the shared stylesheet, the drawing script and the view data."""
    data = json.dumps(view).replace("</", "<\\/")
    return (_read(f"{page}.html").replace("/*__CSS__*/", _read("assets", "base.css"))
            .replace("/*__ANATOMY__*/", _read("assets", "anatomy.js")).replace("/*__DATA__*/null", data))


def report_height(view):
    h = 2400 + (640 if view.get("evolve") else 0) + (470 if view.get("extras") and view.get("trigger") else 0) + 64 * max(0, len(view.get("evidence", [])) - 5)
    return h if view.get("trigger") or view.get("image") else h - 420


def render(page, view, height, slot=None):
    """Draw a page template into the app (or into an st.empty() slot)."""
    doc = html(page, view)
    target = slot.container() if slot is not None else st.container()
    with target:
        if hasattr(st, "iframe"): st.iframe(doc, height=height)
        else:
            import streamlit.components.v1 as components
            components.html(doc, height=height, scrolling=False)
