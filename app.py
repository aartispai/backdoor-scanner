"""streamlit run app.py   (Landing -> dashboard tabs: Overview / New scan / Reports)"""
import os, tempfile, json, joblib, streamlit as st
from bds.data import load_dataset
from bds.models import load_model
from bds.pipeline import scan_model
from bds.aggregate import heuristic
from bds.report import make_report
from ui import dashboard as ui, theme, extras, benchmark_view, content as C

st.set_page_config(page_title="Backdoor Scanner", page_icon="◇", layout="wide", initial_sidebar_state="collapsed")
theme.apply()
ss = st.session_state
TABS = [("overview", "Overview"), ("scan", "New scan"), ("report", "Reports"), ("bench", "Benchmarks")]
PAGES = {"landing": "Backdoor Scanner", **dict(TABS)}
ss.setdefault("page", st.query_params.get("page") if st.query_params.get("page") in PAGES else "landing")   # ?page=report deep-links a page


def goto(p): ss.page = p


def topbar():
    """Wordmark left, tab row centred, status right."""
    l, m, r = st.columns([1, 2, 1], vertical_alignment="center")
    l.button("Backdoor Scanner", key="wm", on_click=goto, args=("landing",), help="Back to the landing page")
    with m.container(key="tabs", horizontal=True, horizontal_alignment="center", gap="small"):
        for k, t in TABS:
            st.button(t, key=f"tab_{k}", type="primary" if ss.page == k else "secondary", on_click=goto, args=(k,))
    v = ss.get("view")
    r.markdown(f'<div class="status">{"Last scan · <b>" + v["name"] + "</b> · " + ("quick screen" if v["prob"] is None else format(v["prob"], ".2f")) if v else "No scan yet"}</div>', unsafe_allow_html=True)
    st.markdown('<div class="tabrule"></div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- landing
def page_landing():
    l, r = st.columns([1, 1], vertical_alignment="center")
    l.markdown('<div class="land-wm">Backdoor Scanner</div>', unsafe_allow_html=True)
    with r.container(key="landnav", horizontal=True, horizontal_alignment="right"):
        st.button("Go to dashboard  →", key="dash", type="primary", on_click=goto, args=("overview",))
    st.markdown('<div class="tabrule"></div>', unsafe_allow_html=True)
    left, right = st.columns([0.85, 1.5], gap="large", vertical_alignment="center")
    with left:
        st.markdown(C.header("01", "Model integrity inspection", "Backdoor<br>Scanner",
                    "Finds hidden triggers in image classifiers. No training data. Five independent detectors, one calibrated verdict.", big=True),
                    unsafe_allow_html=True)
        st.markdown('<div style="height:18px"></div>', unsafe_allow_html=True)
        a, b, _ = st.columns([1, 1.3, .15])
        a.button("Scan a model  →", type="primary", on_click=goto, args=("scan",), width="stretch")
        b.button("Sample report", on_click=goto, args=("report",), width="stretch")
    with right:
        ui.render("overview", ui.figure_view("cifar10", "smallcnn"), 720)


# ---------------------------------------------------------------- overview (how the scanner decides)
def page_overview():
    st.markdown(C.header("01", "Overview", "How the scanner decides",
                "Each detector looks at a different part of the model. Pick one below to see what it inspects, what it measures and when it fires.")
                + '<div style="height:26px"></div>', unsafe_allow_html=True)
    ui.render("method", ui.figure_view("cifar10", "smallcnn"), 700)


# ---------------------------------------------------------------- new scan
def run_scan(body, dataset, arch, steps, agg_path, up, hf_id, hf_rev, n_ref, img_dir, use_cache, early_exit):
    def show(arch_, name, i=-1, nc=10, n_scan=500):
        ui.render("scanning", ui.scanning_view(dataset, arch_, name, i, nc, n_scan), 600, slot=body)
    cur = {"stage": -1}; max_classes = None
    if up:
        name = up.name.rsplit(".", 1)[0]; show(arch, name)
        path = os.path.join(tempfile.mkdtemp(), up.name)
        with open(path, "wb") as f_up: f_up.write(up.getbuffer())
        (_, _, Xte, yte), nc = load_dataset(dataset, train=False); n = 860 if dataset == "gtsrb" else 500; Xs, ys = Xte[:n], yte[:n]   # = zoo scan-set size
        try: model = load_model(path, arch, nc)
        except BaseException as e:
            body.error(f"Could not load '{up.name}' as {arch} ({nc} classes): {e}"); return
    else:
        from bds.hf import load_hf_model, image_folder
        name = hf_id.rstrip("/").replace("\\", "/").split("/")[-1]; show("loading model", name)
        try: model, info = load_hf_model(hf_id, hf_rev)
        except BaseException as e:
            body.error(f"Could not load '{hf_id}': {e}"); return
        arch, nc, sz = info["arch"], info["num_labels"], info["size"]; max_classes = 50 if nc > 50 else None
        if img_dir:
            try: Xs = image_folder(img_dir, sz, n_ref)
            except BaseException as e:
                body.error(f"Could not load images from '{img_dir}': {e}"); return
        else:
            (_, _, Xs, _), _ = load_dataset(dataset, size=sz, train=False, n_test=n_ref)
        ys = None
    show(arch, name, -1, nc, len(Xs))

    def prog(stage, f):
        i = ui.stage_index(stage)
        if i is not None and i != cur["stage"]: cur["stage"] = i; show(arch, name, i, nc, len(Xs))
    res = scan_model(model, Xs, ys, steps, prog, max_classes, cache_dir=".bds_cache" if use_cache else None, early_exit=early_exit)
    if res.get("early_exit"): prob, mode = None, "quick screen (no aggregation)"
    elif os.path.exists(agg_path): prob, mode = joblib.load(agg_path).prob(res["features"]), "calibrated ensemble"
    else: prob, mode = heuristic(res["features"]), "uncalibrated heuristic"
    rep = make_report(name, res, prob, mode, tempfile.mkdtemp())
    try: ex = None if res.get("early_exit") else extras.compute(model, Xs, res)       # optional data for the stamping figures; never blocks the report
    except Exception: ex = None
    ss.view = ui.done_view(name, res, rep, prob, mode, dataset, arch, ex, n_scan=len(Xs))
    ss.json = json.dumps({k: v for k, v in rep.items() if k != "trigger_png"}, indent=1)
    ss.page = "report"; st.rerun()


def page_scan():
    body = st.empty()
    with body.container():
        left, right = st.columns([1, 1.25], gap="large")
        with left:
            st.markdown(C.header("02", "New scan", "Inspect a model",
                        "Upload trained weights and pick the clean reference data the model was built for. The scan takes a few minutes on CPU.")
                        + '<div style="height:26px"></div><div class="cap" style="margin-bottom:12px">What you need</div><ul class="dash">'
                        '<li>A PyTorch state_dict (.pt / .pth) for a supported architecture, or a Hugging Face image classifier.</li>'
                        '<li>Nothing from training. The scanner uses public test images as its clean reference.</li>'
                        '<li>A calibrated aggregator for that dataset. One ships with each model zoo.</li></ul>'
                        '<div style="height:18px"></div><div class="note">Weights are loaded with weights_only=True and Hugging Face models as safetensors only.</div>', unsafe_allow_html=True)
        with right:
            st.markdown('<div class="formcard"></div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            dataset = c1.selectbox("Clean reference data", ["cifar10", "gtsrb", "synthetic", "traffic"])
            traffic = dataset == "traffic"
            source = st.radio("Model source", ["Upload .pt file", "Hugging Face model"], index=int(traffic), horizontal=True)
            arch = c2.selectbox("Architecture", ["smallcnn", "resnet18"], disabled=source != "Upload .pt file")
            up = hf_id = hf_rev = None; n_ref = 200; img_dir = ""
            if source == "Upload .pt file":
                up = st.file_uploader("Model weights (.pt state_dict)", type=["pt", "pth"])
            else:
                hf_id = st.text_input("Hub id or local folder", value="zoo_traffic/demo_model_B" if traffic else "", placeholder="org/model-name").strip()
                hf_rev = st.text_input("Revision (commit hash, optional)").strip() or None
            steps = st.slider("Trigger-search steps per class", 25, 400, 200 if traffic else 50, 25)   # traffic score was fitted at 200
            aggs = ("zoo_gtsrb/aggregator.joblib",) if dataset == "gtsrb" else ("zoo_traffic/aggregator.joblib",) if traffic else ("zoo_warp/aggregator.joblib", "zoo/aggregator.joblib", "zoo_hard/aggregator.joblib", "zoo_cifar/aggregator.joblib")   # never mix datasets
            with st.expander("Advanced"):
                agg_path = st.text_input("Calibrated aggregator", next((p for p in aggs if os.path.exists(p)), aggs[0]))
                if source != "Upload .pt file":
                    img_dir = st.text_input("Clean images folder (optional)", value="data/traffic_prepared/probe_images" if traffic else "", placeholder="path/to/clean_images").strip()
                    n_ref = st.slider("Clean reference images", 50, 500, 200, 50)
                    st.caption("Reference images come from the folder above, or else the chosen dataset's test images resized to the model's input size.")
                use_cache = st.checkbox("Use resumable trigger cache (.bds_cache)", value=True, help="A cached search has no replay animation in the report.")
                early_exit = st.checkbox("Quick screen (early exit if cheap checks are quiet)", value=False)
            run = st.button("Run security scan  →", type="primary", width="stretch")
            if run and not (up or hf_id): st.warning("Choose a model file or enter a Hugging Face model id first.")
    if run and (up or hf_id):
        body.empty()
        run_scan(body, dataset, arch, steps, agg_path, up, hf_id, hf_rev, n_ref, img_dir, use_cache, early_exit)


# ---------------------------------------------------------------- report
def page_report():
    v = ss.get("view") or ui.sample_view()
    if not v:
        st.markdown(C.header("03", "Reports", "No report yet", "Run a scan to see the verdict, the reconstructed trigger and the evidence."), unsafe_allow_html=True)
        st.button("Start a scan  →", type="primary", on_click=goto, args=("scan",)); return
    l, a, b = st.columns([5, 1.25, 1.1])
    if v.get("kind") == "sample":
        l.markdown('<div class="note" style="margin-top:6px">Sample: a real scan of <b>bd_8</b>, a CIFAR-10 model trained with a known backdoor. '
                   'Run your own scan to replace it.</div>', unsafe_allow_html=True)
    if ss.get("json"): a.download_button("Download JSON", ss.json, f"{v['name']}_report.json", width="stretch")
    b.button("New scan  →", on_click=goto, args=("scan",), width="stretch", type="primary" if v.get("kind") == "sample" else "secondary")
    st.markdown('<div style="height:18px"></div>', unsafe_allow_html=True)
    if v.get("early_exit"):
        st.markdown(C.header("03", "Reports", v["verdict"].capitalize(), "Only the quick checks ran. This is weaker evidence than a full scan."), unsafe_allow_html=True)
        for e in v["evidence"]: st.markdown(f"- **{e['detector']}**: {e['detail']}")
    else:
        ui.render("report", v, ui.report_height(v))


# ---------------------------------------------------------------- benchmarks
def page_bench():
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    suite = c1.selectbox("Zoo suite", list(benchmark_view.SUITES.keys()))
    rerun = c2.button("Run benchmark live", width="stretch")
    benchmark_view.render(suite, rerun)


# ---------------------------------------------------------------- dispatch
if ss.page != "landing": topbar()
{"landing": page_landing, "overview": page_overview, "scan": page_scan, "report": page_report, "bench": page_bench}[ss.page]()
