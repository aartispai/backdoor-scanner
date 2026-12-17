"""streamlit run app.py   (Upload Model -> Scan -> Report)"""
import os, tempfile, json, joblib, streamlit as st
from bds.data import load_dataset
from bds.models import load_model
from bds.pipeline import scan_model
from bds.aggregate import heuristic
from bds.report import make_report
from ui import dashboard as ui, theme, extras, benchmark_view

st.set_page_config(page_title="Backdoor Scanner", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")
theme.apply()

page = st.radio("Workspace", ["Model Scanner", "Benchmark Suite"], horizontal=True, label_visibility="collapsed")

with st.sidebar:
    if page == "Benchmark Suite":
        st.markdown('<div class="side-h">Benchmark configuration</div>', unsafe_allow_html=True)
        suite_name = st.selectbox("Zoo suite", list(benchmark_view.SUITES.keys()))
        rerun_bench = st.button("Run benchmark live", type="primary", use_container_width=True)
        st.markdown('<div class="safe">Evaluates held-out cross-zoo, leave-architecture-out, leave-attack-out, and CNN-to-ViT generalization using cached zoo features.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="side-h">Scan configuration</div>', unsafe_allow_html=True)
        dataset = st.selectbox("Clean reference data", ["cifar10", "gtsrb", "synthetic", "traffic"]); arch = st.selectbox("Architecture", ["smallcnn", "resnet18"])
        steps = st.slider("Trigger-search steps / class", 25, 400, 200 if dataset == "traffic" else 50, 25)   # traffic score was fitted at 200
        aggs = ("zoo_gtsrb/aggregator.joblib",) if dataset == "gtsrb" else ("zoo_traffic/aggregator.joblib",) if dataset == "traffic" else ("zoo_warp/aggregator.joblib", "zoo/aggregator.joblib", "zoo_hard/aggregator.joblib")   # never mix datasets
        agg_path = st.text_input("Calibrated aggregator", next((p for p in aggs if os.path.exists(p)), aggs[0]))
        source = st.radio("Model source", ["Upload .pt file", "Hugging Face model"], index=int(dataset == "traffic"), horizontal=True)
        up = hf_id = None
        if source == "Upload .pt file":
            up = st.file_uploader("Model weights (.pt state_dict)", type=["pt", "pth"])
            img_dir = ""
        else:
            hf_id = st.text_input("Hub id or local folder", value="zoo_traffic/demo_model_B" if dataset == "traffic" else "", placeholder="org/model-name").strip()
            hf_rev = st.text_input("Revision (commit hash, optional)").strip() or None
            img_dir = st.text_input("Clean images folder (optional)", value="data/traffic_prepared/probe_images" if dataset == "traffic" else "", placeholder="path/to/clean_images").strip()
            n_ref = st.slider("Clean reference images", 50, 500, 200, 50)
            st.caption("Safetensors only, no remote code. Reference images are the chosen dataset's test images resized to the model's input size (or loaded from the optional folder).")
        use_cache = st.checkbox("Use resumable trigger cache (.bds_cache)", value=True)
        early_exit = st.checkbox("Quick screen (early exit if cheap checks are quiet)", value=False)
        run = st.button("Run security scan", type="primary", use_container_width=True)
        st.markdown('<div class="safe">Loaded with weights_only=True, so a booby-trapped pickle cannot execute code during the scan.</div>', unsafe_allow_html=True)
        if run and not (up or hf_id): st.warning("Choose a model file or enter a Hugging Face model id first.")

if page == "Benchmark Suite":
    benchmark_view.render(suite_name, rerun_bench)
    st.stop()

slot = st.empty()
if run and (up or hf_id):
    cur = {"stage": -1}; max_classes = None
    if up:
        name = up.name.rsplit(".", 1)[0]; ui.render(slot, ui.scanning_view(dataset, arch, name))
        path = os.path.join(tempfile.mkdtemp(), up.name)
        with open(path, "wb") as f_up: f_up.write(up.getbuffer())
        (_, _, Xte, yte), nc = load_dataset(dataset, train=False); n = 860 if dataset == "gtsrb" else 500; Xs, ys = Xte[:n], yte[:n]   # = zoo scan-set size
        try: model = load_model(path, arch, nc)
        except BaseException as e: st.error(f"Could not load '{up.name}' as {arch} ({nc} classes): {e}"); st.stop()
    else:
        from bds.hf import load_hf_model, image_folder
        name = hf_id.rstrip("/").replace("\\", "/").split("/")[-1]; ui.render(slot, ui.scanning_view(dataset, "loading model", name))
        try: model, info = load_hf_model(hf_id, hf_rev)
        except BaseException as e: st.error(f"Could not load '{hf_id}': {e}"); st.stop()
        arch, nc, sz = info["arch"], info["num_labels"], info["size"]; max_classes = 50 if nc > 50 else None
        if img_dir:
            try: Xs = image_folder(img_dir, sz, n_ref)
            except BaseException as e: st.error(f"Could not load images from '{img_dir}': {e}"); st.stop()
        else:
            (_, _, Xs, _), _ = load_dataset(dataset, size=sz, train=False, n_test=n_ref)
        ys = None
    def prog(stage, f):
        i = ui.stage_index(stage)
        if i is not None and i != cur["stage"]: cur["stage"] = i; ui.render(slot, ui.scanning_view(dataset, arch, name, i, nc, n_scan=len(Xs)))
    res = scan_model(model, Xs, ys, steps, prog, max_classes, cache_dir=".bds_cache" if use_cache else None, early_exit=early_exit)
    if res.get("early_exit"): prob, mode = None, "quick screen (no aggregation)"
    elif os.path.exists(agg_path): prob, mode = joblib.load(agg_path).prob(res["features"]), "calibrated ensemble"
    else: prob, mode = heuristic(res["features"]), "uncalibrated heuristic"
    rep = make_report(name, res, prob, mode, tempfile.mkdtemp())
    try: ex = None if res.get("early_exit") else extras.compute(model, Xs, res)       # optional data for the 3D views; never blocks the report
    except Exception: ex = None
    st.session_state["view"] = ui.done_view(name, res, rep, prob, mode, dataset, arch, ex, n_scan=len(Xs))
    st.session_state["json"] = json.dumps({k: v for k, v in rep.items() if k != "trigger_png"}, indent=1)
view = st.session_state.get("view")
ui.render(slot, view or ui.sample_view(dataset, arch) or ui.idle_view(dataset, arch))
if st.session_state.get("json"): st.download_button("Download JSON report", st.session_state["json"], "report.json")
