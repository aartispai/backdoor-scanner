"""Datasets, trigger injection (BadNets patch / blended) and poisoning."""
import torch, torch.nn.functional as F

def _synthetic(n=4000, nc=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    base = torch.nn.functional.interpolate(torch.rand(nc, 3, 4, 4, generator=g), size=32, mode="bilinear")
    def mk(k):
        y = torch.randint(0, nc, (k,), generator=g)
        return (base[y] + 0.15 * torch.randn(k, 3, 32, 32, generator=g)).clamp(0, 1), y
    return (*mk(n), *mk(n // 4)), nc

def _cifar_split(root, split):
    """CIFAR-10 from a fast Hugging Face mirror (toronto.edu is often very slow), cached as a .pt tensor file."""
    import os, io, urllib.request
    os.makedirs(root, exist_ok=True); cache = os.path.join(root, f"cifar10_{split}.pt")
    if os.path.exists(cache): return torch.load(cache, weights_only=True)
    import pandas as pd, numpy as np
    from PIL import Image
    pq = os.path.join(root, f"cifar10_{split}.parquet")
    if not os.path.exists(pq):
        url = f"https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/{split}-00000-of-00001.parquet"
        urllib.request.urlretrieve(url, pq + ".part"); os.replace(pq + ".part", pq)
    df = pd.read_parquet(pq)
    X = np.stack([np.array(Image.open(io.BytesIO(d["bytes"])).convert("RGB")) for d in df["img"]])
    out = (torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255, torch.tensor(df["label"].values))
    torch.save(out, cache); return out

GTSRB_REPO = "bazyl/GTSRB"      # HF dataset; same label order (ClassId 0-42) as the bazyl/gtsrb-model ViT, so it can be scanned later
GTSRB_CLASSES = ["Speed limit 20", "Speed limit 30", "Speed limit 50", "Speed limit 60", "Speed limit 70", "Speed limit 80",
                 "End of speed limit 80", "Speed limit 100", "Speed limit 120", "No passing", "No passing >3.5t",
                 "Right-of-way at intersection", "Priority road", "Yield", "Stop", "No vehicles", "Vehicles >3.5t prohibited",
                 "No entry", "General caution", "Dangerous curve left", "Dangerous curve right", "Double curve", "Bumpy road",
                 "Slippery road", "Road narrows on right", "Road work", "Traffic signals", "Pedestrians", "Children crossing",
                 "Bicycles crossing", "Beware of ice/snow", "Wild animals crossing", "End of all limits", "Turn right ahead",
                 "Turn left ahead", "Ahead only", "Go straight or right", "Go straight or left", "Keep right", "Keep left",
                 "Roundabout mandatory", "End of no passing", "End of no passing >3.5t"]
_MEM = {}                        # in-process cache: API data is fetched once per process, never written to disk

def _hf_parquet(repo, split):
    """One split of a Hugging Face dataset via the dataset-viewer parquet API, read straight into memory."""
    import io, urllib.request, pandas as pd
    url = f"https://huggingface.co/api/datasets/{repo}/parquet/default/{split}/0.parquet"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "bds-scanner"}), timeout=600) as r:
        return pd.read_parquet(io.BytesIO(r.read()))

def balanced_order(y, seed=0):
    """Permutation that interleaves classes round-robin, so any prefix X[:k*nc] holds ~k images of every class."""
    g = torch.Generator().manual_seed(seed); p = torch.randperm(len(y), generator=g); ys = y[p]
    rank = torch.zeros(len(y), dtype=torch.long)
    for c in ys.unique(): idx = (ys == c).nonzero().squeeze(1); rank[idx] = torch.arange(len(idx))
    return p[torch.argsort(rank * (int(y.max()) + 1) + ys, stable=True)]

def _gtsrb_split(split, size=32, n=None):
    """GTSRB from the HF API at size x size (first n images of the fixed order; None = all). Train is shuffled (the raw
    set is grouped by class); test is class-balanced round-robin, so the scanner's "first n test images" cover all 43 classes.
    The order is computed from labels before decoding, so a small 224px reference set never decodes the whole split."""
    key = ("gtsrb", split, size, n)
    if key in _MEM: return _MEM[key]
    import io, numpy as np
    from PIL import Image
    if ("raw", split) not in _MEM:
        print(f"fetching GTSRB {split} from Hugging Face API ({GTSRB_REPO}) ...", flush=True)
        df = _hf_parquet(GTSRB_REPO, split); _MEM[("raw", split)] = (list(df["Path"]), torch.tensor(df["ClassId"].values, dtype=torch.long))
    imgs, y = _MEM[("raw", split)]
    p = (torch.randperm(len(y), generator=torch.Generator().manual_seed(0)) if split == "train" else balanced_order(y))[:n]
    X = np.stack([np.asarray(Image.open(io.BytesIO(imgs[i]["bytes"])).convert("RGB").resize((size, size), Image.BILINEAR)) for i in p.tolist()])
    _MEM[key] = (torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255, y[p]); return _MEM[key]

def load_dataset(name="cifar10", root="data", size=32, train=True, n_test=None):
    """Returns ((Xtr, ytr, Xte, yte), num_classes); images float in [0,1], NCHW size x size.
    train=False skips the training split (Xtr = ytr = None): scanning only needs clean test images.
    size: GTSRB is decoded straight from the source images at this size (e.g. 224 for HF models); other datasets are resized.
    n_test: keep only the first n_test test images (do this for large sizes: 12.6k GTSRB images at 224px would need ~7.6 GB)."""
    if name == "gtsrb":
        (Xtr, ytr), (Xte, yte) = _gtsrb_split("train", size) if train else (None, None), _gtsrb_split("test", size, n_test)
        return (Xtr, ytr, Xte, yte), 43
    if name == "synthetic": (Xtr, ytr, Xte, yte), nc = _synthetic()
    elif name == "cifar10": (Xtr, ytr), (Xte, yte), nc = _cifar_split(root, "train") if train else (None, None), _cifar_split(root, "test"), 10
    else: raise ValueError(name)
    if not train: Xtr = ytr = None
    if n_test: Xte, yte = Xte[:n_test], yte[:n_test]
    if size != 32:
        rs = lambda X: None if X is None else F.interpolate(X, size=(size, size), mode="bilinear", align_corners=False).clamp(0, 1)
        Xtr, Xte = rs(Xtr), rs(Xte)
    return (Xtr, ytr, Xte, yte), nc

def apply_trigger(x, kind="patch", size=3):
    x = x.clone()
    if kind == "patch":      # BadNets: checkerboard patch near bottom-right corner
        pat = ((torch.arange(size)[:, None] + torch.arange(size)[None]) % 2).float()
        x[:, :, -size - 1:-1, -size - 1:-1] = pat
    elif kind == "blend":    # Blended: fixed noise pattern, alpha=0.2
        n = torch.rand(1, *x.shape[1:], generator=torch.Generator().manual_seed(1234))
        x = 0.8 * x + 0.2 * n
    elif kind == "warp":     # WaNet-style: fixed smooth sub-pixel warp, no visible patch. size = strength
        H, W = x.shape[-2:]; g = torch.Generator().manual_seed(4321)
        flow = F.interpolate(torch.rand(1, 2, 4, 4, generator=g) * 2 - 1, size=(H, W), mode="bicubic", align_corners=True)
        flow = flow / flow.abs().mean() * (size or 3.0) / H
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
        grid = (torch.stack([xs, ys], -1)[None] + flow.permute(0, 2, 3, 1)).clamp(-1, 1)
        x = F.grid_sample(x, grid.expand(len(x), -1, -1, -1), padding_mode="border", align_corners=True).clamp(0, 1)
    return x

def poison(X, y, target, kind="patch", rate=0.1, size=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    cand = (y != target).nonzero().squeeze(1)
    idx = cand[torch.randperm(len(cand), generator=g)[: int(rate * len(X))]]
    X, y = X.clone(), y.clone()
    X[idx] = apply_trigger(X[idx], kind, size); y[idx] = target
    return X, y
