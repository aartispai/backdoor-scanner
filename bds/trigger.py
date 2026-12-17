"""Stage 3 - trigger reverse-engineering (Neural Cleanse) + MAD anomaly index."""
import torch, torch.nn.functional as F
from .models import predict, amp_ctx

BUDGET = 0.03   # fraction of pixels a trigger may use when we ask "is this class suspiciously easy to hijack?"

def budget_mask(mk, frac=BUDGET):
    flat = mk.flatten(); k = max(1, int(frac * flat.numel()))
    return mk * (mk >= flat.topk(k).values[-1]).float()      # keep only the k strongest mask pixels

def _asr(m, Xv, base, t, mk, pt):
    sel = base != t
    if not sel.any(): return 0.0
    return (predict(m, (1 - mk) * Xv[sel] + mk * pt).argmax(1) == t).float().mean().item()

def mad_index(l1):
    l1 = torch.tensor(l1); med = l1.median(); mad = 1.4826 * (l1 - med).abs().median() + 1e-8
    return ((med - l1) / mad).tolist()          # large positive = suspiciously SMALL mask

def _snap(mp, side=32):
    """Copy of the current mask for the report's replay, at most side x side, as ints 0-99. Read-only."""
    mk = torch.sigmoid(mp.detach().float())
    if mk.shape[-1] > side: mk = F.adaptive_avg_pool2d(mk, side)
    return (mk[0, 0].cpu() * 99).round().int().flatten().tolist()

def snap_steps(steps, frames=20):
    """Which steps to record: dense early, where the mask changes fastest."""
    return sorted({round((k / (frames - 1)) ** 2 * (steps - 1)) for k in range(frames)})

def reverse_trigger(m, X, target, steps=200, bs=128, lam=2e-3, lr=0.1, seed=0, snaps=None):
    g = torch.Generator().manual_seed(seed); dev = next(m.parameters()).device; _, C, H, W = X.shape
    mp = torch.full((1, 1, H, W), -2.0, device=dev, requires_grad=True); pp = torch.zeros(1, C, H, W, device=dev, requires_grad=True)
    opt = torch.optim.Adam([mp, pp], lr=lr, betas=(.5, .9)); lam *= 1024 / (H * W); tgt = torch.full((bs,), target, device=dev)
    rec = set(snap_steps(steps)) if snaps is not None else ()
    if snaps is not None: snaps.append(_snap(mp))
    for i in range(steps):
        x = X[torch.randint(len(X), (bs,), generator=g)].to(dev); mk, pt = torch.sigmoid(mp), torch.sigmoid(pp)
        with amp_ctx(): out = m((1 - mk) * x + mk * pt)
        loss = F.cross_entropy(out.float(), tgt) + lam * mk.sum()
        opt.zero_grad(); loss.backward(); opt.step()
        if i in rec: snaps.append(_snap(mp))
    return torch.sigmoid(mp).detach().cpu()[0], torch.sigmoid(pp).detach().cpu()[0]   # (1,H,W), (C,H,W)

def pick_classes(m, X, max_classes, seed=0):
    """Models with hundreds of classes (e.g. ImageNet): search the classes the model predicts most on clean data
    plus a random sample, instead of all of them. Returns all classes when nc <= max_classes."""
    pred = predict(m, X).argmax(1); nc = predict(m, X[:2]).shape[1]
    if not max_classes or nc <= max_classes: return list(range(nc))
    top = torch.bincount(pred, minlength=nc).argsort(descending=True)[: max_classes // 2].tolist()
    rest = [c for c in torch.randperm(nc, generator=torch.Generator().manual_seed(seed)).tolist() if c not in top]
    return sorted(top + rest[: max_classes - len(top)])

def trigger_search(m, X, steps=200, progress=None, max_classes=None, bs=128, cache=None, record=False):
    """record: also keep mask snapshots per class (for the report's replay); results are identical either way."""
    n = int(.7 * len(X)); Xo, Xv = X[:n], X[n:]; base = predict(m, Xv).argmax(1); classes = pick_classes(m, X, max_classes); nc = len(classes)
    masks, pats, l1, asr, asr_b, snaps = {}, {}, [], [], [], {}
    for j, t in enumerate(classes):
        hit = cache.get(t) if cache else None
        if record and hit is None: snaps[t] = []
        mk, pt = hit if hit is not None else reverse_trigger(m, Xo, t, steps, bs=bs, seed=t, snaps=snaps.get(t))
        if cache and hit is None: cache.put(t, mk, pt)
        masks[t], pats[t] = mk, pt; l1.append(mk.sum().item())
        asr.append(_asr(m, Xv, base, t, mk, pt))                       # unrestricted attack success on FRESH clean inputs
        asr_b.append(_asr(m, Xv, base, t, budget_mask(mk), pt))        # attack success when limited to BUDGET of pixels
        if progress: progress(j + 1, nc)
    an = mad_index(l1); best = classes[max(range(nc), key=lambda i: an[i])]
    return dict(classes=classes, l1=l1, asr=asr, asr_budget=asr_b, anomaly=an, best=best, masks=masks, pats=pats,
                snaps=snaps, snap_steps=[0] + [s + 1 for s in snap_steps(steps)] if record else None)
