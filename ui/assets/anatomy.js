/* Line-art isometric drawing of the scanned network: input image, layer slabs, output classes.
   Anatomy(canvas, {arch, nc, target, classes, trigger, dataset}) -> {show(scene), labels(on)}
   Each scene sets how strongly each part is drawn; parts outside the scene fade back, like a technical drawing. */
function Anatomy(cv, o) {
  o = o || {};
  // [name, side (spatial size, drawn as y and z), thickness (channels, drawn along x)]; vectors are thin and tall
  const SPEC = {
    smallcnn: [["Conv 3→32", 48, 7], ["Conv 32→32", 48, 7], ["Conv 32→64", 34, 12], ["Conv 64→64", 24, 12], ["Pool · 64", 0, 4, 40], ["FC 128", 0, 4, 54]],
    resnet18: [["Stem", 48, 7], ["Layer 1a", 46, 8], ["Layer 1b", 46, 8], ["Layer 2a", 34, 11], ["Layer 2b", 34, 11], ["Layer 3a", 24, 14],
      ["Layer 3b", 24, 14], ["Layer 4a", 16, 18], ["Layer 4b", 16, 18], ["Pool · 512", 0, 4, 46], ["FC", 0, 4, 34]]
  };
  const L = (SPEC[o.arch] || (o.arch && /vit|deit|swin|transformer/i.test(o.arch) ?
    Array.from({ length: 8 }, (_, i) => [i ? `Block ${i}` : "Patch embed", 30, 6]).concat([["Head", 0, 4, 40]]) : SPEC.smallcnn))
    .map(l => ({ name: l[0], b: l[1] || 5, h: l[1] || l[3], t: l[2] }));
  const NL = L.length, ZC = 30, GAP0 = NL > 8 ? 9 : 15;
  const NC = o.nc || 10, SHOWN = Math.min(NC, 43), GAP = Math.min(8, 96 / SHOWN);
  const tgt = o.target == null ? null : Math.min(o.target, SHOWN - 1);
  const ctx = cv.getContext("2d"), REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const INK = "38,34,28", RUST = "156,58,33", PAPER = "#F4E2BC";
  const iso = (x, y, z) => [x * .95 - y * .45, x * .2 + y * .38 - z];
  let W = 0, H = 0, SC = 1, OX = 0, OY = 0;
  const S = { inp: 1, out: 1, slab: L.map(() => 1), ex: 0, trig: 0, warp: 0, rand: 0, path: .5, tgt: 0, lab: 1 };
  let T = JSON.parse(JSON.stringify(S)), labelSet = [];

  const xs = ex => { const g = GAP0 * (1 + 1.25 * ex); let x = 2; return L.map((l, i) => { x += (i ? L[i - 1].t / 2 : 0) + g + l.t / 2; return x; }); };
  const outX = ex => { const X = xs(ex); return X[NL - 1] + L[NL - 1].t / 2 + GAP0 * (1 + 1.25 * ex) + 18; };
  const inp = { b: 52, h: 52 };
  const P = (x, y, z) => { const q = iso(x, y, z); return [OX + q[0] * SC, OY + q[1] * SC]; };
  const rgba = (c, a) => `rgba(${c},${Math.max(0, Math.min(1, a)).toFixed(3)})`;

  function fit() {
    const r = cv.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2);
    W = r.width; H = r.height; cv.width = W * dpr; cv.height = H * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const pts = [], ex = o.fitEx == null ? 1 : o.fitEx, X = xs(ex);
    for (const dy of [-inp.b / 2, inp.b / 2]) for (const z of [ZC - inp.h / 2, ZC + inp.h / 2]) pts.push(iso(0, dy, z));
    L.forEach((l, i) => { for (const dx of [-l.t / 2, l.t / 2]) for (const dy of [-l.b / 2, l.b / 2]) for (const z of [ZC - l.h / 2, ZC + l.h / 2]) pts.push(iso(X[i] + dx, dy, z)); });
    for (const k of [0, SHOWN - 1]) pts.push(iso(outX(ex), (k - (SHOWN - 1) / 2) * GAP, ZC));
    const px = pts.map(p => p[0]), py = pts.map(p => p[1]), x0 = Math.min(...px), y0 = Math.min(...py), bw = Math.max(...px) - x0, bh = Math.max(...py) - y0;
    const pad = o.pad || [96, 60, 70, 60];                    // top right bottom left
    SC = Math.min((W - pad[1] - pad[3]) / bw, (H - pad[0] - pad[2]) / bh);
    OX = pad[3] + (W - pad[1] - pad[3] - bw * SC) / 2 - x0 * SC; OY = pad[0] + (H - pad[0] - pad[2] - bh * SC) / 2 - y0 * SC;
  }

  function poly(pts, fill, stroke, lw) {
    ctx.beginPath(); pts.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = lw || 1; ctx.stroke(); }
  }
  function line(a, b, c, lw) { ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.strokeStyle = c; ctx.lineWidth = lw || 1; ctx.stroke(); }

  function slab(x, l, f) {
    const x0 = x - l.t / 2, x1 = x + l.t / 2, y0 = -l.b / 2, y1 = l.b / 2, z0 = ZC - l.h / 2, z1 = ZC + l.h / 2, al = .16 + .84 * f, mesh = rgba(INK, al * .4);
    const top = [P(x0, y0, z1), P(x1, y0, z1), P(x1, y1, z1), P(x0, y1, z1)], right = [P(x1, y0, z0), P(x1, y1, z0), P(x1, y1, z1), P(x1, y0, z1)],
      front = [P(x0, y1, z0), P(x1, y1, z0), P(x1, y1, z1), P(x0, y1, z1)];
    poly(right, PAPER); poly(front, "#EAD3A2"); poly(top, "#EFDAAE");
    const nb = Math.max(2, Math.round(l.b / 6)), nh = Math.max(2, Math.round(l.h / 6)), nt = Math.max(1, Math.round(l.t / 3.5));
    for (let k = 1; k < nb; k++) { const y = y0 + k * l.b / nb; line(P(x1, y, z0), P(x1, y, z1), mesh, .6); line(P(x0, y, z1), P(x1, y, z1), mesh, .6); }
    for (let k = 1; k < nh; k++) { const z = z0 + k * l.h / nh; line(P(x1, y0, z), P(x1, y1, z), mesh, .6); line(P(x0, y1, z), P(x1, y1, z), mesh, .6); }
    for (let k = 1; k < nt; k++) { const xx = x0 + k * l.t / nt; line(P(xx, y1, z0), P(xx, y1, z1), mesh, .5); line(P(xx, y0, z1), P(xx, y1, z1), mesh, .5); }
    [top, right, front].forEach(f2 => poly(f2, null, rgba(INK, al), 1.05));
  }

  let patchAt = [12, 12], patchT = 0;
  function plate(t) {
    const f = S.inp, al = .16 + .84 * f, b = inp.b / 2, h = inp.h, Z0 = ZC - h / 2, G = 16;
    const tl = P(0, b, Z0 + h), tr = P(0, -b, Z0 + h), bl = P(0, b, Z0), br = P(0, -b, Z0);
    poly([tl, tr, br, bl], PAPER, null);
    // cells in plate space: u along the image's x, v down
    const cell = (u, v, du, dv, fill) => {
      const q = (uu, vv) => [tl[0] + (tr[0] - tl[0]) * uu + (bl[0] - tl[0]) * vv, tl[1] + (tr[1] - tl[1]) * uu + (bl[1] - tl[1]) * vv];
      poly([q(u, v), q(u + du, v), q(u + du, v + dv), q(u, v + dv)], fill, null);
    };
    const tr2 = o.trigger;
    if (S.trig > .02 && tr2 && tr2.mask) {
      const w = tr2.w, hh = tr2.h, bw = Math.ceil(w / G), bh = Math.ceil(hh / G);
      for (let r = 0; r < G; r++) for (let c = 0; c < G; c++) {
        let m = 0; for (let yy = r * bh; yy < Math.min(hh, (r + 1) * bh); yy++) for (let xx = c * bw; xx < Math.min(w, (c + 1) * bw); xx++) m = Math.max(m, tr2.mask[yy * w + xx]);
        if (m > .2) cell(c / G, r / G, 1 / G, 1 / G, rgba(RUST, S.trig * (.25 + .75 * m)));
      }
    } else if (S.trig > .02 || S.rand > .02) {
      if (S.rand > .02 && t - patchT > .7) { patchT = t; patchAt = [Math.floor(Math.random() * 13), Math.floor(Math.random() * 13)]; }
      const pa = S.rand > S.trig ? patchAt : [12, 12], a = Math.max(S.trig, S.rand);
      for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) cell((pa[0] + c) / G, (pa[1] + r) / G, 1 / G, 1 / G, rgba(RUST, a * ((r + c) % 2 ? .55 : .95)));
    }
    const g = rgba(INK, al * .32);
    for (let k = 1; k < G; k++) {
      if (S.warp > .02) {
        ctx.beginPath();
        for (let j = 0; j <= 24; j++) { const yy = b - j * inp.b / 24, z = Z0 + k * h / G + Math.sin(t * 2.2 + j * .55 + k * .9) * 2.2 * S.warp, q = P(0, yy, z); j ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]); }
        ctx.strokeStyle = g; ctx.lineWidth = .6; ctx.stroke();
      } else line(P(0, b, Z0 + k * h / G), P(0, -b, Z0 + k * h / G), g, .6);
      line(P(0, b - k * inp.b / G, Z0), P(0, b - k * inp.b / G, Z0 + h), g, .6);
    }
    poly([tl, tr, br, bl], null, rgba(INK, al), 1.15);
  }

  function frame(ts) {
    const t = ts / 1000, k = REDUCED ? 1 : .075;
    for (const key of ["inp", "out", "ex", "trig", "warp", "rand", "path", "tgt", "lab"]) S[key] += (T[key] - S[key]) * k;
    S.slab = S.slab.map((v, i) => v + (T.slab[i] - v) * k);
    ctx.clearRect(0, 0, W, H);
    const X = xs(S.ex), OXp = outX(S.ex);
    // ground lines, very faint
    for (let j = -4; j <= 4; j++) line(P(-20, j * 12, ZC - 34), P(OXp + 24, j * 12, ZC - 34), "rgba(38,34,28,.06)", 1);
    // signal path (dashed), drawn first so the slabs cover it
    const path = [[0, 0, ZC]].concat(X.map(x => [x, 0, ZC]), [[OXp - 10, 0, ZC]]);
    ctx.setLineDash([3, 4]);
    for (let i = 0; i < path.length - 1; i++) line(P(...path[i]), P(...path[i + 1]), rgba(INK, .18 + .4 * S.path), 1);
    ctx.setLineDash([]);
    plate(t);
    L.forEach((l, i) => slab(X[i], l, S.slab[i]));
    // fan-out to outputs
    const last = P(OXp - 10, 0, ZC);
    for (let i = 0; i < SHOWN; i++) {
      const p = P(OXp, (i - (SHOWN - 1) / 2) * GAP, ZC), isT = tgt === i && S.tgt > .02, al = .14 + .66 * S.out;
      line(last, p, isT ? rgba(RUST, .25 + .7 * S.tgt) : rgba(INK, al * .35), isT ? 1.2 : .7);
    }
    for (let i = 0; i < SHOWN; i++) {
      const p = P(OXp, (i - (SHOWN - 1) / 2) * GAP, ZC), isT = tgt === i && S.tgt > .02, al = .16 + .84 * S.out, r = SHOWN > 20 ? 2.3 : 3.3;
      ctx.beginPath(); ctx.arc(p[0], p[1], isT ? r + 1.4 : r, 0, 7); ctx.fillStyle = isT ? rgba(RUST, .2 + .8 * S.tgt) : PAPER; ctx.fill();
      ctx.strokeStyle = isT ? rgba(RUST, 1) : rgba(INK, al); ctx.lineWidth = 1; ctx.stroke();
      if (isT && !REDUCED) { const rr = r + 3 + ((t * 9) % 12); ctx.beginPath(); ctx.arc(p[0], p[1], rr, 0, 7); ctx.strokeStyle = rgba(RUST, S.tgt * (1 - (rr - r - 3) / 12) * .7); ctx.stroke(); }
    }
    // a single pulse walking the signal path
    if (S.path > .05) {
      const u = REDUCED ? .5 : (t * .12) % 1, segs = path.length - 1, f = u * segs, i = Math.min(segs - 1, Math.floor(f)), fr = f - i,
        a = path[i], b = path[i + 1], q = P(a[0] + (b[0] - a[0]) * fr, a[1] + (b[1] - a[1]) * fr, a[2] + (b[2] - a[2]) * fr);
      ctx.beginPath(); ctx.arc(q[0], q[1], 2.6, 0, 7); ctx.fillStyle = rgba(INK, .9 * S.path); ctx.fill();
    }
    drawLabels(X, OXp);
    requestAnimationFrame(frame);
  }

  function drawLabels(X, OXp) {
    if (S.lab < .02) return;
    ctx.font = '13.5px "Syne Mono", ui-monospace, monospace'; ctx.textBaseline = "middle";
    labelSet.forEach((lb, n) => {
      let a;
      if (lb.at === "in") a = P(0, -inp.b / 2 + 6, ZC + inp.h / 2);
      else if (lb.at === "out") a = P(OXp, tgt != null && lb.target ? (tgt - (SHOWN - 1) / 2) * GAP : -(SHOWN - 1) / 2 * GAP, ZC);
      else { const i = Math.max(0, Math.min(NL - 1, lb.at)), l = L[i]; a = lb.up === false ? P(X[i], l.b / 2, ZC - l.h / 2) : P(X[i] - l.t / 2, -l.b / 2, ZC + l.h / 2); }
      const up = lb.up !== false, y = up ? Math.max(18, a[1] - (lb.len || 64)) : Math.min(H - 18, a[1] + (lb.len || 64)), al = S.lab * (lb.alpha || 1);
      line(a, [a[0], y], rgba(INK, .55 * al), .8);
      ctx.beginPath(); ctx.arc(a[0], a[1], 2.4, 0, 7); ctx.fillStyle = PAPER; ctx.fill(); ctx.strokeStyle = rgba(lb.rust ? RUST : INK, al); ctx.lineWidth = 1; ctx.stroke();
      const tx = a[0] + 8, txt = lb.text, sub = lb.sub || "";
      const tw = Math.max(ctx.measureText(txt).width, ctx.measureText(sub).width), x = Math.min(tx, W - tw - 12);
      ctx.fillStyle = rgba(INK, al); ctx.fillText(txt, x, y - (sub ? 8 : 0));
      if (sub) { ctx.fillStyle = rgba("98,88,74", al); ctx.fillText(sub, x, y + 9); }
      line([a[0], y], [x - 3, y], rgba(INK, .55 * al), .8);
    });
  }

  const cls = i => o.classes && o.classes[i] ? `${i} · ${o.classes[i]}` : `class ${i}`;
  const mid = Math.floor(NL * .55), late = i => i >= Math.floor(NL * .45);
  const SCENES = {
    model: { inp: 1, out: 1, slab: () => 1, ex: 0, path: .5 },
    exploded: { inp: 1, out: 1, slab: () => 1, ex: 1, path: .35 },
    behavioural: { inp: 1, out: 1, slab: () => .1, ex: .4, rand: 1, path: .8 },
    activation: { inp: .15, out: .15, slab: i => late(i) ? 1 : .15, ex: .8, path: .2 },
    trigger: { inp: 1, out: 1, slab: () => .35, ex: .4, trig: 1, tgt: 1, path: 1 },
    warp: { inp: 1, out: .6, slab: () => .35, ex: .4, warp: 1, tgt: .6, path: 1 },
    retest: { inp: .9, out: .9, slab: () => .85, ex: .2, trig: 1, tgt: 1, path: 1 },
    verdict: { inp: .12, out: 1, slab: i => i >= NL - 2 ? 1 : .12, ex: .4, tgt: 1, path: .2 },
    report: { inp: 1, out: 1, slab: () => .55, ex: .35, trig: 1, tgt: 1, path: 1 }
  };
  const LABELS = {
    model: [{ at: "in", text: "Input image", sub: `${o.dataset || "reference"} · ${o.size || "32×32"}` }, { at: mid, text: `${NL} layers`, sub: o.arch || "", up: false }, { at: "out", text: `${NC} classes`, sub: "output" }],
    exploded: [{ at: 0, text: L[0].name, sub: "first layer" }, { at: mid, text: L[mid].name, up: false }, { at: NL - 1, text: L[NL - 1].name, sub: "classifier" }],
    behavioural: [{ at: "in", text: "Random patches", sub: "stamped, then blended", rust: true }, { at: "out", text: "Class skew", sub: "do outputs collapse?" }],
    activation: [{ at: mid, text: "Hidden channels", sub: "stimulated one by one" }, { at: NL - 2, text: "Penultimate layer", sub: "spectral split", up: false }],
    trigger: [{ at: "in", text: "Smallest mask", sub: "searched per class", rust: true }, { at: "out", text: tgt != null ? cls(o.target) : "Each class in turn", sub: "target", target: true, rust: tgt != null }],
    warp: [{ at: "in", text: "Smooth warp", sub: "no visible patch" }, { at: "out", text: "Each class in turn", sub: "target" }],
    retest: [{ at: "in", text: "Best candidate", sub: "fresh clean images", rust: true }, { at: mid, text: "Full network", up: false }],
    verdict: [{ at: NL - 1, text: "Evidence", sub: "10 features" }, { at: "out", text: "P(backdoor)", sub: "calibrated", target: true }],
    report: [{ at: "in", text: "Reconstructed trigger", sub: o.maskPct != null ? `${o.maskPct.toFixed(1)}% of pixels` : "", rust: true },
      { at: mid, text: o.arch || "", sub: `${NL} layers shown`, up: false }, { at: "out", text: tgt != null ? cls(o.target) : "output", sub: "suspected target", target: true, rust: true }]
  };
  function show(name) {
    const s = SCENES[name] || SCENES.model;
    T = { inp: s.inp, out: s.out, slab: L.map((_, i) => s.slab(i)), ex: s.ex, trig: s.trig || 0, warp: s.warp || 0, rand: s.rand || 0, path: s.path, tgt: s.tgt || 0, lab: 1 };
    labelSet = (o.labels === false) ? [] : (LABELS[name] || []);
    S.lab = 0;
  }
  fit(); show(o.scene || "model");
  Object.assign(S, JSON.parse(JSON.stringify(T))); S.lab = 0;
  if (window.ResizeObserver) new ResizeObserver(fit).observe(cv); else addEventListener("resize", fit);
  const go = () => requestAnimationFrame(frame);
  document.fonts && document.fonts.ready ? document.fonts.ready.then(go) : go();
  return { show, layers: L };
}
