"""python run.py STAGE TAG OUT     stages, in order: pass1 select pass2 | (agents explain and write) | score ; part3 (TAG qwen3-8b)"""
import json, sys
from pathlib import Path
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_grad_enabled(False)
HERE = Path(__file__).resolve().parent; STUDY = HERE.parent
REV = {"qwen3-32b": ("Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"),
       "qwen3-8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"), "tiny": ("Qwen/Qwen3-0.6B", None)}
DEV = "cuda" if torch.cuda.is_available() else "cpu"
BS, T = (4, 512) if DEV == "cuda" else (4, 128)
Z = torch.zeros((), device=DEV)
works = lambda: [json.loads(x) for x in open(STUDY / "data/corpus.jsonl")]


class Probe:
    """Calls fn(layer, h, gate_open, ok) for every layer: h = silu(gate) * up, the input to down_proj, [batch, tokens, H].
    ok marks usable tokens: real, not position 0, not an attention sink (residual norm > 10x the passage median)."""
    def __init__(self, tag):
        repo, rev = REV[tag]
        self.tok = AutoTokenizer.from_pretrained(repo, revision=rev)
        self.m = AutoModelForCausalLM.from_pretrained(repo, revision=rev, dtype=torch.bfloat16 if DEV == "cuda" else torch.float32).to(DEV).eval()
        self.L, self.H = len(self.m.model.layers), self.m.config.intermediate_size
        self.N, self.g, self.sink = self.L * self.H, {}, {}
        for i, l in enumerate(self.m.model.layers):
            l.register_forward_pre_hook(lambda m, a, kw, i=i: self.mark(i, a[0] if a else kw["hidden_states"]), with_kwargs=True)
            l.mlp.gate_proj.register_forward_hook(lambda m, a, o, i=i: self.g.__setitem__(i, o > 0))
            l.mlp.down_proj.register_forward_pre_hook(lambda m, a, i=i: self.use(i, a[0]))

    def mark(self, i, x):
        n = x.float().norm(dim=-1)
        self.sink[i] = n > 10 * torch.nanmedian(torch.where(self.valid, n, torch.nan), dim=1).values[:, None]

    def use(self, i, h):
        ok = self.valid & ~self.sink[i]; ok[:, 0] = False
        self.fn(i, h.float(), self.g[i], ok)

    def forward(self, id_lists, fn):
        w = max(map(len, id_lists))
        ids = torch.zeros((len(id_lists), w), dtype=torch.long, device=DEV); self.valid = torch.zeros_like(ids, dtype=torch.bool)
        for r, x in enumerate(id_lists):
            ids[r, :len(x)] = torch.tensor(x, device=DEV); self.valid[r, :len(x)] = True
        self.fn = fn
        self.m.model(input_ids=ids, attention_mask=self.valid.long(), use_cache=False)

    def encode(self, texts):
        return [self.tok(t, add_special_tokens=True, truncation=True, max_length=T)["input_ids"] for t in texts]


def broad(OUT):
    """The public text sample, made once and saved: English web, six other languages, code."""
    p = OUT / "broad.jsonl"
    if not p.exists():
        from datasets import load_dataset
        out = []
        def take(name, conf, n, key):
            k = 0
            for r in load_dataset(name, conf, split="train", streaming=True):
                if len(r[key]) > 200: out.append(r[key][:4000]); k += 1
                if k >= n: break
            print(name, conf, k, flush=True)
        take("HuggingFaceFW/fineweb", "sample-10BT", 6000, "text")
        for l in ("cmn_Hani", "rus_Cyrl", "spa_Latn", "fra_Latn", "deu_Latn", "jpn_Jpan"):
            take("HuggingFaceFW/fineweb-2", l, 600, "text")
        take("codeparrot/codeparrot-clean-valid", None, 1500, "content")
        open(p, "w").write("".join(json.dumps(dict(text=t)) + "\n" for t in out))
    return [json.loads(x)["text"] for x in open(p)]


def pool(OUT):
    """Passages the explanations may come from: the broad sample plus every Batman-corpus work in ~1,500-character pieces."""
    out = [("broad", t) for t in broad(OUT)]
    for w in works():
        cur = ""
        for s in w["sentences"] + [None]:
            if s is None or len(cur) + len(s) > 1500:
                if cur: out.append((w["group"], cur))
                cur = ""
            if s: cur = (cur + " " + s).strip()
    return out


def spans_of(tok, sentences):
    text, cs = "", []
    for s in sentences:
        text += " " if text else ""
        cs.append((len(text), len(text) + len(s))); text += s
    e = tok(text, return_offsets_mapping=True, add_special_tokens=True)
    sp = [[i for i, (a, b) in enumerate(e["offset_mapping"]) if b > a and a < y and b > x and i > 0] for x, y in cs]
    return e["input_ids"], [(t[0], t[-1] + 1) for t in sp]


def pass1(P, OUT):
    L, H, N = P.L, P.H, P.N
    n = sum(len(w["sentences"]) for w in works())
    mm = {k: np.lib.format.open_memmap(OUT / f"bat_{k}.npy", mode="w+", dtype=np.float16, shape=(n, N)) for k in ("pos", "neg")}
    sw, row = [], 0
    for k_w, w in enumerate(works()):                                # gate-open sentence maxima, whole documents as in extract.py
        ids, sp = spans_of(P.tok, w["sentences"]); B = {}
        def fn(i, h, g, ok):
            hh = torch.where(g & ok[..., None], h, Z)[0]
            B[i] = [(hh[a:b].amax(0).clamp(0, 65000).half(), (-hh[a:b]).amax(0).clamp(0, 65000).half()) for a, b in sp]
        P.forward([ids], fn)
        for k in range(len(sp)):
            for j, nm in enumerate(("pos", "neg")):
                mm[nm][row] = torch.cat([B[i][k][j] for i in range(L)]).cpu().numpy()
            row += 1
        sw += [w["id"]] * len(sp)
    B.clear(); torch.cuda.empty_cache() if DEV == "cuda" else None
    print("batman done", flush=True)
    mx = torch.zeros((2, N), device=DEV); sq = torch.zeros(N, dtype=torch.float64, device=DEV); cnt = [0]
    def fn(i, h, g, ok):
        s = slice(i * H, (i + 1) * H); o = ok[..., None]
        hh = torch.where(g & o, h, Z).flatten(0, 1)
        mx[0, s] = torch.maximum(mx[0, s], hh.amax(0).clamp(min=0)); mx[1, s] = torch.maximum(mx[1, s], (-hh).amax(0).clamp(min=0))
        sq[s] += (torch.where(o, h, Z) ** 2).flatten(0, 1).sum(0).double()
        if i == 0: cnt[0] += int(ok.sum())
    e = sorted(P.encode(broad(OUT)), key=len)
    for s in range(0, len(e), BS):
        P.forward(e[s:s + BS], fn)
        if s % (BS * 200) == 0: print("broad", s, len(e), cnt[0], flush=True)
    np.save(OUT / "mx.npy", mx.cpu().numpy()); np.save(OUT / "rms.npy", np.sqrt(sq.cpu().numpy() / max(cnt[0], 1)).astype(np.float32))
    json.dump(dict(sent_work=sw, tokens=cnt[0], docs=len(e), L=L, H=H), open(OUT / "pass1.json", "w")); print("PASS1_DONE", cnt[0], flush=True)


def select(OUT, n_units=32, min_works=29):
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    meta = json.load(open(OUT / "pass1.json")); H = meta["H"]; N = meta["L"] * H
    W = works(); grp = np.array([w["group"] for w in W]); sw = np.array(meta["sent_work"])
    ids = [w["id"] for w in W]; bat = np.where(grp == "batman")[0]; base = np.where(grp == "baseline")[0]
    cand, info = [], {}
    for p, nm in enumerate(("pos", "neg")):
        X = np.load(OUT / f"bat_{nm}.npy", mmap_mode="r")
        for c in range(0, N, 65536):
            b = np.array(X[:, c:c + 65536], np.float32)
            S = np.stack([np.partition(b[sw == i], -min(3, (sw == i).sum()), axis=0)[-min(3, (sw == i).sum()):].mean(0) for i in ids])
            thr = np.sort(S[base], 0)[-2]
            spread = thr - np.median(S[base], 0) + 1e-6
            nb = (S[bat] > thr).sum(0)
            st = ((S[bat] - thr) / spread).clip(min=0).mean(0)
            for j in np.where(nb >= min_works)[0]:
                u = int(p * N + c + j); cand.append(u); info[u] = (int(nb[j]), float(st[j]))
    cand.sort(key=lambda u: -info[u][1])
    print("candidates in >=", min_works, "works:", len(cand), flush=True)
    cand = cand[:6000]
    if not cand:
        raise SystemExit("no candidates")
    pr = np.stack([np.load(OUT / f"bat_{'pos' if u < N else 'neg'}.npy", mmap_mode="r")[:, u % N] for u in cand], 1).astype(np.float32)
    q = (pr - pr.mean(0)) / (pr.std(0) + 1e-6); D = np.clip(1 - q.T @ q / len(q), 0, 2); np.fill_diagonal(D, 0)
    fam = fcluster(linkage(squareform(D, checks=False), "average"), t=.5, criterion="distance") if len(cand) > 1 else np.ones(1)
    reps = [cand[np.where(fam == f)[0][0]] for f in np.unique(fam)]
    reps.sort(key=lambda u: (-info[u][0], -info[u][1])); fams = len(reps); reps = reps[:n_units]
    mx = np.load(OUT / "mx.npy"); rng = np.random.default_rng(3)
    flat = np.concatenate([np.maximum(mx[0], 0), np.maximum(mx[1], 0)])
    units, used = [], set(reps)
    un = lambda u: dict(layer=int((u % N) // H), index=int((u % N) % H), sign=1 if u < N else -1)
    for r, u in enumerate(reps):
        lay = (u % N) // H
        lo = (u // N) * N + lay * H
        lm, t = flat[lo:lo + H], max(flat[u], 1e-6)
        near = [int(lo + j) for j in np.argsort(np.abs(np.log(np.maximum(lm, 1e-6)) - np.log(t)))[:200] if lo + j not in used]
        v = int(rng.choice(near)); used.add(v)
        units += [dict(group="batman", kind="pole", unit=u, n_batman=info[u][0], strength=info[u][1], **un(u)),
                  dict(group="random_pole", kind="pole", unit=v, pair=u, **un(v)),
                  dict(group="random_direction", kind="dir", layer=int(lay), seed=5000 + r, pair=u, sign=1)]
    for x in json.load(open(HERE / "data/gallery_sample.json")):
        if x["written"]:
            units.append(dict(group="gallery", kind="pole", id=x["id"], layer=x["L"], index=x["N"], sign=1, published_peak=x["published_peak"]))
    for k, x in enumerate(units):
        x["uid"] = k
    order = [u for u in units if u["group"] != "gallery"]
    rng.shuffle(order)
    for k, u in enumerate(order):
        u["blind"] = f"U{k:03d}"
    json.dump(dict(families=fams, candidates=len(cand), units=units), open(OUT / "units.json", "w"), indent=0)
    print("SELECT_DONE", len(units), "families", fams)


def direction_weights(units, OUT, H, L):
    """{uid: float32[H]} for random directions: Gaussian, each channel divided by its RMS on the sample, then unit length."""
    rms = np.load(OUT / "rms.npy"); out = {}
    for u in units:
        if u["kind"] == "dir":
            g = np.random.default_rng(u["seed"]).standard_normal(H) / np.maximum(rms[u["layer"] * H:(u["layer"] + 1) * H], 1e-3)
            out[u["uid"]] = (g / np.linalg.norm(g)).astype(np.float32)
    return out


def make_reader(P, OUT, units):
    """[(uid, layer, fn(h, gate, ok) -> [batch, tokens] signed, gated value)]; also the ungated value for poles."""
    dirs = direction_weights(units, OUT, P.H, P.L)
    by = {}
    for u in units:
        by.setdefault(u["layer"], []).append(u)
    def collect(fn_each):
        def fn(i, h, g, ok):
            for u in by.get(i, []):
                if u["kind"] == "dir":
                    v = h @ torch.tensor(dirs[u["uid"]], device=DEV) * u["sign"]
                    fn_each(u, torch.where(ok, v, torch.full((), -1e9, device=DEV)), v)
                else:
                    v = h[..., u["index"]] * u["sign"]
                    fn_each(u, torch.where(ok & g[..., u["index"]], v, torch.full((), -1e9, device=DEV)), torch.where(ok, v, torch.full((), -1e9, device=DEV)))
        return fn
    return collect


def pass2(P, OUT):
    U = json.load(open(OUT / "units.json"))["units"]; PO = pool(OUT); e = P.encode([t for _, t in PO])
    order = sorted(range(len(e)), key=lambda i: len(e[i])); n_u = len(U)
    best = {u["uid"]: [] for u in U}; anyg = {u["uid"]: 0. for u in U}; cur = []
    coll = make_reader(P, OUT, U)
    def each(u, gated, ungated):
        v, p = gated.max(1)
        for b, d in enumerate(cur):
            best[u["uid"]].append((float(v[b]), d, int(p[b])))
        anyg[u["uid"]] = max(anyg[u["uid"]], float(ungated.max()))
    for s in range(0, len(order), BS):
        cur[:] = order[s:s + BS]
        P.forward([e[i] for i in cur], coll(each))
    out = {}
    for u in U:
        top = sorted(best[u["uid"]], reverse=True)[:14]
        rows = []
        for v, d, p in top:
            ids = e[d]; a, b = max(0, p - 60), min(len(ids), p + 26)
            rows.append(dict(value=v, group=PO[d][0], text=P.tok.decode(ids[a:p]) + "«" + P.tok.decode([ids[p]]) + "»" + P.tok.decode(ids[p + 1:b])))
        out[u["uid"]] = dict(top=rows, ref=top[0][0], ref_ungated=anyg[u["uid"]])
    json.dump(out, open(OUT / "top.json", "w"), ensure_ascii=False); print("PASS2_DONE")


def score(P, OUT, texts_file):
    """texts_file: {key: text}. Writes scores.npz: gated and ungated maxima [texts, units], 0 floor."""
    U = json.load(open(OUT / "units.json"))["units"]; D = json.load(open(texts_file)); keys = list(D)
    G = np.zeros((len(keys), len(U)), np.float32); A = np.zeros_like(G); cur = []
    coll = make_reader(P, OUT, U)
    def each(u, gated, ungated):
        for b, d in enumerate(cur):
            G[d, u["uid"]] = max(0, float(gated[b].max())); A[d, u["uid"]] = max(0, float(ungated[b].max()))
    e = P.encode([D[k] for k in keys])
    for s in range(0, len(e), BS):
        cur[:] = range(s, min(s + BS, len(e))); P.forward(e[s:s + BS], coll(each))
    np.savez_compressed(OUT / "scores.npz", gated=G, ungated=A, keys=np.array(keys)); print("SCORE_DONE", G.shape)


def part3(P, OUT):
    """Published 8B units: in their 12 strongest corpus sentences, is the gate open at the strongest token?"""
    labels = json.load(open(STUDY / "results/labels.json")); units = [int(u) for u in labels]; N, H = P.N, P.H
    rec = {u: [] for u in units}; row, rows = [0], []
    for w in works():
        ids, sp = spans_of(P.tok, w["sentences"]); store = {}
        def fn(i, h, g, ok):
            for u in units:
                c = u % N
                if c // H == i:
                    s = 1 if u < N else -1
                    store[u] = (h[0, :, c % H] * s, g[0, :, c % H], ok[0])
        P.forward([ids], fn)
        for k, (a, b) in enumerate(sp):
            rows.append(w["id"])
            for u in units:
                v, g, ok = store[u]; x = v[a:b]; j = int(x.argmax())
                o = x.where(g[a:b] & ok[a:b], torch.full_like(x, -1e9)).max()
                rec[u].append((float(x[j]), bool(g[a + j]), bool(ok[a + j]), max(float(o), 0.), w["id"]))
    out = {}
    for u in units:
        top = sorted(rec[u], key=lambda t: -t[0])[:12]
        gated = sorted(rec[u], key=lambda t: -t[3])[:12]
        out[u] = dict(label=labels[str(u)]["label"], gate_open_share_top12=float(np.mean([t[1] for t in top])), max_any=top[0][0], max_gate_open=gated[0][3],
                      echo_to_open_ratio=float(gated[0][3] / max(top[0][0], 1e-6)), sink_share=float(np.mean([not t[2] for t in top])))
    json.dump(out, open(OUT / "part3.json", "w"), indent=1); print("PART3_DONE", np.mean([v["gate_open_share_top12"] for v in out.values()]))


if __name__ == "__main__":
    stage, tag, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
    if stage == "select":
        select(OUT, *(map(int, sys.argv[4:])))
    else:
        P = Probe(tag)
        globals()[stage](P, OUT, *sys.argv[4:])
