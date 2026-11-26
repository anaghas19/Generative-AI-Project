# train_reward.py: clip reward heads (5 specific + 1 universal) on unsplash preference pairs
import argparse, os
import numpy as np, pandas as pd, torch, torch.nn as nn
from tqdm import tqdm

def pick_device():
    if torch.cuda.is_available(): return "cuda"
    if torch.backends.mps.is_available(): return "mps"
    return "cpu"

def download(ids, urls, imgdir, workers=16):
    import requests
    from io import BytesIO
    from PIL import Image
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(imgdir, exist_ok=True)
    def fetch(x):
        pid, url = x
        path = os.path.join(imgdir, f"{pid}.jpg")
        if os.path.exists(path): return pid, True
        try:
            raw = requests.get(f"{url}?w=256&h=256&fit=crop&fm=jpg&q=85", timeout=20).content
            Image.open(BytesIO(raw)).verify()
            open(path, "wb").write(raw); return pid, True
        except Exception:
            return pid, False
    with ThreadPoolExecutor(workers) as ex:
        res = list(tqdm(ex.map(fetch, zip(ids, urls)), total=len(ids), desc="download"))
    ok = [pid for pid, good in res if good]
    print(f"images: {len(ok)}/{len(ids)} ok")
    return ok

@torch.no_grad()
def embed(ids, imgdir, cache, model_name, device, bs=64):
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    have = {}
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        have = dict(zip(z["ids"], z["emb"]))
    todo = [i for i in ids if i not in have]
    if todo:
        model = CLIPModel.from_pretrained(model_name).to(device).eval()
        proc = CLIPProcessor.from_pretrained(model_name)
        for k in tqdm(range(0, len(todo), bs), desc="embed"):
            batch = todo[k:k + bs]
            ims = [Image.open(os.path.join(imgdir, f"{i}.jpg")).convert("RGB") for i in batch]
            x = proc(images=ims, return_tensors="pt").to(device)
            f = nn.functional.normalize(model.visual_projection(model.vision_model(**x).pooler_output), dim=-1).float().cpu().numpy()
            have.update(zip(batch, f))
        np.savez(cache, ids=np.array(list(have.keys()), dtype=object), emb=np.stack(list(have.values())))
    print(f"embeddings: {len(have)}")
    return {i: torch.tensor(v) for i, v in have.items()}

def head(d):
    return nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 1))

def tensors(df, emb):
    return torch.stack([emb[i] for i in df.winner]), torch.stack([emb[i] for i in df.loser])

@torch.no_grad()
def acc(m, w, l):
    m.eval()
    return (m(w) > m(l)).float().mean().item() if len(w) else float("nan")

def train(tr, va, emb, d, args, name):
    torch.manual_seed(0)
    w, l = tensors(tr, emb)
    vw, vl = tensors(va, emb) if len(va) else (torch.empty(0, d), torch.empty(0, d))
    m = head(d)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-4)
    best, best_state, bad = -1, None, 0
    for ep in range(args.epochs):
        m.train()
        for idx in torch.randperm(len(w)).split(args.bs):
            loss = -nn.functional.logsigmoid(m(w[idx]) - m(l[idx])).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        v = acc(m, vw, vl) if len(vw) else acc(m, w, l)
        if v > best:
            best, best_state, bad = v, {k: t.clone() for k, t in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= args.patience: break
    m.load_state_dict(best_state)
    print(f"  {name:18s} train {len(tr):6d} pairs | best val acc {best:.3f} (epoch {ep + 1 - bad})")
    return m.eval()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/full")
    ap.add_argument("--out", default="reward_sandy")
    ap.add_argument("--model", default="openai/clip-vit-large-patch14")
    ap.add_argument("--per_aesthetic", type=int, default=9000)
    ap.add_argument("--max_pairs", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = pick_device(); print("device:", device)

    photos = pd.read_parquet(os.path.join(a.data, "photos.parquet"))
    pairs = pd.read_parquet(os.path.join(a.data, "pairs.parquet"))
    if a.max_pairs:
        pairs = pairs.sample(frac=1, random_state=0).groupby(["aesthetic", "split"]).head(a.max_pairs)

    need = set(pairs.winner) | set(pairs.loser)
    ph = photos[photos.photo_id.isin(need)]
    ok = download(list(ph.photo_id), list(ph.url), os.path.join(a.out, "images"))
    emb = embed(ok, os.path.join(a.out, "images"), os.path.join(a.out, "emb.npz"), a.model, device)
    keys = set(emb)
    pairs = pairs[pairs.winner.isin(keys) & pairs.loser.isin(keys)]
    d = next(iter(emb.values())).shape[0]

    tr, va, te = (pairs[pairs.split == s] for s in ("train", "val", "test"))
    aes = sorted(pairs.aesthetic.unique())

    print("training specific heads:")
    specific = {x: train(tr[tr.aesthetic == x], va[va.aesthetic == x], emb, d, a, x) for x in aes}
    print("training universal head (balanced, pooled):")
    bal = tr.sample(frac=1, random_state=0).groupby("aesthetic").head(a.per_aesthetic)
    universal = train(bal, va, emb, d, a, "universal")

    rows = []
    for x in aes:
        w, l = tensors(te[te.aesthetic == x], emb)
        n = len(w)
        rows.append(dict(aesthetic=x, test_pairs=n, universal=round(100 * acc(universal, w, l), 1),
                         specific=round(100 * acc(specific[x], w, l), 1), se=round(100 * np.sqrt(0.25 / max(n, 1)), 1)))
    w, l = tensors(te, emb)
    allspec = sum(r["specific"] * r["test_pairs"] for r in rows) / max(len(te), 1)
    rows.append(dict(aesthetic="overall", test_pairs=len(te), universal=round(100 * acc(universal, w, l), 1),
                     specific=round(allspec, 1), se=round(100 * np.sqrt(0.25 / max(len(te), 1)), 1)))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(a.out, "reward_acc.csv"), index=False)
    print("\ntest pairwise accuracy (%), chance = 50:\n", res.to_string(index=False))
    torch.save({"universal": universal.state_dict(), **{x: m.state_dict() for x, m in specific.items()},
                "meta": {"clip": a.model, "dim": d, "hidden": 256}}, os.path.join(a.out, "heads.pt"))
    print(f"\nsaved -> {a.out}/heads.pt, {a.out}/reward_acc.csv")
