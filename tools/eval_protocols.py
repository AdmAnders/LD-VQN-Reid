"""Evaluate one VehicleID checkpoint under several protocols and re-ranking settings (analysis tool).

python tools/eval_protocols.py --data_dir /content/data/vehicleid \
    --caption_dir /content/drive/MyDrive/LD-VQN/captions/vehicleid \
    --weights /content/ckpt/last_checkpoint.pth --out_dir /content/drive/MyDrive/LD-VQN/results/protocols \
    --sizes 800 1600 2400 --protocols veri_all gallery1 --units row image \
    --rerank none 20,6,0.3 30,10,0.3 --trials 10

Any checkpoint written by tools/train.py works (last_checkpoint.pth, model_final.pth, best_model.pth) as
well as the released weights. Features are extracted once per test set (fp32, TF32 off) and cached in
--out_dir, so later runs with other protocols / parameters only redo the ranking.

Protocols (in every case all entries with the query's own file name are removed from its ranking, and
queries without a remaining true match are not counted):
  veri_all  every item is a query against all items (the protocol of tools/test.py for unit=row)
  gallery1  per trial, one random item of every identity forms the gallery, all other items are queries;
            mean and standard deviation over --trials trials (the classic VehicleID protocol for unit=image)
Units:
  row       one item per (image, caption) row of the test list (images with two captions appear twice)
  image     one item per image; --image_feat first = feature of its first caption row, mean = mean of the
            feature of all its caption rows (re-normalised)

Re-ranking (k1, k2, lambda) is k-reciprocal re-ranking (Zhong et al., 2017) on one graph over all items of
the test set. For gallery1 the query and gallery sets are disjoint and together form all items, so this is
exactly the original query/gallery algorithm, and the graph is shared by all trials.

Note: sweeping re-ranking parameters on the test set is an analysis. A number chosen as the best of a sweep
on the test set is tuned on the test set; report the setting fixed in advance (configs: 20, 6, 0.3) and
show the sweep separately.
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ldvqn.config import get_config                                   # noqa: E402
from ldvqn.data import ImageCaptionDataset, build_transforms, locate_dataset, test_sets   # noqa: E402
from ldvqn.evaluation import extract_features                         # noqa: E402
from ldvqn.evaluation.metrics import _accumulate                      # noqa: E402
from ldvqn.evaluation.reranking_sparse import build_graph, rerank_rows   # noqa: E402

DEFAULT_RERANK = (20, 6, 0.3)


def parse_rerank(s):
    if s.lower() in ("none", "off", "0"):
        return None
    k1, k2, lam = s.split(",")
    return int(k1), int(k2), float(lam)


def rr_name(r):
    return "none" if r is None else f"{r[0]},{r[1]},{r[2]:g}"


def encode(rows, cfg, weights, device, batch_size, num_workers):
    from transformers import DebertaV2Tokenizer
    from ldvqn.models import load_model_from_checkpoint
    model = load_model_from_checkpoint(weights, cfg).to(device).float()
    _, test_tf = build_transforms(cfg)
    tok = DebertaV2Tokenizer.from_pretrained(cfg["text_backbone"])
    loader = DataLoader(ImageCaptionDataset(rows, test_tf, tok, cfg["max_token_len"], cfg["img_size"]),
                        batch_size=batch_size, num_workers=num_workers)
    f = extract_features(model, loader, device, desc="Encoding (fp32)")
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return f


def make_items(rows, feats, unit, image_feat):
    """rows / feats: one entry per (image, caption) row. Returns (features, ids, file names)."""
    if unit == "row":
        return feats, np.array([r["id"] for r in rows]), np.array([r["filename"] for r in rows])
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["filename"]].append(i)
    names = list(groups)                                  # order of first appearance in the list
    if image_feat == "first":
        f = feats[[groups[n][0] for n in names]]
    else:
        f = torch.stack([feats[groups[n]].mean(0) for n in names])
        f = torch.nn.functional.normalize(f, dim=1)
    ids = np.array([rows[groups[n][0]]["id"] for n in names])
    return f, ids, np.array(names)


def gallery1_trials(ids, trials, seed):
    """One random item per identity in the gallery; returns a list of (gallery mask)."""
    out = []
    by_id = defaultdict(list)
    for i, p in enumerate(ids):
        by_id[p].append(i)
    for t in range(trials):
        rng = np.random.RandomState(seed + t)
        g = np.zeros(len(ids), bool)
        for p in sorted(by_id):
            g[by_id[p][rng.randint(len(by_id[p]))]] = True
        out.append(g)
    return out


def new_state(n):
    return {"mAP": 0.0, "cmc": np.zeros(n), "valid": 0}


def summary(st):
    n = max(st["valid"], 1)
    c = st["cmc"] / n
    return {"mAP": st["mAP"] / n, "rank1": c[0], "rank5": c[min(4, len(c) - 1)], "rank10": c[min(9, len(c) - 1)],
            "valid_queries": st["valid"]}


def evaluate(f, ids, names, protocols, reranks, trials, seed, block=128):
    """Returns {(protocol, rerank_name): [summary per trial]} with one pass over the rows per re-ranking graph."""
    N = len(ids)
    f = f.float()
    masks = {"veri_all": [None]}
    if "gallery1" in protocols:
        masks["gallery1"] = gallery1_trials(ids, trials, seed)
    masks = {k: v for k, v in masks.items() if k in protocols}
    states = {(p, rr_name(r)): [new_state(N) for _ in masks[p]] for p in masks for r in reranks}

    graphs = defaultdict(list)                            # (k1, k2) -> [lambda]; None -> raw distances only
    for r in reranks:
        graphs[None if r is None else (r[0], r[1])].append(r)

    def accumulate(dist, rows, key):
        for p, ms in masks.items():
            for t, g in enumerate(ms):
                if g is None:                             # veri_all: all rows, all columns
                    _accumulate(dist, ids[rows], ids, names[rows], names, states[(p, key)][t])
                else:                                     # gallery1: query rows = not in the gallery
                    q = ~g[rows]
                    if q.any():
                        _accumulate(dist[q][:, g], ids[rows][q], ids[g], names[rows][q], names[g],
                                    states[(p, key)][t])

    for kk, rs in graphs.items():
        graph = build_graph(f, kk[0], kk[1], block) if kk is not None else None
        desc = "ranking (no re-ranking)" if kk is None else f"ranking (k1={kk[0]}, k2={kk[1]})"
        for a in tqdm(range(0, N, block), desc=desc, mininterval=30):
            rows = np.arange(a, min(a + block, N))
            raw = (2 - 2 * f[rows] @ f.t()).numpy()
            if kk is None:
                accumulate(raw, rows, "none")
                continue
            for r in rs:
                accumulate(rerank_rows(raw, rows, graph, r[2]), rows, rr_name(r))
    return {k: [summary(s) for s in v] for k, v in states.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--caption_dir", required=True)
    ap.add_argument("--weights", required=True, help="last_checkpoint.pth, model_final.pth, best_model.pth, ...")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--sizes", nargs="*", type=int, default=[800, 1600, 2400])
    ap.add_argument("--protocols", nargs="*", default=["veri_all", "gallery1"], choices=["veri_all", "gallery1"])
    ap.add_argument("--units", nargs="*", default=["row", "image"], choices=["row", "image"])
    ap.add_argument("--image_feat", default="first", choices=["first", "mean"])
    ap.add_argument("--rerank", nargs="*", default=["none", "20,6,0.3"],
                    help="re-ranking settings 'k1,k2,lambda' or 'none', e.g. none 20,6,0.3 30,10,0.3")
    ap.add_argument("--trials", type=int, default=10, help="gallery1: number of random galleries")
    ap.add_argument("--seed", type=int, default=0, help="gallery1: seed of the first trial")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--img_size", type=int, help=argparse.SUPPRESS)       # debugging only
    ap.add_argument("--config", help="YAML config (default: configs/vehicleid.yml)")
    ap.add_argument("--opts", nargs="*", default=[])
    a = ap.parse_args()
    reranks = list(dict.fromkeys(parse_rerank(s) for s in a.rerank))
    cfg = get_config(a.config or "vehicleid", a.opts, img_size=a.img_size)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out_dir, exist_ok=True)
    tag = os.path.splitext(os.path.basename(a.weights))[0]
    stamp = os.path.getmtime(a.weights)

    loc = locate_dataset("vehicleid", a.data_dir)
    sets = test_sets("vehicleid", a.caption_dir, loc, a.sizes)
    # test-800 / 1600 / 2400 overlap: every (image, caption) row is encoded once and cached
    uniq = {}
    for rows, _ in sets.values():
        for r in rows:
            uniq.setdefault((r["filename"], r["caption"]), r)
    keys, all_rows = list(uniq), list(uniq.values())
    cache = os.path.join(a.out_dir, f"features_{tag}.pt")
    feats = None
    if os.path.isfile(cache):
        c = torch.load(cache, weights_only=False)
        if c["weights_mtime"] == stamp and c["weights_size"] == os.path.getsize(a.weights) and set(keys) <= set(c["index"]):
            feats = c["feats"][[c["index"][k] for k in keys]]
            print(f"cached features: {cache}", flush=True)
    if feats is None:
        missing = sum(not os.path.isfile(r["path"]) for r in all_rows)
        print(f"rows to encode: {len(all_rows)} | missing on disk: {missing}", flush=True)
        if missing:
            sys.exit("test images not found - check --data_dir")
        feats = encode(all_rows, cfg, a.weights, device, a.batch_size, a.num_workers)
        torch.save({"index": {k: i for i, k in enumerate(keys)}, "feats": feats, "weights": os.path.abspath(a.weights),
                    "weights_mtime": stamp, "weights_size": os.path.getsize(a.weights)}, cache)
    pos = {k: i for i, k in enumerate(keys)}

    results, table = [], []
    for name, (rows, _) in sets.items():
        print(f"\n{name}: {len(rows)} caption rows, {len({r['filename'] for r in rows})} images, "
              f"{len({r['id'] for r in rows})} ids", flush=True)
        f_rows = feats[[pos[(r["filename"], r["caption"])] for r in rows]]
        for unit in a.units:
            f, ids, names = make_items(rows, f_rows, unit, a.image_feat)
            print(f"[{name} | unit={unit}{'' if unit == 'row' else ', image_feat=' + a.image_feat}] "
                  f"{len(ids)} items, {len(set(ids.tolist()))} ids", flush=True)
            res = evaluate(f, ids, names, a.protocols, reranks, a.trials, a.seed)
            for (proto, rr), trials in sorted(res.items()):
                m = {k: float(np.mean([t[k] for t in trials])) for k in ("mAP", "rank1", "rank5", "rank10")}
                s = {k: float(np.std([t[k] for t in trials])) for k in m}
                row = {"test": name, "unit": unit, "image_feat": a.image_feat if unit == "image" else "",
                       "protocol": proto, "rerank": rr, "default_rerank": rr == rr_name(DEFAULT_RERANK),
                       "trials": len(trials), "valid_queries": int(np.mean([t["valid_queries"] for t in trials])),
                       **{k: round(100 * v, 2) for k, v in m.items()},
                       **{k + "_std": round(100 * v, 2) for k, v in s.items()}}
                table.append(row)
                results.append({**row, "per_trial": [{k: float(v) for k, v in t.items()} for t in trials]})
                pm = lambda k: f"{row[k]:6.2f}" + (f" ±{row[k + '_std']:.2f}" if len(trials) > 1 else "")
                print(f"  {proto:9s} rerank {rr:12s}{'*' if row['default_rerank'] else ' '} | mAP {pm('mAP')} | "
                      f"R1 {pm('rank1')} | R5 {pm('rank5')} | R10 {pm('rank10')} | queries {row['valid_queries']}",
                      flush=True)

    base = os.path.join(a.out_dir, f"protocols_{tag}")
    json.dump({"weights": a.weights, "args": vars(a), "results": results}, open(base + ".json", "w"), indent=2)
    with open(base + ".csv", "w", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print(f"\n* = re-ranking setting of the configs ({rr_name(DEFAULT_RERANK)})\nsaved: {base}.json, {base}.csv")


if __name__ == "__main__":
    main()
