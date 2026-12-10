"""Evaluate an LD-VQN checkpoint (Colab).

python tools/test.py --dataset vehicleid --data_dir /content/data/vehicleid \
    --caption_dir "/content/drive/MyDrive/LD-VQN/captions/vehicleid" \
    --weights "/content/drive/MyDrive/LD-VQN/weights/ldvqn_vehicleid.pth" \
    --out_dir "/content/drive/MyDrive/LD-VQN/results"

Protocols: VeRi-776 query vs. gallery; VehicleID test-800/1600/2400, every (image, caption) row
is a query against all rows of the test list (one re-ranking graph node per row); VeRi-Wild
test-3000/5000/10000 official query/gallery lists. In all cases only the query image itself is
removed from its ranking. Features are computed in fp32. Results are reported with and without
k-reciprocal re-ranking (for query/gallery protocols it is skipped when it does not fit in RAM).
"""
import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ldvqn.config import get_config                                  # noqa: E402
from ldvqn.data import ImageCaptionDataset, build_transforms, locate_dataset, test_sets   # noqa: E402
from ldvqn.evaluation import evaluate_all_vs_all, evaluate_features, extract_features, format_result  # noqa: E402
from ldvqn.models import load_model_from_checkpoint                                # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["veri776", "vehicleid", "veriwild"])
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--caption_dir", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--sizes", nargs="*", type=int, help="VehicleID / VeRi-Wild test sets (default: all)")
    ap.add_argument("--max_rerank", type=int, help="override the RAM limit for re-ranking")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--img_size", type=int, help=argparse.SUPPRESS)      # debugging only
    ap.add_argument("--config", help="YAML config (default: configs/<dataset>.yml)")
    ap.add_argument("--opts", nargs="*", default=[], help="config overrides, e.g. --opts rerank=(20,6,0.3)")
    a = ap.parse_args()
    cfg = get_config(a.config or a.dataset, a.opts, max_rerank=a.max_rerank, img_size=a.img_size)
    from transformers import DebertaV2Tokenizer
    torch.backends.cuda.matmul.allow_tf32 = False      # fp32 distances identical across runs
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out_dir, exist_ok=True)

    loc = locate_dataset(a.dataset, a.data_dir)
    sets = test_sets(a.dataset, a.caption_dir, loc, a.sizes or cfg["test_sets"])
    uniq = {}
    for name, (q, g) in sets.items():
        print(f"{name}: query {len(q)} images / {len({r['id'] for r in q})} ids | "
              f"gallery {len(g)} images / {len({r['id'] for r in g})} ids", flush=True)
        for r in q + g:
            uniq.setdefault((r["filename"], r["caption"]), r)
    rows = list(uniq.values())
    missing = sum(not os.path.isfile(r["path"]) for r in rows)
    print(f"images to encode: {len(rows)} | missing on disk: {missing}", flush=True)
    if not rows or missing > 0.5 * len(rows):
        sys.exit("test images not found - check --data_dir and --caption_dir")

    model = load_model_from_checkpoint(a.weights, cfg).to(device).float()
    _, test_tf = build_transforms(cfg)
    tok = DebertaV2Tokenizer.from_pretrained(cfg["text_backbone"])
    loader = DataLoader(ImageCaptionDataset(rows, test_tf, tok, cfg["max_token_len"], cfg["img_size"]),
                        batch_size=a.batch_size, num_workers=a.num_workers)
    feats = extract_features(model, loader, device)
    index = {k: i for i, k in enumerate(uniq)}

    results = {"weights": a.weights, "dataset": a.dataset, "protocol": cfg["eval_protocol"], "rerank": cfg["rerank"],
               "tests": {}}
    for name, (q, g) in sets.items():
        qi = [index[(r["filename"], r["caption"])] for r in q]
        if q is g:                                            # all-vs-all (VehicleID)
            results["tests"][name] = evaluate_all_vs_all(feats[qi], [r["id"] for r in q], [r["filename"] for r in q],
                                                         rerank=cfg["rerank"])
        else:
            gi = [index[(r["filename"], r["caption"])] for r in g]
            results["tests"][name] = evaluate_features(
                feats[qi], feats[gi], [r["id"] for r in q], [r["id"] for r in g],
                [r["filename"] for r in q], [r["filename"] for r in g],
                rerank=cfg["rerank"], max_rerank=cfg["max_rerank"])
        print(format_result(name, results["tests"][name]), flush=True)

    print("\n================ RESULTS ================")
    for name, r in results["tests"].items():
        print(format_result(f"{a.dataset} {name}", r))
    out = os.path.join(a.out_dir, f"results_{a.dataset}_{os.path.splitext(os.path.basename(a.weights))[0]}.json")
    json.dump(results, open(out, "w"), indent=2)
    print("saved:", out)


if __name__ == "__main__":
    main()
