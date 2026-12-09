"""t-SNE of the retrieval embeddings of randomly chosen test identities (paper, Fig. 11).

python tools/tsne_visualization.py --dataset veri776 --data_dir /content/data/veri776 \
    --caption_dir "/content/drive/MyDrive/LD-VQN/captions/veri776" \
    --weights "/content/drive/MyDrive/LD-VQN/weights/ldvqn_veri776.pth" --num_ids 10 --output tsne.png
"""
import argparse
import os
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                               # noqa: E402
import torch                                                                  # noqa: E402
from torch.utils.data import DataLoader                                       # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ldvqn.config import get_config                                           # noqa: E402
from ldvqn.data import ImageCaptionDataset, build_transforms, locate_dataset, test_sets   # noqa: E402
from ldvqn.evaluation import extract_features                                 # noqa: E402
from ldvqn.models import load_model_from_checkpoint                           # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["veri776", "vehicleid", "veriwild"])
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--caption_dir", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--num_ids", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", default="tsne.png")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--img_size", type=int, help=argparse.SUPPRESS)
    a = ap.parse_args()
    cfg = get_config(a.dataset, img_size=a.img_size)
    from sklearn.manifold import TSNE
    from transformers import DebertaV2Tokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"

    loc = locate_dataset(a.dataset, a.data_dir)
    _, gallery = next(iter(test_sets(a.dataset, a.caption_dir, loc, cfg["test_sets"][:1]).values()))
    ids = sorted({r["id"] for r in gallery})
    chosen = set(random.Random(a.seed).sample(ids, min(a.num_ids, len(ids))))
    rows = [r for r in gallery if r["id"] in chosen]

    model = load_model_from_checkpoint(a.weights, cfg).to(device).float()
    _, test_tf = build_transforms(cfg)
    tok = DebertaV2Tokenizer.from_pretrained(cfg["text_backbone"])
    loader = DataLoader(ImageCaptionDataset(rows, test_tf, tok, cfg["max_token_len"], cfg["img_size"]),
                        batch_size=32, num_workers=a.num_workers)
    feats = extract_features(model, loader, device).cpu().numpy()
    emb = TSNE(n_components=2, perplexity=min(30, len(rows) - 1), init="pca", random_state=a.seed).fit_transform(feats)

    fig, ax = plt.subplots(figsize=(6, 6))
    cmap = plt.get_cmap("tab10" if len(chosen) <= 10 else "tab20")
    for i, pid in enumerate(sorted(chosen)):
        m = [j for j, r in enumerate(rows) if r["id"] == pid]
        ax.scatter(emb[m, 0], emb[m, 1], s=18, color=cmap(i % cmap.N), label=str(pid))
    ax.legend(fontsize=7, markerscale=1.2, loc="best")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"LD-VQN embeddings, {len(chosen)} identities ({len(rows)} images)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    fig.savefig(a.output, dpi=150)
    print("saved:", a.output)


if __name__ == "__main__":
    main()
