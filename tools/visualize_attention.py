"""D-TCR cross-modal attention map (paper, Fig. 9).

Shows where the latent component nodes of a D-TCR block look in the image, conditioned on a caption.

python tools/visualize_attention.py --dataset veri776 \
    --weights "/content/drive/MyDrive/LD-VQN/weights/ldvqn_veri776.pth" \
    --image /content/data/veri776/VeRi/image_query/0002_c002_00030600_0.jpg \
    --caption "A yellow hatchback viewed from the rear." --output attention.png

Without --image, the --index-th query image of the first test set and its own T2I caption are used
(give --data_dir and --caption_dir).

--layer picks the D-TCR block (default: last), --component a single latent node (default: mean of all nodes).
"""
import argparse
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                               # noqa: E402
import numpy as np                                                            # noqa: E402
import torch                                                                  # noqa: E402
import torch.nn.functional as F                                               # noqa: E402
from PIL import Image                                                         # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ldvqn.config import get_config                                           # noqa: E402
from ldvqn.data import build_transforms, locate_dataset, test_sets                                       # noqa: E402
from ldvqn.models import load_model_from_checkpoint                           # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["veri776", "vehicleid", "veriwild"])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--image", help="image file (default: a query image of the test set)")
    ap.add_argument("--caption", help="caption (default: the image's T2I caption)")
    ap.add_argument("--data_dir")
    ap.add_argument("--caption_dir")
    ap.add_argument("--index", type=int, default=0, help="query image used when --image is not given")
    ap.add_argument("--output", default="attention.png")
    ap.add_argument("--layer", type=int, default=-1, help="D-TCR block (default: last)")
    ap.add_argument("--component", type=int, help="single latent node (default: mean over nodes)")
    ap.add_argument("--img_size", type=int, help=argparse.SUPPRESS)
    a = ap.parse_args()
    cfg = get_config(a.dataset, img_size=a.img_size)
    from transformers import DebertaV2Tokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if a.image is None:
        if not (a.data_dir and a.caption_dir):
            ap.error("give --image and --caption, or --data_dir and --caption_dir")
        q, _ = next(iter(test_sets(a.dataset, a.caption_dir, locate_dataset(a.dataset, a.data_dir),
                                   cfg["test_sets"][:1]).values()))
        row = q[a.index % len(q)]
        a.image, a.caption = row["path"], a.caption or row["caption"]
    if not a.caption:
        ap.error("--caption is required with --image")
    print("image:", a.image, "\ncaption:", a.caption)

    model = load_model_from_checkpoint(a.weights, cfg).to(device).float().eval()
    _, test_tf = build_transforms(cfg)
    tok = DebertaV2Tokenizer.from_pretrained(cfg["text_backbone"])
    pil = Image.open(a.image).convert("RGB")
    t = tok(a.caption, padding="max_length", truncation=True, max_length=cfg["max_token_len"], return_tensors="pt")
    _, attns = model(test_tf(pil).unsqueeze(0).to(device), t["input_ids"].to(device),
                     t["attention_mask"].to(device), return_attn=True)

    att = attns[a.layer]["img_attn"][0]                       # (nodes, image tokens)
    att = att[a.component] if a.component is not None else att.mean(0)
    side = math.isqrt(att.numel() - 1)
    att = att[-side * side:].reshape(1, 1, side, side)        # patch tokens (CLS dropped)
    s = cfg["img_size"]
    att = F.interpolate(att.float(), size=(s, s), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    att = (att - att.min()) / (att.max() - att.min() + 1e-12)

    img = np.asarray(pil.resize((s, s)))
    fig, ax = plt.subplots(1, 2, figsize=(8, 4.4))
    ax[0].imshow(img); ax[0].set_title("image")
    ax[1].imshow(img); ax[1].imshow(att, cmap="jet", alpha=0.5)
    node = "mean of nodes" if a.component is None else f"node {a.component}"
    ax[1].set_title(f"D-TCR block {a.layer % len(attns)}, {node}")
    for x in ax:
        x.axis("off")
    fig.suptitle(a.caption[:110], fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    fig.savefig(a.output, dpi=150)
    print("saved:", a.output)


if __name__ == "__main__":
    main()
