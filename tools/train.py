"""Train LD-VQN (Colab). Recipes per dataset are in configs/<dataset>.yml.

python tools/train.py --dataset veri776 --data_dir /content/data/veri776 \
    --caption_dir "/content/drive/MyDrive/LD-VQN/captions/veri776" \
    --out_dir "/content/drive/MyDrive/LD-VQN/outputs/veri776"

Every epoch a resumable checkpoint (last_checkpoint.pth) is written to --out_dir; every
eval_every epochs the model is evaluated (VeRi-776: query/gallery, VehicleID: test-800,
VeRi-Wild: test-3000) and the best mAP (re-ranked) is saved as best_model.pth.
Running the same command again resumes training.
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ldvqn.config import get_config                                            # noqa: E402
from ldvqn.data import (ImageCaptionDataset, RandomIdentitySampler, build_split,   # noqa: E402
                        build_transforms, locate_dataset, split_overlap, test_sets)
from ldvqn.evaluation import evaluate_features, extract_features, format_result    # noqa: E402
from ldvqn.losses import (CircleLoss, CrossBatchMemory, XBM_BatchHardTripletLoss,  # noqa: E402
                          orthogonal_disentanglement_loss)
from ldvqn.models import LDVQN                                                    # noqa: E402

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["veri776", "vehicleid", "veriwild"])
    ap.add_argument("--data_dir", required=True, help="extracted dataset folder")
    ap.add_argument("--caption_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch_size", type=int)
    ap.add_argument("--accum", type=int)
    ap.add_argument("--amp", choices=["off", "bf16"], default="off",
                    help="off = fp32 as in the paper; bf16 only if the GPU runs out of memory")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--img_size", type=int, help=argparse.SUPPRESS)      # debugging only
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_iters", type=int, default=0, help=">0: short epochs, quick test only")
    ap.add_argument("--config", help="YAML config (default: configs/<dataset>.yml)")
    ap.add_argument("--opts", nargs="*", default=[], help="config overrides, e.g. --opts eval_every=10")
    return ap.parse_args()


def main():
    a = parse_args()
    cfg = get_config(a.config or a.dataset, a.opts, epochs=a.epochs, batch_size=a.batch_size, accum=a.accum, img_size=a.img_size)
    from transformers import DebertaV2Tokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump({**cfg, **vars(a)}, open(os.path.join(a.out_dir, "config.json"), "w"), indent=2)
    print(f"GPU: {torch.cuda.get_device_name(0) if device == 'cuda' else 'none'} | dataset: {a.dataset} | "
          f"batch {cfg['batch_size']} x accum {cfg['accum']} | epochs {cfg['epochs']} | "
          f"latent nodes {cfg['num_components']} | precision {'bf16' if a.amp == 'bf16' else 'fp32'}", flush=True)

    # ---------------- data ----------------
    loc = locate_dataset(a.dataset, a.data_dir)
    train_rows = build_split(a.dataset, a.caption_dir, loc, "train")
    q_rows, g_rows = next(iter(test_sets(a.dataset, a.caption_dir, loc, [cfg["eval_set"]]).values()))
    train_ids = sorted({r["id"] for r in train_rows})
    missing = sum(not os.path.isfile(r["path"]) for r in train_rows[:2000])
    print(f"train: {len(train_rows)} images, {len(train_ids)} ids | eval: query {len(q_rows)}, gallery {len(g_rows)} "
          f"| missing images (first 2000 checked): {missing}", flush=True)
    if missing > 100:
        sys.exit("most training images were not found - check --data_dir")
    for name, (q, g) in test_sets(a.dataset, a.caption_dir, loc, cfg["test_sets"]).items():
        ov = split_overlap(train_rows, q + g if q is not g else q)
        print(f"train / {name} overlap: {ov['images']} images, {ov['ids']} identities", flush=True)
        if ov["images"] or ov["ids"]:
            sys.exit(f"the training split shares images or identities with {name}. Use the official split lists "
                     f"of the dataset (train and test identities must be disjoint) - see README, 'Data preparation'.")
    pid2label = {pid: i for i, pid in enumerate(train_ids)}

    tok = DebertaV2Tokenizer.from_pretrained(cfg["text_backbone"])
    train_tf, test_tf = build_transforms(cfg)
    train_set = ImageCaptionDataset(train_rows, train_tf, tok, cfg["max_token_len"], cfg["img_size"], pid2label)
    sampler = RandomIdentitySampler([pid2label[r["id"]] for r in train_rows], cfg["batch_size"], cfg["num_instances"])
    train_loader = DataLoader(train_set, batch_size=cfg["batch_size"], sampler=sampler, num_workers=a.num_workers,
                              drop_last=True, pin_memory=True, persistent_workers=a.num_workers > 0)
    uniq = {}
    for r in q_rows + g_rows:                    # a query image may carry a different caption in the gallery list
        uniq.setdefault((r["filename"], r["caption"]), r)
    eval_rows = list(uniq.values())
    eval_loader = DataLoader(ImageCaptionDataset(eval_rows, test_tf, tok, cfg["max_token_len"], cfg["img_size"]),
                             batch_size=cfg["eval_batch"], num_workers=a.num_workers)
    index = {fn: i for i, fn in enumerate(uniq)}

    # ---------------- model / optimisation ----------------
    model = LDVQN(len(pid2label), cfg).to(device).float()
    xbm = CrossBatchMemory(cfg["xbm_size"], model.v_dim).to(device)
    pre = [p for n, p in model.named_parameters() if p.requires_grad and ("vision_encoder" in n or "deberta" in n)]
    new = [p for n, p in model.named_parameters() if p.requires_grad and not ("vision_encoder" in n or "deberta" in n)]
    optimizer = torch.optim.AdamW([{"params": pre, "lr": cfg["lr_pretrained"]}, {"params": new, "lr": cfg["lr_new"]}],
                                  weight_decay=cfg["weight_decay"])
    if cfg["scheduler"] == "onecycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=list(cfg["onecycle_max_lr"]), steps_per_epoch=len(train_loader) // cfg["accum"],
            epochs=cfg["epochs"], pct_start=cfg["onecycle_pct"], anneal_strategy="cos")
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    ce = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    tri = XBM_BatchHardTripletLoss(margin=cfg["triplet_margin"])
    circle = CircleLoss(m=cfg.get("circle_m", 0.25), gamma=cfg.get("circle_gamma", 16))
    use_amp = a.amp == "bf16" and device == "cuda"

    run_keys = {"amp": a.amp, **{k: cfg[k] for k in ("normalize_metric_feat", "epochs", "batch_size", "accum")}}
    last, best = os.path.join(a.out_dir, "last_checkpoint.pth"), os.path.join(a.out_dir, "best_model.pth")
    start_epoch, best_mAP = 0, 0.0
    if os.path.exists(last):
        ck = torch.load(last, map_location=device, weights_only=False)
        old = ck.get("run", {})
        for k, v in run_keys.items():
            if k in old and old[k] != v:
                sys.exit(f"{last} was written with {k}={old[k]}, now {k}={v}. "
                         f"Use a new --out_dir for a new run, or the same settings to resume.")
        model.load_state_dict(ck["model_state_dict"]); optimizer.load_state_dict(ck["optimizer_state_dict"])
        scheduler.load_state_dict(ck["scheduler_state_dict"]); xbm.load_state_dict(ck["xbm_state_dict"])
        xbm.ptr, xbm.is_full = ck["xbm_ptr"], ck["xbm_full"]
        random.setstate(ck["rng"]["python"]); np.random.set_state(ck["rng"]["numpy"])
        torch.set_rng_state(ck["rng"]["torch"].cpu())
        start_epoch, best_mAP = ck["epoch"] + 1, ck["best_mAP"]
        print(f"resuming from epoch {start_epoch + 1} (best mAP {best_mAP:.2%})", flush=True)
    else:
        print(f"starting from scratch: {len(pid2label)} classes, {len(train_loader)} iterations/epoch", flush=True)

    acc = cfg["accum"]
    for epoch in range(start_epoch, cfg["epochs"]):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        xbm_on = epoch > cfg["xbm_start_epoch"]
        sums, n_it = defaultdict(float), 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{cfg['epochs']}", mininterval=30)
        for it, (img, ids, msk, lbl, _) in enumerate(pbar):
            img, ids, msk, lbl = img.to(device), ids.to(device), msk.to(device), lbl.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits, g_feat, attns = model(img, ids, msk)
            logits, g_feat = logits.float(), g_feat.float()
            m_feat = F.normalize(g_feat, p=2, dim=1) if cfg["normalize_metric_feat"] else g_feat
            xbm.enqueue_dequeue(m_feat.detach(), lbl.detach())
            loss_tri = tri(m_feat, lbl, *xbm.get()) if xbm_on else tri(m_feat, lbl)
            loss_ce = ce(logits, lbl)
            loss_orth = orthogonal_disentanglement_loss(attns[-1]["nodes"])
            loss = loss_ce + cfg["tri_weight"] * loss_tri + cfg["ortho_weight"] * loss_orth
            parts = {"ce": loss_ce, "tri": loss_tri, "orth": loss_orth}
            if cfg["losses"] == "ce_circle_tri":
                parts["circle"] = circle(m_feat, lbl)
                loss = loss + parts["circle"]
            if not torch.isfinite(loss):
                sys.exit(f"non-finite loss at epoch {epoch + 1}, iteration {it + 1}: "
                         + ", ".join(f"{k} {v.item()}" for k, v in parts.items()))
            (loss / acc).backward()
            last_it = cfg["step_on_last_batch"] and (it + 1 == len(train_loader) or (a.max_iters and it + 1 == a.max_iters))
            if (it + 1) % acc == 0 or last_it:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg["grad_clip"])
                optimizer.step()
                if cfg["scheduler"] == "onecycle":
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            n_it += 1
            sums["total"] += loss.item()
            for k, v in parts.items():
                sums[k] += v.item()
            sums["feat_norm"] += g_feat.detach().norm(dim=1).mean().item()
            pbar.set_postfix({k: f"{v / n_it:.3f}" for k, v in sums.items()})
            if a.max_iters and it + 1 >= a.max_iters:
                break
        if n_it == 0:
            sys.exit("no training iteration in this epoch: the batch is larger than the training set")
        ep = {"epoch": epoch + 1, "xbm": xbm_on, "lr_new": optimizer.param_groups[1]["lr"],
              **{k: v / max(n_it, 1) for k, v in sums.items()}}
        print(f"[epoch {epoch + 1}] mean losses | " + " | ".join(
            f"{k} {ep[k]:.4f}" for k in ("total", "ce", "tri", "circle", "orth", "feat_norm") if k in ep)
            + (" | XBM on" if xbm_on else ""), flush=True)
        with open(os.path.join(a.out_dir, "train_log.jsonl"), "a") as fl:
            fl.write(json.dumps(ep) + "\n")
        if cfg["scheduler"] != "onecycle":
            scheduler.step()

        ck = {"epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
              "scheduler_state_dict": scheduler.state_dict(), "xbm_state_dict": xbm.state_dict(),
              "xbm_ptr": xbm.ptr, "xbm_full": xbm.is_full, "best_mAP": best_mAP, "run": run_keys,
              "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}}
        if (epoch + 1) % cfg["eval_every"] == 0 or epoch + 1 == cfg["epochs"]:
            f = extract_features(model, eval_loader, device, desc="Evaluating")
            qi = [index[(r["filename"], r["caption"])] for r in q_rows]
            gi = [index[(r["filename"], r["caption"])] for r in g_rows]
            r = evaluate_features(f[qi], f[gi], [x["id"] for x in q_rows], [x["id"] for x in g_rows],
                                  [x["filename"] for x in q_rows], [x["filename"] for x in g_rows],
                                  rerank=cfg["rerank"], max_rerank=cfg["max_rerank"])
            print(f"[epoch {epoch + 1}]\n" + format_result(f"eval-{cfg['eval_set']}", r), flush=True)
            with open(os.path.join(a.out_dir, "eval_log.jsonl"), "a") as fl:
                fl.write(json.dumps({"epoch": epoch + 1, **r}) + "\n")
            score = (r["with_reranking"] or r["without_reranking"])["mAP"]
            if score > best_mAP:
                best_mAP = ck["best_mAP"] = score
                torch.save(model.state_dict(), best)
                print(f">> new best model (epoch {epoch + 1}, mAP {best_mAP:.2%}) -> {best}", flush=True)
        torch.save(ck, last)
        print(f"[*] checkpoint saved (epoch {epoch + 1})", flush=True)
    print(f"done. best mAP: {best_mAP:.2%} -> {best}")


if __name__ == "__main__":
    main()
