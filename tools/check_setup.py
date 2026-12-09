"""Check the data / caption / weights layout before a long run (takes a few seconds).

python tools/check_setup.py --dataset veri776 --data_dir /content/data/veri776 \
    --caption_dir "/content/drive/MyDrive/LD-VQN/captions/veri776" \
    [--weights "/content/drive/MyDrive/LD-VQN/weights/ldvqn_veri776.pth"]
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ldvqn.config import get_config                                          # noqa: E402
from ldvqn.data import build_split, locate_dataset, split_overlap, test_sets                  # noqa: E402

OK, FAIL = "[ OK ]", "[FAIL]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["veri776", "vehicleid", "veriwild"])
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--caption_dir", required=True)
    ap.add_argument("--weights", help="checkpoint to test (optional)")
    ap.add_argument("--train", action="store_true", help="also check the training captions")
    a = ap.parse_args()
    cfg = get_config(a.dataset)
    errors = 0

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    print(f"{OK if gpu else FAIL} GPU: {gpu or 'no CUDA device'}")
    errors += gpu is None

    try:
        loc = locate_dataset(a.dataset, a.data_dir)
        print(f"{OK} dataset found: {loc}")
    except Exception as e:                                              # noqa: BLE001
        print(f"{FAIL} dataset: {e}")
        return 1

    missing = [n.format(size=s) for n in cfg["caption_files"].values() for s in cfg["test_sets"]
               if not os.path.isfile(os.path.join(a.caption_dir, n.format(size=s)))]
    if not a.train:
        missing = [m for m in missing if os.path.basename(m) != cfg["caption_files"]["train"]]
    for m in sorted(set(missing)):
        print(f"{FAIL} caption file missing: {os.path.join(a.caption_dir, m)}")
    errors += bool(missing)

    def check(name, rows):
        nonlocal errors
        absent = sum(not os.path.isfile(r["path"]) for r in rows)
        ids = len({r["id"] for r in rows})
        print(f"{OK if rows and not absent else FAIL} {name}: {len(rows)} images, {ids} identities"
              + (f", {absent} image files not found" if absent else ""))
        errors += (not rows) or absent > 0

    train_rows = None
    if a.train:
        try:
            train_rows = build_split(a.dataset, a.caption_dir, loc, "train")
            check("train", train_rows)
        except Exception as e:                                          # noqa: BLE001
            print(f"{FAIL} train: {e}"); errors += 1
    for s in cfg["test_sets"]:
        try:
            for name, (q, g) in test_sets(a.dataset, a.caption_dir, loc, [s]).items():
                if q is g:
                    check(f"{name} (all-vs-all)", q)
                else:
                    check(f"{name} query", q)
                    check(f"{name} gallery", g)
                if train_rows:
                    ov = split_overlap(train_rows, q if q is g else q + g)
                    bad = ov["images"] or ov["ids"]
                    print(f"{FAIL if bad else OK} train / {name} disjoint: {ov['images']} shared images, "
                          f"{ov['ids']} shared identities" + (" - use the official split lists" if bad else ""))
                    errors += bool(bad)
        except Exception as e:                                          # noqa: BLE001
            print(f"{FAIL} test set {s}: {e}"); errors += 1

    if a.weights:
        if not os.path.isfile(a.weights):
            print(f"{FAIL} weights not found: {a.weights}"); errors += 1
        else:
            ck = torch.load(a.weights, map_location="cpu", weights_only=False)
            keys = list(ck.keys()) if isinstance(ck, dict) else []
            print(f"{OK} weights readable: {a.weights} ({os.path.getsize(a.weights) / 2**30:.2f} GB, keys: {keys[:5]})")

    print("\nAll checks passed." if errors == 0 else f"\n{errors} problem(s) found - see README, section 'Google Drive layout'.")
    return int(errors > 0)


if __name__ == "__main__":
    sys.exit(main())
