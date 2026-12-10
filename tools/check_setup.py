"""Check the data / caption / weights layout before a long run (takes a few seconds).

python tools/check_setup.py --dataset veri776 --data_dir /content/data/veri776 \
    --caption_dir "/content/drive/MyDrive/LD-VQN/captions/veri776" \
    [--weights "/content/drive/MyDrive/LD-VQN/weights/ldvqn_veri776.pth"]
"""
import argparse
import hashlib
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ldvqn.config import get_config                                          # noqa: E402
from ldvqn.data import build_split, locate_dataset, split_overlap, test_sets                  # noqa: E402

OK, FAIL, WARN = "[ OK ]", "[FAIL]", "[WARN]"

# Official VehicleID split lists (train_test_split/*.txt of the PKU release), SHA-256
VEHICLEID_SPLIT_SHA256 = {
    "train_list.txt": "0414663cae515607295a5a28857677c414c3bb4cbaf90194ec7afd319ca5b793",
    "test_list_800.txt": "578be82fc7d4c9564702a8ace57672fedcebf56fd8b9ba97204797bc396ad97c",
    "test_list_1600.txt": "9cbba4e74891eff43127b2235b1d9762dba642b1497bdd60019a551582336a1a",
    "test_list_2400.txt": "bd5f4c09bab8725ec941208b4d79bbf7ea85438305f7d862182468649bb00d2c",
}
# VehicleID-T2I: (images, caption rows) per list
VEHICLEID_COUNTS = {"train": (113346, 113346), 800: (6493, 11725), 1600: (13377, 18610), 2400: (19777, 25010)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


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

    if a.dataset == "vehicleid":                         # the official split lists, byte for byte
        for name, digest in VEHICLEID_SPLIT_SHA256.items():
            p = os.path.join(loc["split_dir"], name)
            if not os.path.isfile(p):
                print(f"{FAIL} {name} not found in {loc['split_dir']}"); errors += 1
            elif sha256(p) != digest:
                print(f"{WARN} {name} differs from the official VehicleID list (the train/test check below decides)")
            else:
                print(f"{OK} {name} is the official VehicleID list")

    def counts(name, key, rows):
        nonlocal errors
        if a.dataset != "vehicleid" or key not in VEHICLEID_COUNTS:
            return
        exp = VEHICLEID_COUNTS[key]
        got = (len({r["filename"] for r in rows}), len(rows))
        print(f"{OK if got == exp else FAIL} {name}: {got[0]} images / {got[1]} caption rows (expected {exp[0]} / {exp[1]})")
        errors += got != exp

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
            counts("train captions", "train", train_rows)
        except Exception as e:                                          # noqa: BLE001
            print(f"{FAIL} train: {e}"); errors += 1
    for s in cfg["test_sets"]:
        try:
            for name, (q, g) in test_sets(a.dataset, a.caption_dir, loc, [s]).items():
                if q is g:
                    check(f"{name} (all-vs-all)", q)
                    counts(f"{name} captions", s, q)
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
