"""T2I caption files -> records with filename, caption and identity.

Caption files are JSON lines: {"filename": "...", "caption": "..."} (an "id" field is optional).
Identities: VeRi-776 -> first field of the file name; VehicleID / VeRi-Wild -> original split lists
of the dataset (train_test_split/*.txt) when the caption line has no "id".
"""
import json
import os

from ..config import CAPTION_FILES


# ---------------------------------------------------------------- identities
def norm(x):
    x = os.path.splitext(os.path.basename(str(x).strip()))[0]
    return str(int(x)) if x.isdigit() else x


def parse_list_line(s):
    """'vid/img', 'img vid', 'img' or a JSON line -> (image_key, vehicle_id or None)."""
    s = s.strip()
    if not s:
        return None
    if s.startswith("{"):
        d = json.loads(s)
        return norm(d.get("filename", "")), d.get("id")
    tok = s.replace(",", " ").split()
    if "/" in tok[0]:
        parts = tok[0].replace("\\", "/").split("/")
        return norm(parts[-1]), parts[-2]
    return norm(tok[0]), (tok[1] if len(tok) > 1 else None)


def load_id_lookup(split_dir):
    lookup = {}
    for fn in sorted(os.listdir(split_dir)):
        if fn.endswith(".txt"):
            with open(os.path.join(split_dir, fn), encoding="utf-8") as f:
                for line in f:
                    r = parse_list_line(line)
                    if r and r[1] is not None:
                        lookup[r[0]] = str(r[1])
    return lookup


# ---------------------------------------------------------------- caption files -> records
def read_captions(path, dataset, lookup=None):
    rows, no_id = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "filename" not in d:
                continue
            if dataset == "veri776":
                pid = int(os.path.basename(d["filename"]).split("_")[0])
            else:
                pid = d.get("id")
                if pid is None and lookup is not None:
                    pid = lookup.get(norm(d["filename"]))
                if pid is None:
                    no_id += 1
                    continue
            rows.append({"filename": d["filename"], "caption": d.get("caption", "A vehicle."), "id": int(pid)})
    if no_id:
        print(f"[!] {os.path.basename(path)}: {no_id} lines without identity skipped", flush=True)
    return rows


def _image_path(dataset, loc, row, split=None):
    if dataset == "veri776":
        folder = {"train": "image_train", "query": "image_query", "gallery": "image_test"}[split]
        return os.path.join(loc["image_root"], folder, row["filename"])
    p = os.path.join(loc["image_dir"], row["filename"])
    if os.path.isfile(p):
        return p
    nested = os.path.join(loc["image_dir"], str(row["id"]).zfill(5), os.path.basename(row["filename"]))
    return nested if os.path.isfile(nested) else p


def build_split(dataset, caption_dir, loc, part, size=None):
    """part: 'train' | 'query' | 'gallery' | 'test' (VehicleID). Returns records with 'path'."""
    names = CAPTION_FILES[dataset]
    path = os.path.join(caption_dir, names[part].format(size=size))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"caption file not found: {path}")
    lookup = None
    if dataset != "veri776":
        if not hasattr(build_split, "_lookup"):
            build_split._lookup = {}
        if loc["split_dir"] not in build_split._lookup:
            build_split._lookup[loc["split_dir"]] = load_id_lookup(loc["split_dir"])
        lookup = build_split._lookup[loc["split_dir"]]
    rows = read_captions(path, dataset, lookup)
    for r in rows:
        r["path"] = _image_path(dataset, loc, r, part if dataset == "veri776" else None)
    return rows


def split_overlap(train_rows, test_rows):
    """Images (by file name) and identities that appear in both the training and a test split.
    Both must be 0: an identity of a test set seen during training invalidates the evaluation."""
    tr_fn, tr_id = {norm(r["filename"]) for r in train_rows}, {str(r["id"]) for r in train_rows}
    te_fn, te_id = {norm(r["filename"]) for r in test_rows}, {str(r["id"]) for r in test_rows}
    return {"images": len(tr_fn & te_fn), "ids": len(tr_id & te_id)}


def test_sets(dataset, caption_dir, loc, sizes):
    """Returns {name: (query_rows, gallery_rows)} following the evaluation protocol of each dataset."""
    out = {}
    for size in sizes:
        if dataset == "veri776":
            out["VeRi-776"] = (build_split(dataset, caption_dir, loc, "query"),
                               build_split(dataset, caption_dir, loc, "gallery"))
        elif dataset == "vehicleid":           # every test image is a query against the whole test list
            rows = build_split(dataset, caption_dir, loc, "test", size)
            out[f"test-{size}"] = (rows, rows)
        else:
            out[f"test-{size}"] = (build_split(dataset, caption_dir, loc, "query", size),
                                   build_split(dataset, caption_dir, loc, "gallery", size))
    return out
