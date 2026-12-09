"""Finds the image folders and the original split lists inside an extracted dataset archive."""
import os
from collections import deque


# ---------------------------------------------------------------- dataset folders
def find_dir(root, predicate, max_depth=4):
    """Breadth-first search for the first folder under root that satisfies predicate(path, entries)."""
    queue = deque([(root, 0)])
    while queue:
        path, depth = queue.popleft()
        try:
            entries = os.listdir(path)
        except OSError:
            continue
        if predicate(path, entries):
            return path
        if depth < max_depth:
            for e in sorted(entries):
                p = os.path.join(path, e)
                if os.path.isdir(p) and not e.startswith("."):
                    queue.append((p, depth + 1))
    return None


def _has_images(path, entries):
    return any(e.lower().endswith(".jpg") for e in entries[:2000]) or \
        (len(entries) > 10 and all(os.path.isdir(os.path.join(path, e)) for e in entries[:20]))


def locate_dataset(dataset, data_dir):
    """Returns dict(image_root / image_dir, split_dir) inside the extracted dataset folder."""
    if dataset == "veri776":
        root = find_dir(data_dir, lambda p, e: {"image_train", "image_query", "image_test"} <= set(e))
        if root is None:
            raise FileNotFoundError(f"no folder with image_train/ image_query/ image_test/ under {data_dir}")
        return {"image_root": root}
    marker = "test_list_800.txt" if dataset == "vehicleid" else "test_3000_query.txt"
    split = find_dir(data_dir, lambda p, e: marker in e and "train_list.txt" in e)
    images = find_dir(data_dir, lambda p, e: os.path.basename(p) in ("image", "images") and _has_images(p, e))
    if split is None:
        raise FileNotFoundError(f"no original split folder (train_list.txt + {marker}) under {data_dir}")
    if images is None:
        raise FileNotFoundError(f"no image folder ('image' / 'images') under {data_dir}")
    return {"image_dir": images, "split_dir": split}
