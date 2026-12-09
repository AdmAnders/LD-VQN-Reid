"""Experiment configuration.

The recipes of the paper live in ``configs/<dataset>.yml`` (on top of ``configs/base.yml``).
``get_config`` returns them as one flat dictionary; any key can be overridden from the command
line with ``--opts key=value`` (e.g. ``--opts epochs=120 amp=bf16``).
"""
import ast
import os

import yaml

CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")
DATASETS = ("veri776", "vehicleid", "veriwild")
SECTIONS = ("MODEL", "SOLVER", "INPUT", "LOSS", "TEST")


def _load(path):
    with open(path) as f:
        y = yaml.safe_load(f) or {}
    base = y.pop("_BASE_", None)
    out = _load(os.path.join(os.path.dirname(path), base)) if base else {}
    for k, v in y.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = {**out[k], **v}
        else:
            out[k] = v
    return out


def _flatten(y):
    cfg = {}
    for s in SECTIONS:
        cfg.update(y.get(s, {}))
    cfg["dataset"] = y["DATASET"]
    cfg["caption_files"] = y["CAPTIONS"]
    cfg["eval_protocol"] = cfg.pop("protocol")
    for k in ("rerank", "onecycle_max_lr"):
        if k in cfg and cfg[k] is not None:
            cfg[k] = tuple(cfg[k])
    return cfg


def load_yaml(dataset_or_path):
    path = dataset_or_path if dataset_or_path.endswith((".yml", ".yaml")) \
        else os.path.join(CONFIG_DIR, f"{dataset_or_path}.yml")
    if not os.path.isfile(path):
        raise ValueError(f"unknown dataset / config '{dataset_or_path}', choose from {list(DATASETS)}")
    return _flatten(_load(path))


def parse_opts(opts):
    """['epochs=120', 'rerank=(20,6,0.3)'] -> {'epochs': 120, 'rerank': (20, 6, 0.3)}"""
    out = {}
    for o in opts or []:
        k, _, v = o.partition("=")
        try:
            out[k.strip()] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k.strip()] = v
    return out


def get_config(dataset, opts=None, **overrides):
    cfg = load_yaml(dataset)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    cfg.update(parse_opts(opts))
    return cfg


TEST_SETS = {d: load_yaml(d)["test_sets"] for d in DATASETS}
CAPTION_FILES = {d: load_yaml(d)["caption_files"] for d in DATASETS}
