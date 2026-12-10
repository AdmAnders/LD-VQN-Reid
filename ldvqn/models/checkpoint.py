"""Loading LD-VQN checkpoints (training checkpoints, best_model.pth and the released weights).

Key layouts of transformers 4.x and 5.x are both accepted."""
import json
import os

import torch

from .ld_vqn import LDVQN


# ---------------------------------------------------------------- checkpoints
def read_state_dict(path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("model_state_dict", "model", "state_dict"):          # training checkpoints of other scripts
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
            break
    for prefix in ("module.", "_orig_mod."):                          # DataParallel / torch.compile
        if state and all(k.startswith(prefix) for k in state):
            state = {k[len(prefix):]: v for k, v in state.items()}
    return state


def adapt_state_dict(state, model):
    """CLIP keys are 'vision_encoder.vision_model.*' in transformers 4.x and 'vision_encoder.*' in 5.x."""
    keys = set(model.state_dict())
    old, new = "vision_encoder.vision_model.", "vision_encoder."
    if any(k.startswith(old) for k in state) and not any(k.startswith(old) for k in keys):
        state = {(new + k[len(old):] if k.startswith(old) else k): v for k, v in state.items()}
    elif any(k.startswith(old) for k in keys) and not any(k.startswith(old) for k in state):
        state = {(old + k[len(new):] if k.startswith(new) else k): v for k, v in state.items()}
    return {k: v for k, v in state.items() if k in keys or not k.endswith("position_ids")}


def load_model_from_checkpoint(path, cfg):
    """Builds LD-VQN with the sizes stored in the checkpoint (classes, latent nodes, D-TCR blocks) and loads it."""
    state = read_state_dict(path)
    cfg = dict(cfg)
    cfg["num_components"] = state["fusion_module.0.component_nodes"].shape[1]
    cfg["q_layers"] = len({k.split(".")[1] for k in state if k.startswith("fusion_module.")})
    cfg["dtcr_version"] = 2 if "fusion_module.0.norm4.weight" in state else 1
    side = os.path.join(os.path.dirname(os.path.abspath(path)), "config.json")   # written by tools/train.py
    if os.path.isfile(side):
        with open(side) as f:
            trained = json.load(f).get("clip_layers")
        if trained and list(trained) != list(cfg["clip_layers"]):
            print(f"[weights] using clip_layers={trained} from {side} (config had {cfg['clip_layers']})", flush=True)
            cfg["clip_layers"] = list(trained)
    n_levels = len({k.split(".")[2] for k in state if k.startswith("ml_adapter.adapters.")})
    if n_levels != len(cfg["clip_layers"]):
        raise RuntimeError(f"checkpoint has {n_levels} Multi-Level Adapter levels, config clip_layers={cfg['clip_layers']} "
                           f"- pass the CLIP layers the weights were trained with, e.g. --opts 'clip_layers=[5,11,17,23]'")
    model = LDVQN(state["classifier.weight"].shape[0], cfg)
    missing, unexpected = model.load_state_dict(adapt_state_dict(state, model), strict=False)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint does not match LD-VQN\n missing: {missing[:5]}\n unexpected: {unexpected[:5]}")
    print(f"[weights] {path}: {state['classifier.weight'].shape[0]} classes, {cfg['num_components']} latent nodes, "
          f"{cfg['q_layers']} D-TCR blocks (v{cfg['dtcr_version']}), {n_levels} CLIP levels - all keys matched", flush=True)
    return model
