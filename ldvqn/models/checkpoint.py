"""Loading LD-VQN checkpoints (training checkpoints, best_model.pth and the released weights).

Key layouts of transformers 4.x and 5.x are both accepted."""
import torch

from .ld_vqn import LDVQN


# ---------------------------------------------------------------- checkpoints
def read_state_dict(path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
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
    model = LDVQN(state["classifier.weight"].shape[0], cfg)
    missing, unexpected = model.load_state_dict(adapt_state_dict(state, model), strict=False)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint does not match LD-VQN\n missing: {missing[:5]}\n unexpected: {unexpected[:5]}")
    print(f"[weights] {path}: {state['classifier.weight'].shape[0]} classes, {cfg['num_components']} latent nodes, "
          f"{cfg['q_layers']} D-TCR blocks - all keys matched", flush=True)
    return model
