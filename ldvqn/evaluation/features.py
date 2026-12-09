"""Feature extraction (L2-normalised BNNeck features)."""
import torch
import torch.nn.functional as F
from tqdm import tqdm


@torch.no_grad()
def extract_features(model, loader, device, desc="Encoding"):
    model.eval()
    feats = []
    for img, ids, msk, _, _ in tqdm(loader, desc=desc, mininterval=30):
        feats.append(model(img.to(device), ids.to(device), msk.to(device)).float().cpu())
    return F.normalize(torch.cat(feats), p=2, dim=1)
