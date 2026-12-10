"""Orthogonal disentanglement loss on the latent component nodes.

mode "fro"    : ||N N^T - I||_F on the learned nodes (1, M, C)             (version-1 recipes)
mode "fro_sq" : mean over the batch of ||N_b N_b^T - I||_F^2 on the visually
                grounded nodes (B, M, C), computed in fp32                  (VehicleID recipe)
"""
import torch
import torch.nn.functional as F


def orthogonal_disentanglement_loss(nodes, mode="fro"):
    if mode == "fro":
        n = F.normalize(nodes.squeeze(0), p=2, dim=-1)
        return torch.norm(n @ n.t() - torch.eye(n.shape[0], device=n.device), p="fro")
    n = F.normalize(nodes.float(), p=2, dim=-1)
    with torch.autocast(device_type=n.device.type, enabled=False):
        gram = n @ n.transpose(-1, -2)
        eye = torch.eye(n.shape[-2], device=n.device, dtype=n.dtype)
        return (gram - eye).square().sum(dim=(-2, -1)).mean()
