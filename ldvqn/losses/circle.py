"""Circle loss (Sun et al., CVPR 2020) - used for VeRi-Wild."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CircleLoss(nn.Module):
    def __init__(self, m=0.25, gamma=32):
        super().__init__()
        self.m, self.gamma = m, gamma
        self.soft_plus = nn.Softplus()

    def forward(self, feats, labels):
        feats = F.normalize(feats, p=2, dim=1)
        sim_mat = torch.mm(feats, feats.t())
        bs = feats.size(0)
        mask_pos = labels.view(bs, 1).eq(labels.view(1, bs)).float()
        mask_neg = 1 - mask_pos
        mask_pos.fill_diagonal_(0)
        if mask_pos.sum() == 0:
            return torch.tensor(0.0, device=feats.device, requires_grad=True)
        ap = torch.clamp_min(-sim_mat.detach() + 1 + self.m, min=0.)
        an = torch.clamp_min(sim_mat.detach() + self.m, min=0.)
        logit_p = -ap * (sim_mat - (1 - self.m)) * self.gamma
        logit_n = an * (sim_mat - self.m) * self.gamma
        inf = 1e9
        logit_p = logit_p - (1 - mask_pos) * inf
        logit_n = logit_n - (1 - mask_neg) * inf
        return self.soft_plus(torch.logsumexp(logit_n, dim=1) + torch.logsumexp(logit_p, dim=1)).mean()
