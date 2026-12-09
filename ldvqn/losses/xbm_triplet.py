"""Batch-hard triplet loss with a Cross-Batch Memory (XBM) of past embeddings."""
import torch
import torch.nn as nn


class CrossBatchMemory(nn.Module):
    def __init__(self, memory_size, feature_dim):
        super().__init__()
        self.memory_size = memory_size
        self.register_buffer("feats", torch.zeros(memory_size, feature_dim))
        self.register_buffer("targets", torch.zeros(memory_size, dtype=torch.long))
        self.ptr, self.is_full = 0, False

    def get(self):
        return (self.feats, self.targets) if self.is_full else (self.feats[:self.ptr], self.targets[:self.ptr])

    def enqueue_dequeue(self, feats, targets):
        q = feats.size(0)
        if self.ptr + q > self.memory_size:
            self.feats[-q:] = feats
            self.targets[-q:] = targets
            self.ptr, self.is_full = 0, True
        else:
            self.feats[self.ptr:self.ptr + q] = feats
            self.targets[self.ptr:self.ptr + q] = targets
            self.ptr += q


class XBM_BatchHardTripletLoss(nn.Module):
    def __init__(self, margin=0.3):
        super().__init__()
        self.margin = margin
        self.ranking_loss = nn.MarginRankingLoss(margin=margin)

    def forward(self, inputs_q, targets_q, inputs_g=None, targets_g=None):
        if inputs_g is None:
            inputs_g, targets_g = inputs_q, targets_q
        n_q, n_g = inputs_q.size(0), inputs_g.size(0)
        dist = torch.pow(inputs_q, 2).sum(dim=1, keepdim=True).expand(n_q, n_g) + \
            torch.pow(inputs_g, 2).sum(dim=1, keepdim=True).expand(n_g, n_q).t()
        dist.addmm_(inputs_q, inputs_g.t(), beta=1, alpha=-2)
        dist = dist.clamp(min=1e-12).sqrt()
        mask = targets_q.view(n_q, 1).eq(targets_g.view(1, n_g))
        dist_ap, dist_an = [], []
        for i in range(n_q):
            pos = dist[i][mask[i]]
            dist_ap.append(pos.max().unsqueeze(0) if len(pos) > 0 else dist[i][i].unsqueeze(0))
            neg = dist[i][mask[i] == 0]
            dist_an.append(neg.min().unsqueeze(0) if len(neg) > 0 else torch.tensor([self.margin], device=dist.device))
        dist_ap, dist_an = torch.cat(dist_ap), torch.cat(dist_an)
        return self.ranking_loss(dist_an, dist_ap, torch.ones_like(dist_an))
