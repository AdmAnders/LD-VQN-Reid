"""P x K identity sampler: every batch holds batch_size / num_instances identities with num_instances images each."""
import copy
import random
from collections import defaultdict

import numpy as np
import torch


class RandomIdentitySampler(torch.utils.data.sampler.Sampler):
    def __init__(self, labels, batch_size, num_instances):
        self.num_instances = num_instances
        if batch_size < num_instances or batch_size % num_instances:
            raise ValueError(f"batch_size ({batch_size}) must be a multiple of num_instances ({num_instances})")
        self.num_pids_per_batch = batch_size // num_instances
        self.index_dic = defaultdict(list)
        for index, pid in enumerate(labels):
            self.index_dic[pid].append(index)
        self.pids = list(self.index_dic.keys())
        self.length = 0
        for pid in self.pids:
            num = max(len(self.index_dic[pid]), self.num_instances)
            self.length += num - num % self.num_instances

    def __iter__(self):
        batch_idxs_dict = defaultdict(list)
        for pid in self.pids:
            idxs = copy.deepcopy(self.index_dic[pid])
            if len(idxs) < self.num_instances:
                idxs = np.random.choice(idxs, size=self.num_instances, replace=True).tolist()
            random.shuffle(idxs)
            batch_idxs = []
            for idx in idxs:
                batch_idxs.append(idx)
                if len(batch_idxs) == self.num_instances:
                    batch_idxs_dict[pid].append(batch_idxs)
                    batch_idxs = []
        avai_pids = copy.deepcopy(self.pids)
        final_idxs = []
        while len(avai_pids) >= self.num_pids_per_batch:
            for pid in random.sample(avai_pids, self.num_pids_per_batch):
                if batch_idxs_dict[pid]:
                    final_idxs.extend(batch_idxs_dict[pid].pop(0))
                if not batch_idxs_dict[pid]:
                    avai_pids.remove(pid)
        return iter(final_idxs)

    def __len__(self):
        return self.length


def epoch_batches(labels, batch_size, num_instances, seed):
    """P x K batches of one epoch, fully determined by `seed` (seed + epoch), so that training can resume in
    the middle of an epoch at an exact batch offset. Same policy as RandomIdentitySampler."""
    if batch_size < num_instances or batch_size % num_instances:
        raise ValueError(f"batch_size ({batch_size}) must be a multiple of num_instances ({num_instances})")
    rng = random.Random(seed)
    by_id = defaultdict(list)
    for i, pid in enumerate(labels):
        by_id[pid].append(i)
    K, P = num_instances, batch_size // num_instances
    groups = {}
    for pid in sorted(by_id):
        idx = list(by_id[pid])
        if len(idx) < K:
            idx = rng.choices(idx, k=K)
        rng.shuffle(idx)
        groups[pid] = [idx[j:j + K] for j in range(0, len(idx) - K + 1, K)]
    active, batches = sorted(groups), []
    while len(active) >= P:
        batch = []
        for pid in rng.sample(active, P):
            batch += groups[pid].pop()
            if not groups[pid]:
                active.remove(pid)
        batches.append(batch)
    return batches
