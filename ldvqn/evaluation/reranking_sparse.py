"""k-reciprocal re-ranking on a single graph when query set == gallery set (all-vs-all protocols).

Each (image, caption) row is one graph node, instead of the two copies the generic query/gallery
implementation builds when the same rows are passed as query and as gallery. The algorithm is the
original one (Zhong et al., 2017) - same k1 / k2 / lambda, same squared distances normalised by
the row maximum - in sparse form, so that test sets of 25 000 rows fit in memory.
"""
import numpy as np
import scipy.sparse as sp
import torch
from tqdm import tqdm


def _dist(x, y):
    return (2.0 - 2.0 * (x @ y.T)).float()


@torch.no_grad()
def build_graph(feats, k1=20, k2=6, block=128):
    N = len(feats)
    k1, k2 = min(k1, N - 1), min(k2, N)
    if N < 2 or k1 < 1 or k2 < 1:
        raise ValueError("graph too small for re-ranking")
    width = max(k1 + 1, k2)
    top = np.empty((N, width), np.int32)
    maxd = np.empty(N, np.float32)
    for a in tqdm(range(0, N, block), desc="Re-ranking graph", mininterval=30):
        d = _dist(feats[a:a + block], feats).square()
        maxd[a:a + block] = d.amax(dim=1).clamp_min(1e-12).cpu().numpy()
        top[a:a + block] = torch.argsort(d, dim=1, stable=True)[:, :width].cpu().numpy()

    def recip(i, k):
        fw = top[i, :k + 1]
        return fw[np.any(top[fw, :k + 1] == i, axis=1)]

    half = int(np.around(k1 / 2))
    rec = [recip(i, k1) for i in range(N)]
    rec_half = [recip(i, half) for i in range(N)]
    fc = feats.cpu().numpy()
    indptr, cols, vals = [0], [], []
    for i in range(N):
        r = rec[i]
        exp = [r] + [h for h in (rec_half[j] for j in r) if len(np.intersect1d(h, r)) > (2.0 / 3.0) * len(h)]
        ix = np.unique(np.concatenate(exp)) if len(r) else np.array([i], np.int32)
        ds = (2.0 - 2.0 * fc[ix] @ fc[i]) ** 2 / maxd[i]
        w = np.exp(-ds).astype(np.float32)
        cols.extend(ix.tolist())
        vals.extend((w / w.sum()).tolist())
        indptr.append(len(cols))
    V = sp.csr_matrix((np.asarray(vals, np.float32), np.asarray(cols, np.int32), np.asarray(indptr, np.int64)),
                      shape=(N, N))
    if k2 > 1:                                           # local query expansion
        E = sp.csr_matrix((np.full(N * k2, 1.0 / k2, np.float32), top[:, :k2].ravel(),
                           np.arange(0, (N + 1) * k2, k2, dtype=np.int64)), shape=(N, N))
        V = (E @ V).tocsr()
    V.sum_duplicates()
    V.sort_indices()
    C = V.tocsc()
    C.sort_indices()
    return V, C, maxd


def rerank_rows(raw, rows, graph, lam=0.3):
    """raw: (len(rows), N) distances 2-2cos of the given query rows to all N nodes."""
    V, C, maxd = graph
    out = np.empty_like(raw, dtype=np.float32)
    for j, i in enumerate(rows):
        acc = np.zeros(V.shape[0], np.float32)
        for p in range(V.indptr[i], V.indptr[i + 1]):
            col, val = V.indices[p], V.data[p]
            lo, hi = C.indptr[col:col + 2]
            acc[C.indices[lo:hi]] += np.minimum(val, C.data[lo:hi])
        acc = np.clip(acc, 0, 1)
        out[j] = (1 - lam) * (1 - acc / (2 - acc)) + lam * (raw[j] ** 2 / maxd[i])
    return out
