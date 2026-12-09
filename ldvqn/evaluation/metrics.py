"""mAP / CMC evaluation. Only the query image itself (same file name) is removed from its own ranking."""
import numpy as np
import torch

from .reranking import re_ranking


def _accumulate(distmat, q_p, g_p, q_n, g_n, st):
    for i in range(distmat.shape[0]):
        order = np.argsort(distmat[i])
        valid = order[g_n[order] != q_n[i]]                     # remove the query image itself
        matches = (g_p[valid] == q_p[i]).astype(np.int32)
        if matches.sum() > 0:
            cmc_t = matches.cumsum()
            cmc_t[cmc_t > 1] = 1
            st["cmc"][:len(cmc_t)] += cmc_t
            pos = np.where(matches == 1)[0]
            st["mAP"] += np.mean([(j + 1) / (pos[j] + 1) for j in range(len(pos))])


def _summary(st, n):
    c = st["cmc"] / n
    r = lambda k: float(c[min(k, len(c)) - 1])
    return {"mAP": float(st["mAP"] / n), "rank1": r(1), "rank5": r(5), "rank10": r(10)}


def evaluate_features(q_f, g_f, q_p, g_p, q_n, g_n, rerank=(20, 6, 0.3), max_rerank=45000, chunk=1000):
    """q_f / g_f: L2-normalised features. Returns {'without_reranking': {...}, 'with_reranking': {...} or None}."""
    q_p, g_p, q_n, g_n = np.asarray(q_p), np.asarray(g_p), np.asarray(q_n), np.asarray(g_n)
    st = {"mAP": 0.0, "cmc": np.zeros(len(g_p))}
    for s in range(0, len(q_p), chunk):
        d = (2 - 2 * torch.mm(q_f[s:s + chunk], g_f.t())).numpy()
        _accumulate(d, q_p[s:s + chunk], g_p, q_n[s:s + chunk], g_n, st)
    out = {"without_reranking": _summary(st, len(q_p)), "with_reranking": None}
    if rerank and len(q_p) + len(g_p) <= max_rerank:
        k1, k2, lam = rerank
        rr = re_ranking((2 - 2 * torch.mm(q_f, g_f.t())).numpy(), (2 - 2 * torch.mm(q_f, q_f.t())).numpy(),
                        (2 - 2 * torch.mm(g_f, g_f.t())).numpy(), int(k1), int(k2), lam)
        st = {"mAP": 0.0, "cmc": np.zeros(len(g_p))}
        _accumulate(rr, q_p, g_p, q_n, g_n, st)
        out["with_reranking"] = _summary(st, len(q_p))
    elif rerank:
        print(f"   re-ranking skipped: {len(q_p) + len(g_p)} images > max_rerank {max_rerank} (RAM)", flush=True)
    return out


def format_result(name, r):
    s = []
    for mode in ("with_reranking", "without_reranking"):
        x = r.get(mode)
        if x:
            s.append(f"{name} | {mode:>18}: mAP {x['mAP']:.2%} | R1 {x['rank1']:.2%} | R5 {x['rank5']:.2%} | R10 {x['rank10']:.2%}")
    return "\n".join(s)
