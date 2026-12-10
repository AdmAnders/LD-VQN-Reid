"""mAP / CMC evaluation. Only the query image itself (all rows with the same file name) is removed from its
own ranking; queries without any remaining true match are not counted."""
import numpy as np
import torch

from .reranking import re_ranking
from .reranking_sparse import build_graph, rerank_rows


def _accumulate(distmat, q_p, g_p, q_n, g_n, st):
    for i in range(distmat.shape[0]):
        order = np.argsort(distmat[i], kind="stable")
        valid = order[g_n[order] != q_n[i]]                     # remove the query image itself
        matches = (g_p[valid] == q_p[i]).astype(np.int32)
        if matches.sum() > 0:
            st["valid"] += 1
            cmc_t = matches.cumsum()
            cmc_t[cmc_t > 1] = 1
            st["cmc"][:len(cmc_t)] += cmc_t
            st["cmc"][len(cmc_t):] += 1                         # gallery shorter than k: match already found
            pos = np.where(matches == 1)[0]
            st["mAP"] += np.mean([(j + 1) / (pos[j] + 1) for j in range(len(pos))])


def _summary(st, n):
    n = max(st["valid"], 1)
    c = st["cmc"] / n
    r = lambda k: float(c[min(k, len(c)) - 1])
    return {"mAP": float(st["mAP"] / n), "rank1": r(1), "rank5": r(5), "rank10": r(10), "valid_queries": st["valid"]}


def evaluate_all_vs_all(f, p, n, rerank=(20, 6, 0.3), block=128):
    """Every row is a query against all rows (one graph node per row). Returns the evaluate_features dict."""
    p, n = np.asarray(p), np.asarray(n)
    f = f.float()
    graph = build_graph(f, int(rerank[0]), int(rerank[1]), block) if rerank else None
    st = {"mAP": 0.0, "cmc": np.zeros(len(p)), "valid": 0}
    st_rr = {"mAP": 0.0, "cmc": np.zeros(len(p)), "valid": 0}
    for a in range(0, len(p), block):
        rows = np.arange(a, min(a + block, len(p)))
        raw = (2 - 2 * f[rows] @ f.t()).float().numpy()
        _accumulate(raw, p[rows], p, n[rows], n, st)
        if graph is not None:
            _accumulate(rerank_rows(raw, rows, graph, float(rerank[2])), p[rows], p, n[rows], n, st_rr)
    return {"without_reranking": _summary(st, len(p)),
            "with_reranking": _summary(st_rr, len(p)) if graph is not None else None}


def evaluate_features(q_f, g_f, q_p, g_p, q_n, g_n, rerank=(20, 6, 0.3), max_rerank=45000, chunk=1000):
    """q_f / g_f: L2-normalised features. Returns {'without_reranking': {...}, 'with_reranking': {...} or None}."""
    q_p, g_p, q_n, g_n = np.asarray(q_p), np.asarray(g_p), np.asarray(q_n), np.asarray(g_n)
    st = {"mAP": 0.0, "cmc": np.zeros(len(g_p)), "valid": 0}
    for s in range(0, len(q_p), chunk):
        d = (2 - 2 * torch.mm(q_f[s:s + chunk], g_f.t())).numpy()
        _accumulate(d, q_p[s:s + chunk], g_p, q_n[s:s + chunk], g_n, st)
    out = {"without_reranking": _summary(st, len(q_p)), "with_reranking": None}
    if rerank and len(q_p) + len(g_p) <= max_rerank:
        k1, k2, lam = rerank
        rr = re_ranking((2 - 2 * torch.mm(q_f, g_f.t())).numpy(), (2 - 2 * torch.mm(q_f, q_f.t())).numpy(),
                        (2 - 2 * torch.mm(g_f, g_f.t())).numpy(), int(k1), int(k2), lam)
        st = {"mAP": 0.0, "cmc": np.zeros(len(g_p)), "valid": 0}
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
