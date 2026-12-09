import numpy as np


def sparse_edges(adj):
    """Return edge list from scipy sparse adjacency."""
    coo = adj.tocoo()
    return np.stack([coo.row, coo.col], axis=1)


def degree_vector(adj):
    """Directed graph: use in-degree + out-degree as temporal activity."""
    out_deg = np.asarray(adj.sum(axis=1)).reshape(-1)
    in_deg = np.asarray(adj.sum(axis=0)).reshape(-1)
    return in_deg + out_deg


def select_high_impact_windows(adjs, num_windows=32, topk_nodes=20, min_t=1, max_t=None):
    """
    Select natural evolution windows from real snapshot transitions.

    Window t means:
        H_before = snapshots[0 : t]
        H_after  = snapshots[0 : t + 1]

    The transition itself is:
        A_{t-1} -> A_t
    """
    if max_t is None:
        max_t = len(adjs) - 1

    windows = []

    for t in range(min_t, max_t + 1):
        prev_adj = adjs[t - 1].tocsr()
        curr_adj = adjs[t].tocsr()

        # Structural change size.
        diff = (curr_adj != prev_adj).astype(np.int8)
        structural_change = int(diff.nnz)

        # Node temporal degree growth.
        prev_deg = degree_vector(prev_adj)
        curr_deg = degree_vector(curr_adj)
        deg_delta = curr_deg - prev_deg
        abs_delta = np.abs(deg_delta)

        if abs_delta.size == 0:
            continue

        top_nodes = np.argsort(-abs_delta)[:topk_nodes]
        top_growth_score = float(abs_delta[top_nodes].sum())

        # Combined high-impact score.
        score = float(structural_change + top_growth_score)

        windows.append({
            "t": int(t),
            "before_end": int(t),
            "after_end": int(t + 1),
            "structural_change": structural_change,
            "top_growth_score": top_growth_score,
            "score": score,
            "top_nodes": [int(x) for x in top_nodes.tolist()],
        })

    windows = sorted(windows, key=lambda x: x["score"], reverse=True)
    return windows[:num_windows]
