"""Candidate construction from caller-supplied graph histories and query edges."""
from types import SimpleNamespace
import numpy as np
from .windows import select_high_impact_windows

def edge_touch_score(edge, important_nodes):
    u, v = int(edge[0]), int(edge[1])
    score = 0
    if u in important_nodes:
        score += 1
    if v in important_nodes:
        score += 1
    return score


def normalize_edge(edge):
    u, v = map(int, edge)
    return tuple(sorted((u, v)))


def snapshot_candidates(adjs, query_edges, query_labels, target_ts, *, seed,
                        topk_nodes=40, pairs_per_window=60, query_pool_size=240):
    """Build the snapshot candidate pool using validation queries, not test queries."""
    args = SimpleNamespace(pairs_per_window=pairs_per_window, query_pool_size=query_pool_size)
    rng = np.random.default_rng(seed)
    windows = select_high_impact_windows(adjs, num_windows=target_ts - 1,
        topk_nodes=topk_nodes, min_t=1, max_t=target_ts - 1)
    query_edges = np.asarray(query_edges, dtype=np.int64)
    query_labels = np.asarray(query_labels, dtype=np.int64)
    if query_edges.ndim != 2 or query_edges.shape[1] != 2 or len(query_labels) != len(query_edges):
        raise ValueError("Expected aligned query edges and labels")
    secret_tuples = []
    per_window_stats = []
    next_id = 0

    for window in windows:
        important_nodes = set(int(x) for x in window["top_nodes"])

        touch_scores = np.asarray([
            edge_touch_score(edge, important_nodes)
            for edge in query_edges
        ])

        preferred = np.where(touch_scores > 0)[0]
        if len(preferred) < 2:
            preferred = np.arange(len(query_edges))

        shuffled = rng.permutation(preferred)
        order = np.argsort(-touch_scores[shuffled], kind="stable")
        ranked = shuffled[order]

        pool_size = min(args.query_pool_size, len(ranked))
        pool = ranked[:pool_size]

        if len(pool) < 2:
            continue

        used_index_pairs = set()
        created = 0
        attempts = 0
        max_attempts = args.pairs_per_window * 200

        while created < args.pairs_per_window and attempts < max_attempts:
            attempts += 1

            chosen = rng.choice(pool, size=2, replace=False)
            q1_idx = int(chosen[0])
            q2_idx = int(chosen[1])

            index_pair = tuple(sorted((q1_idx, q2_idx)))
            if index_pair in used_index_pairs:
                continue

            q1 = query_edges[q1_idx]
            q2 = query_edges[q2_idx]

            if normalize_edge(q1) == normalize_edge(q2):
                continue

            used_index_pairs.add(index_pair)

            placeholder_bit = int(next_id % 2)

            item = {
                "id": next_id,
                "t": int(window["t"]),
                "before_end": int(window["before_end"]),
                "after_end": int(window["after_end"]),
                "bit": placeholder_bit,
                "q1": [int(q1[0]), int(q1[1])],
                "q2": [int(q2[0]), int(q2[1])],
                "q1_idx": q1_idx,
                "q2_idx": q2_idx,
                "q1_label": int(query_labels[q1_idx]),
                "q2_label": int(query_labels[q2_idx]),
                "q1_touch_score": int(touch_scores[q1_idx]),
                "q2_touch_score": int(touch_scores[q2_idx]),
                "window_score": float(window["score"]),
                "structural_change": int(window["structural_change"]),
                "top_nodes": [int(x) for x in window["top_nodes"]],
            }

            secret_tuples.append(item)
            next_id += 1
            created += 1

        per_window_stats.append({
            "t": int(window["t"]),
            "window_score": float(window["score"]),
            "query_pool_size": int(len(pool)),
            "num_candidates": int(created),
            "attempts": int(attempts),
        })

    return secret_tuples, per_window_stats


def event_candidates(src, dst, ts, validation_indices, *, seed,
                     num_candidates=2048, min_gap_events=20,
                     max_gap_events=500, edge_window=100):
    """Sample event-stream candidates from a supervision-disjoint validation split.

    Arrays must share the original training-stream indexing; validation_indices
    are positions in those arrays, not indices into an independently sorted subset.
    """
    args = SimpleNamespace(num_candidates=num_candidates, min_gap_events=min_gap_events,
                           max_gap_events=max_gap_events, edge_window=edge_window)
    rng = np.random.default_rng(seed)
    validation_indices = np.sort(np.asarray(validation_indices, dtype=np.int64))
    src, dst, ts = map(np.asarray, (src, dst, ts))
    if len(src) != len(dst) or len(src) != len(ts):
        raise ValueError("Event arrays must be aligned")
    if np.any(validation_indices < 0) or np.any(validation_indices >= len(src)):
        raise ValueError("Validation indices out of range")
    if not 0 < min_gap_events <= max_gap_events or num_candidates <= 0 or edge_window < 0:
        raise ValueError("Invalid sampling parameters")
    n = len(validation_indices)
    if n <= args.max_gap_events + 2:
        raise ValueError(f"validation split too small: {n}")

    candidates = []
    seen = set()
    attempts = 0
    max_attempts = args.num_candidates * 300

    while len(candidates) < args.num_candidates and attempts < max_attempts:
        attempts += 1

        before_pos = int(rng.integers(0, n - args.max_gap_events - 2))
        gap = int(rng.integers(args.min_gap_events, args.max_gap_events + 1))
        after_pos = before_pos + gap

        before_idx = int(validation_indices[before_pos])
        after_idx = int(validation_indices[after_pos])

        lo = max(0, after_pos - args.edge_window)
        hi = min(n, after_pos + args.edge_window + 1)

        q1_idx = after_idx
        q2_pos = int(rng.integers(lo, hi))
        q2_idx = int(validation_indices[q2_pos])

        if q1_idx == q2_idx:
            continue

        q1 = (int(src[q1_idx]), int(dst[q1_idx]))
        q2 = (int(src[q2_idx]), int(dst[q2_idx]))

        if q1 == q2:
            continue

        time_before = float(ts[before_idx])
        time_after = float(ts[after_idx])

        if not time_after > time_before:
            continue

        key = (q1, q2, round(time_before, 6), round(time_after, 6))
        if key in seen:
            continue
        seen.add(key)

        candidates.append({
            "candidate_id": len(candidates),
            "candidate_source": "formal_validation_indices_within_dyglib_train_data",
            "before_pos_in_validation": int(before_pos),
            "after_pos_in_validation": int(after_pos),
            "q2_pos_in_validation": int(q2_pos),
            "before_idx_in_train_data": int(before_idx),
            "after_idx_in_train_data": int(after_idx),
            "q1_idx_in_train_data": int(q1_idx),
            "q2_idx_in_train_data": int(q2_idx),
            "time_before": time_before,
            "time_after": time_after,
            "q1": [q1[0], q1[1]],
            "q2": [q2[0], q2[1]],
        })

    if len(candidates) < args.num_candidates:
        raise RuntimeError(f"only generated {len(candidates)} candidates after {attempts} attempts")

    return candidates


def rank_event_candidates(candidates):
    """Original GraphMixer pool ranking after obtaining clean responses."""
    ranked = sorted((dict(item) for item in candidates),
                    key=lambda item: item["abs_clean_response"], reverse=True)
    for rank, item in enumerate(ranked):
        item["rank_by_abs_response"] = rank
    return ranked
