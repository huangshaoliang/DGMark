"""Event-stream diversity constraints and conflict-aware selection variants."""
import random
from collections import Counter
from types import SimpleNamespace
import numpy as np
import torch

def edge_pair(q):
    if isinstance(q, dict):
        if "src" in q and "dst" in q:
            return int(q["src"]), int(q["dst"])
        if "u" in q and "v" in q:
            return int(q["u"]), int(q["v"])
    return int(q[0]), int(q[1])


def get_field(c, names, default=None):
    for n in names:
        if n in c:
            return c[n]
    return default


def time_before(c):
    return float(get_field(c, ["time_before", "t_before", "before_time", "before_ts", "before"], 0.0))


def time_after(c):
    return float(get_field(c, ["time_after", "t_after", "after_time", "after_ts", "after"], time_before(c)))


def balanced_bits(n, seed):
    rng = random.Random(seed)
    bits = [0] * (n // 2) + [1] * (n - n // 2)
    rng.shuffle(bits)
    return bits


def make_time_buckets(candidates, num_buckets):
    mids = [0.5 * (time_before(c) + time_after(c)) for c in candidates]
    if not mids:
        return []

    qs = np.quantile(mids, np.linspace(0, 1, num_buckets + 1)[1:-1])

    def tbucket(c):
        x = 0.5 * (time_before(c) + time_after(c))
        return int(np.searchsorted(qs, x, side="right"))

    return tbucket


def canonical_edge(e):
    return tuple(sorted((int(e[0]), int(e[1]))))


def time_bucket(c, min_t, max_t, num_buckets):
    if max_t <= min_t:
        return 0
    x = (float(c["time_after"]) - min_t) / (max_t - min_t + 1e-12)
    b = int(x * num_buckets)
    return max(0, min(num_buckets - 1, b))


def select_event(scored, *, num_bits, seed, max_node_reuse=3, max_time_bucket_reuse=8):
    """GraphMixer greedy selection on pre-scored candidates with time_bucket."""
    if num_bits <= 0 or num_bits % 2:
        raise ValueError("num_bits must be positive and even")
    args = SimpleNamespace(num_bits=num_bits, seed=seed, max_node_reuse=max_node_reuse,
                           max_time_bucket_reuse=max_time_bucket_reuse)
    bits = balanced_bits(num_bits, seed)
    scored = list(scored)
    scored.sort(key=lambda x: x["alignment_score"], reverse=True)

    selected = []
    used_edges = set()
    used_nodes = Counter()
    used_source = set()
    time_use = Counter()

    # Clean-match-balanced constraint:
    # exactly half of selected carriers should already match the owner bit on the clean model,
    # and the other half should not. This avoids degenerating into a clean-model fingerprint.
    desired_clean_match_flags = [True] * (args.num_bits // 2) + [False] * (args.num_bits - args.num_bits // 2)
    rng_balance = random.Random(args.seed + 777)
    rng_balance.shuffle(desired_clean_match_flags)

    desired_clean_match_counter = Counter()

    for bit_id, target_bit in enumerate(bits):
        desired_match = bool(desired_clean_match_flags[bit_id])
        chosen = None

        for item in scored:
            if item["target_bit"] != target_bit:
                continue

            item_clean_match = bool(item["clean_bit"] == item["target_bit"])
            if item_clean_match != desired_match:
                continue

            if item["source_index"] in used_source:
                continue

            e1 = tuple(item["q1"])
            e2 = tuple(item["q2"])

            if e1 in used_edges or e2 in used_edges:
                continue

            nodes = [e1[0], e1[1], e2[0], e2[1]]
            if any(used_nodes[n] >= args.max_node_reuse for n in nodes):
                continue

            if time_use[item["time_bucket"]] >= args.max_time_bucket_reuse:
                continue

            chosen = dict(item)
            chosen["bit_id"] = int(bit_id)
            chosen["desired_clean_match"] = bool(desired_match)
            selected.append(chosen)

            desired_clean_match_counter[str(desired_match)] += 1
            used_source.add(item["source_index"])
            used_edges.add(e1)
            used_edges.add(e2)
            for n in nodes:
                used_nodes[n] += 1
            time_use[item["time_bucket"]] += 1
            break

        if chosen is None:
            # Report candidate availability for debugging.
            same_target = [x for x in scored if x["target_bit"] == target_bit]
            same_target_desired = [
                x for x in same_target
                if bool(x["clean_bit"] == x["target_bit"]) == desired_match
            ]
            raise SystemExit(
                f"failed to select bit_id={bit_id}, target_bit={target_bit}, "
                f"desired_clean_match={desired_match}; selected={len(selected)}, "
                f"scored={len(scored)}, same_target={len(same_target)}, "
                f"same_target_desired={len(same_target_desired)}"
            )

    selected.sort(key=lambda x: x["bit_id"])

    return selected


def select_event_conflict(scored, *, num_bits, max_node_reuse, max_time_bucket_reuse,
                          conflict_lambda, max_negative_pair_cos, balance_bonus):
    """DyGFormer conflict-aware variant; requires normalized push gradients."""
    if num_bits <= 0 or num_bits % 2:
        raise ValueError("num_bits must be positive and even")
    args = SimpleNamespace(num_bits=num_bits, max_node_reuse=max_node_reuse,
        max_time_bucket_reuse=max_time_bucket_reuse, conflict_lambda=conflict_lambda,
        max_negative_pair_cos=max_negative_pair_cos, balance_bonus=balance_bonus)
    scored = [dict(item) for item in scored]
    scored.sort(key=lambda x: x["alignment_score"], reverse=True)

    need_each_bit = args.num_bits // 2
    need_match = args.num_bits // 2

    selected = []
    used_mask = [False] * len(scored)
    used_edges = set()
    node_use = Counter()
    owner_count = Counter()
    match_count = Counter()
    bucket_count = Counter()

    def check_static_constraints(item):
        ob = int(item["owner_bit"])
        cm = bool(item["desired_clean_match"])
        bucket = int(item["time_bucket"])

        if owner_count[ob] >= need_each_bit:
            return False
        if match_count[cm] >= need_match:
            return False
        if bucket_count[bucket] >= args.max_time_bucket_reuse:
            return False

        q1e = canonical_edge(item["q1"])
        q2e = canonical_edge(item["q2"])
        if q1e in used_edges or q2e in used_edges:
            return False

        nodes = list({int(item["q1"][0]), int(item["q1"][1]), int(item["q2"][0]), int(item["q2"][1])})
        if any(node_use[n] >= args.max_node_reuse for n in nodes):
            return False

        return True

    def pair_conflict(item):
        if not selected:
            return 0.0, 0.0, 0.0

        g = item["_g_wm_unit"]
        vals = []
        for old_item in selected:
            vals.append(float(torch.dot(g, old_item["_g_wm_unit"])))

        neg = [max(0.0, -v) for v in vals]
        mean_neg = float(np.mean(neg)) if neg else 0.0
        max_neg = float(np.max(neg)) if neg else 0.0
        min_pair_cos = float(np.min(vals)) if vals else 0.0
        return mean_neg, max_neg, min_pair_cos

    while len(selected) < args.num_bits:
        best_i = None
        best_value = None
        best_stats = None

        for i, item in enumerate(scored):
            if used_mask[i]:
                continue
            if not check_static_constraints(item):
                continue

            mean_neg, max_neg, min_pair_cos = pair_conflict(item)

            # Hard gate against strongly opposite watermark-gradient directions.
            # If the gate becomes too strict, the fallback below relaxes it.
            if max_neg > args.max_negative_pair_cos:
                continue

            ob = int(item["owner_bit"])
            cm = bool(item["desired_clean_match"])

            owner_need = (need_each_bit - owner_count[ob]) / max(need_each_bit, 1)
            match_need = (need_match - match_count[cm]) / max(need_match, 1)

            adjusted = (
                float(item["alignment_score"])
                - args.conflict_lambda * (0.7 * max_neg + 0.3 * mean_neg)
                + args.balance_bonus * (owner_need + match_need)
            )

            if best_value is None or adjusted > best_value:
                best_value = adjusted
                best_i = i
                best_stats = (mean_neg, max_neg, min_pair_cos, adjusted)

        # Fallback: if the hard conflict gate blocks completion, keep the penalty but remove the gate.
        if best_i is None:
            print(f"warning: no feasible item under max_negative_pair_cos={args.max_negative_pair_cos}; relaxing gate at step {len(selected)}")
            for i, item in enumerate(scored):
                if used_mask[i]:
                    continue
                if not check_static_constraints(item):
                    continue

                mean_neg, max_neg, min_pair_cos = pair_conflict(item)
                ob = int(item["owner_bit"])
                cm = bool(item["desired_clean_match"])

                owner_need = (need_each_bit - owner_count[ob]) / max(need_each_bit, 1)
                match_need = (need_match - match_count[cm]) / max(need_match, 1)

                adjusted = (
                    float(item["alignment_score"])
                    - args.conflict_lambda * (0.7 * max_neg + 0.3 * mean_neg)
                    + args.balance_bonus * (owner_need + match_need)
                )

                if best_value is None or adjusted > best_value:
                    best_value = adjusted
                    best_i = i
                    best_stats = (mean_neg, max_neg, min_pair_cos, adjusted)

        if best_i is None:
            print("owner_count:", dict(owner_count))
            print("match_count:", {str(k): int(v) for k, v in match_count.items()})
            print("bucket_count:", dict(bucket_count))
            raise RuntimeError(f"selected only {len(selected)}/{args.num_bits}")

        item = scored[best_i]
        used_mask[best_i] = True

        item["bit_id"] = len(selected)
        item["_conflict_mean_neg"] = float(best_stats[0])
        item["_conflict_max_neg"] = float(best_stats[1])
        item["_conflict_min_pair_cos"] = float(best_stats[2])
        item["_conflict_adjusted_score"] = float(best_stats[3])

        selected.append(item)

        ob = int(item["owner_bit"])
        cm = bool(item["desired_clean_match"])
        bucket = int(item["time_bucket"])
        q1e = canonical_edge(item["q1"])
        q2e = canonical_edge(item["q2"])
        nodes = list({int(item["q1"][0]), int(item["q1"][1]), int(item["q2"][0]), int(item["q2"][1])})

        used_edges.add(q1e)
        used_edges.add(q2e)
        owner_count[ob] += 1
        match_count[cm] += 1
        bucket_count[bucket] += 1
        for n in nodes:
            node_use[n] += 1

    if len(selected) != args.num_bits:
        print("owner_count:", dict(owner_count))
        print("match_count:", {str(k): int(v) for k, v in match_count.items()})
        print("bucket_count:", dict(bucket_count))
        raise RuntimeError(f"selected only {len(selected)}/{args.num_bits}")

    return [{k: v for k, v in item.items() if k != "_g_wm_unit"} for item in selected]


def select_event_balanced(scored, *, num_bits, max_node_reuse, max_time_bucket_reuse):
    """DyGFormer greedy selection without the pair-conflict penalty."""
    if num_bits <= 0 or num_bits % 2:
        raise ValueError("num_bits must be positive and even")
    args = SimpleNamespace(num_bits=num_bits, max_node_reuse=max_node_reuse,
                           max_time_bucket_reuse=max_time_bucket_reuse)
    scored = [dict(item) for item in scored]
    scored.sort(key=lambda x: x["alignment_score"], reverse=True)

    need_each_bit = args.num_bits // 2
    need_match = args.num_bits // 2

    selected = []
    used_edges = set()
    node_use = Counter()
    owner_count = Counter()
    match_count = Counter()
    bucket_count = Counter()

    for item in scored:
        ob = int(item["owner_bit"])
        cm = bool(item["desired_clean_match"])
        bucket = int(item["time_bucket"])

        if owner_count[ob] >= need_each_bit:
            continue
        if match_count[cm] >= need_match:
            continue
        if bucket_count[bucket] >= args.max_time_bucket_reuse:
            continue

        q1e = canonical_edge(item["q1"])
        q2e = canonical_edge(item["q2"])
        if q1e in used_edges or q2e in used_edges:
            continue

        nodes = list({int(item["q1"][0]), int(item["q1"][1]), int(item["q2"][0]), int(item["q2"][1])})
        if any(node_use[n] >= args.max_node_reuse for n in nodes):
            continue

        item["bit_id"] = len(selected)
        selected.append(item)

        used_edges.add(q1e)
        used_edges.add(q2e)
        owner_count[ob] += 1
        match_count[cm] += 1
        bucket_count[bucket] += 1
        for n in nodes:
            node_use[n] += 1

        if len(selected) >= args.num_bits:
            break

    if len(selected) != args.num_bits:
        print("owner_count:", dict(owner_count))
        print("match_count:", {str(k): int(v) for k, v in match_count.items()})
        print("bucket_count:", dict(bucket_count))
        raise RuntimeError(f"selected only {len(selected)}/{args.num_bits}")

    return selected


def select_event_tgat(scored, *, num_bits, seed, rng, max_node_reuse, max_time_bucket_reuse):
    """TGAT selection; rng is the original caller's random generator state."""
    if num_bits <= 0 or num_bits % 2:
        raise ValueError("num_bits must be positive and even")
    args = SimpleNamespace(num_bits=num_bits, seed=seed, max_node_reuse=max_node_reuse,
                           max_time_bucket_reuse=max_time_bucket_reuse)
    desired_owner_bits = balanced_bits(args.num_bits, args.seed + 1)
    desired_clean_matches = [True] * (args.num_bits // 2) + [False] * (args.num_bits - args.num_bits // 2)
    rng.shuffle(desired_clean_matches)

    selected = []
    used_edges = set()
    node_use = Counter()
    time_bucket_use = Counter()

    scored = sorted(scored, key=lambda x: float(x["alignment_score"]), reverse=True)
    skipped = 0

    for bit_id, (owner_bit, want_match) in enumerate(zip(desired_owner_bits, desired_clean_matches)):
        chosen = None
        for item in scored:
            if int(item["owner_bit"]) != int(owner_bit):
                continue
            if bool(item["clean_match_owner"]) != bool(want_match):
                continue

            q1 = tuple(edge_pair(item["q1"]))
            q2 = tuple(edge_pair(item["q2"]))
            if q1 in used_edges or q2 in used_edges:
                continue

            nodes = [q1[0], q1[1], q2[0], q2[1]]
            if any(node_use[n] >= args.max_node_reuse for n in nodes):
                continue

            tb = int(item.get("time_bucket", 0))
            if time_bucket_use[tb] >= args.max_time_bucket_reuse:
                continue

            chosen = item
            break

        if chosen is None:
            skipped += 1
            # relaxed fallback: keep owner bit and clean-match constraint, relax diversity
            for item in scored:
                if int(item["owner_bit"]) == int(owner_bit) and bool(item["clean_match_owner"]) == bool(want_match):
                    q1 = tuple(edge_pair(item["q1"]))
                    q2 = tuple(edge_pair(item["q2"]))
                    if q1 not in used_edges and q2 not in used_edges:
                        chosen = item
                        break

        if chosen is None:
            raise RuntimeError(f"cannot select bit_id={bit_id}, owner_bit={owner_bit}, want_match={want_match}")

        q1 = tuple(edge_pair(chosen["q1"]))
        q2 = tuple(edge_pair(chosen["q2"]))
        used_edges.add(q1)
        used_edges.add(q2)
        for n in [q1[0], q1[1], q2[0], q2[1]]:
            node_use[n] += 1
        time_bucket_use[int(chosen.get("time_bucket", 0))] += 1

        chosen = dict(chosen)
        chosen["bit_id"] = int(bit_id)
        selected.append(chosen)

    return selected
