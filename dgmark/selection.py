"""Gradient-aligned carrier selection with clean-match balance."""
import random
from collections import Counter, defaultdict
from types import SimpleNamespace
import numpy as np
import torch
from .response import carrier_response

def get_response(rec):
    for key in ["clean_response", "response", "delta", "score"]:
        if key in rec and rec[key] is not None:
            return float(rec[key])
    return None


def get_clean_bit(rec, response):
    for key in ["clean_extracted_bit", "clean_bit", "extracted_bit"]:
        if key in rec and rec[key] is not None:
            return int(rec[key])
    if response is None:
        return None
    return 1 if response > 0 else 0


def nodes_of(rec):
    nodes = []
    for key in ["q1", "q2", "edge1", "edge2"]:
        val = rec.get(key)
        if isinstance(val, (list, tuple)) and len(val) >= 2:
            nodes.append(int(val[0]))
            nodes.append(int(val[1]))
    return nodes


def window_of(rec):
    for key in ["t", "before_end", "window", "snapshot", "target_ts"]:
        if key in rec and rec[key] is not None:
            try:
                return int(rec[key])
            except Exception:
                return str(rec[key])
    return "NA"


def make_target_pairs(num_bits, seed):
    if num_bits % 2 != 0:
        raise ValueError("num_bits must be even")

    owner_bits = [0] * (num_bits // 2) + [1] * (num_bits - num_bits // 2)
    desired = [True] * (num_bits // 2) + [False] * (num_bits - num_bits // 2)

    rng = random.Random(seed)
    rng.shuffle(owner_bits)
    rng.shuffle(desired)

    return list(zip(owner_bits, desired))


def canonical_source_pool_id(rec, fallback):
    value = rec.get("source_pool_id", rec.get("id", fallback))
    try:
        return int(value)
    except Exception:
        return str(value)


def old_selector_prefilter_score(rec):
    rid = rec.get("source_pool_id", 0)
    try:
        rid_value = int(rid)
    except Exception:
        rid_value = 0
    return (
        float(rec.get("abs_clean_response", 999.0)),
        -float(rec.get("selection_score", 0.0)),
        rid_value,
    )


def flatten_grad(loss, params):
    gradients = torch.autograd.grad(
        loss,
        params,
        retain_graph=False,
        create_graph=False,
        allow_unused=True,
    )

    vecs = []
    for parameter, gradient in zip(params, gradients):
        if gradient is None:
            vecs.append(torch.zeros_like(parameter).reshape(-1).detach())
        else:
            vecs.append(gradient.detach().reshape(-1))
    if not vecs:
        return torch.zeros(1)
    return torch.cat(vecs)


def cosine(a, b, eps=1e-12):
    na = torch.norm(a)
    nb = torch.norm(b)
    if float(na.detach().cpu()) < eps or float(nb.detach().cpu()) < eps:
        return 0.0
    return float((torch.dot(a, b) / (na * nb + eps)).detach().cpu().item())


def select_final_from_scored(scored, args):
    targets = make_target_pairs(args.num_bits, args.seed)

    scored = sorted(
        scored,
        key=lambda x: (
            float(x.get("alignment_score", -1e9)),
            -float(x.get("abs_clean_response", 999.0)),
            float(x.get("cos_task_wm", -1e9)),
        ),
        reverse=True,
    )

    used_ids = set()
    node_count = Counter()
    window_count = Counter()
    final = []

    for bit_id, (owner_bit, desired_match) in enumerate(targets):
        required_clean_bit = owner_bit if desired_match else 1 - owner_bit

        chosen = None
        for rec in scored:
            if int(rec["owner_bit"]) != int(owner_bit):
                continue
            if int(rec["clean_extracted_bit"]) != int(required_clean_bit):
                continue
            if bool(rec["clean_match_owner"]) != bool(desired_match):
                continue

            rid = rec["source_pool_id"]
            if rid in used_ids:
                continue

            nodes = rec.get("_nodes", [])
            if nodes and any(node_count[n] >= args.max_node_reuse for n in nodes):
                continue

            win = rec.get("_window", "NA")
            if window_count[win] >= args.max_window_reuse:
                continue

            chosen = rec
            break

        if chosen is None:
            for rec in scored:
                if int(rec["owner_bit"]) != int(owner_bit):
                    continue
                if int(rec["clean_extracted_bit"]) != int(required_clean_bit):
                    continue
                if bool(rec["clean_match_owner"]) != bool(desired_match):
                    continue
                rid = rec["source_pool_id"]
                if rid in used_ids:
                    continue
                chosen = rec
                break

        if chosen is None:
            raise SystemExit(
                f"Failed to select bit_id={bit_id}, owner_bit={owner_bit}, "
                f"desired_match={desired_match}, required_clean_bit={required_clean_bit}. "
                f"Try relaxing min/max abs, top-pool, max-node-reuse, or max-window-reuse."
            )

        used_ids.add(chosen["source_pool_id"])
        for n in chosen.get("_nodes", []):
            node_count[n] += 1
        window_count[chosen.get("_window", "NA")] += 1

        out_rec = {k: v for k, v in chosen.items() if not k.startswith("_")}
        out_rec["id"] = int(bit_id)
        out_rec["bit"] = int(owner_bit)
        out_rec["owner_bit"] = int(owner_bit)
        out_rec["target_bit"] = int(owner_bit)
        out_rec["desired_clean_match"] = bool(desired_match)
        out_rec["correct"] = int(int(owner_bit) == int(out_rec["clean_extracted_bit"]))
        final.append(out_rec)

    return final, node_count, window_count


def prepare_snapshot_candidates(raw_items, *, min_abs=0.002, max_abs=0.080, top_pool=512):
    args = SimpleNamespace(min_abs=min_abs, max_abs=max_abs, top_pool=top_pool)
    candidates = []
    for idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            continue
        rec = dict(item)

        response = get_response(rec)
        clean_bit = get_clean_bit(rec, response)
        if response is None or clean_bit is None:
            continue
        if "q1" not in rec or "q2" not in rec:
            continue
        if "before_end" not in rec or "after_end" not in rec:
            continue

        abs_response = abs(float(response))
        if not (args.min_abs <= abs_response <= args.max_abs):
            continue

        rec["source_pool_id"] = canonical_source_pool_id(rec, idx)
        rec["clean_response"] = float(response)
        rec["response"] = float(response)
        rec["clean_extracted_bit"] = int(clean_bit)
        rec["abs_clean_response"] = abs_response
        rec["_nodes"] = nodes_of(rec)
        rec["_window"] = window_of(rec)
        candidates.append(rec)

    if not candidates:
        raise ValueError("No usable candidates after filtering.")

    candidates.sort(key=old_selector_prefilter_score)
    if args.top_pool > 0:
        candidates = candidates[: min(args.top_pool, len(candidates))]

    return candidates


def score_candidates(candidates, response_fn, params, g_task, *, alpha=1.0, beta=1.0,
                     gamma_clean_abs=0.5, grad_eps=1e-12, keep_gradient=False):
    """Score each carrier for both possible target bits.

    response_fn(record) must recompute a scalar differentiable paired response.
    g_task must be the reference task gradient in the same parameter order.
    The caller sets the clean model to eval mode and supplies its original
    task batches and history/neighbor-sampling configuration.
    """
    params = tuple(params)
    if not params:
        raise ValueError("Provide trainable parameters for gradient alignment")
    scored = []
    for idx, rec in enumerate(candidates):
        clean = float(rec["clean_response"])
        clean_bit = int(rec.get("clean_extracted_bit", clean > 0))
        for target_bit in (0, 1):
            sign = 1.0 if target_bit == 1 else -1.0
            item = dict(rec, bit=target_bit)
            r_push = response_fn(item)
            g_wm = flatten_grad(-sign * r_push, params)
            r_erase = response_fn(item)
            g_erase = flatten_grad(r_erase * r_erase, params)
            cos_task_wm = cosine(g_task, g_wm, eps=grad_eps)
            cos_task_erase = cosine(g_task, g_erase, eps=grad_eps)
            alignment_score = alpha * cos_task_wm - beta * cos_task_erase - gamma_clean_abs * abs(clean)
            result = dict(rec, owner_bit=target_bit, target_bit=target_bit,
                clean_bit=clean_bit, clean_extracted_bit=clean_bit,
                abs_clean_response=abs(clean), abs_clean_contrast_R0=abs(clean),
                clean_match_owner=(clean_bit == target_bit), desired_clean_match=(clean_bit == target_bit),
                cos_task_wm=cos_task_wm, cos_task_erase=cos_task_erase,
                alignment_score=alignment_score, scored_index=idx, source_index=idx, bit=target_bit)
            if keep_gradient:
                v = g_wm.detach().float().cpu()
                result["_g_wm_unit"] = v / (torch.norm(v) + 1e-12)
            scored.append(result)
    return scored


def select_snapshot(scored, *, num_bits, seed, max_node_reuse=3, max_window_reuse=4):
    """GCLSTM snapshot greedy selector, including its original diversity fallback."""
    args = SimpleNamespace(num_bits=num_bits, seed=seed, max_node_reuse=max_node_reuse,
                           max_window_reuse=max_window_reuse)
    if num_bits <= 0 or num_bits % 2:
        raise ValueError("num_bits must be positive and even")
    return select_final_from_scored(scored, args)[0]


def make_targets(num_bits, seed):
    if num_bits % 2 != 0:
        raise ValueError("num_bits must be even")
    owner_bits = [0] * (num_bits // 2) + [1] * (num_bits // 2)
    desired_match = [True] * (num_bits // 2) + [False] * (num_bits // 2)
    rng = random.Random(seed)
    rng.shuffle(owner_bits)
    rng.shuffle(desired_match)
    return list(zip(owner_bits, desired_match))


def select_snapshot_strict(scored_items, *, num_bits, seed, max_node_reuse=3, max_window_reuse=4):
    """DTFormer selection variant; does not relax the diversity constraints."""
    args = SimpleNamespace(num_bits=num_bits, seed=seed, max_node_reuse=max_node_reuse,
                           max_window_reuse=max_window_reuse)
    scored_items = list(scored_items)
    scored_items.sort(
        key=lambda r: (
            -float(r.get("alignment_score", -999.0)),
            float(r.get("abs_clean_response", 999.0)),
            int(r.get("source_pool_id", 0)) if str(r.get("source_pool_id", "0")).isdigit() else 0,
        )
    )

    by_required = defaultdict(list)
    for rec in scored_items:
        by_required[(int(rec["target_bit"]), int(rec["clean_extracted_bit"]))].append(rec)

    targets = make_targets(args.num_bits, args.seed)
    used = set()
    node_count = Counter()
    window_count = Counter()
    selected = []

    for bit_id, (owner_bit, desired) in enumerate(targets):
        required_clean_bit = owner_bit if desired else 1 - owner_bit
        pool = by_required[(int(owner_bit), int(required_clean_bit))]
        chosen = None
        for rec in pool:
            rid = str(rec["source_pool_id"])
            if rid in used:
                continue
            nodes = rec.get("_nodes", [])
            if nodes and any(node_count[n] >= args.max_node_reuse for n in nodes):
                continue
            win = rec.get("_window", "NA")
            if window_count[win] >= args.max_window_reuse:
                continue
            chosen = rec
            break
        if chosen is None:
            raise SystemExit(
                f"Failed to select bit_id={bit_id}, owner_bit={owner_bit}, desired={desired}, "
                f"required_clean_bit={required_clean_bit}. Relax top-pool, min/max-abs, max-node-reuse, or max-window-reuse."
            )

        used.add(str(chosen["source_pool_id"]))
        for n in chosen.get("_nodes", []):
            node_count[n] += 1
        window_count[chosen.get("_window", "NA")] += 1

        out_rec = {k: v for k, v in chosen.items() if not k.startswith("_")}
        out_rec["id"] = bit_id
        out_rec["bit"] = int(owner_bit)
        out_rec["owner_bit"] = int(owner_bit)
        out_rec["target_bit"] = int(owner_bit)
        out_rec["desired_clean_match"] = bool(desired)
        out_rec["clean_match_owner"] = bool(int(owner_bit) == int(out_rec["clean_extracted_bit"]))
        out_rec["correct"] = int(int(owner_bit) == int(out_rec["clean_extracted_bit"]))
        selected.append(out_rec)

    return selected
