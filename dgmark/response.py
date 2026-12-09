"""Paired temporal prediction responses; no dependency on a model implementation."""
import math
import torch


def paired_response(scores):
    """Last dimension: [q1 early, q1 late, q2 early, q2 late]."""
    if isinstance(scores, torch.Tensor):
        if scores.ndim == 0 or scores.shape[-1] != 4:
            raise ValueError("Expected four probability scores per carrier")
        return (scores[..., 1] - scores[..., 0]) - (scores[..., 3] - scores[..., 2])
    if len(scores) != 4:
        raise ValueError("Expected four probability scores per carrier")
    return (scores[1] - scores[0]) - (scores[3] - scores[2])


def carrier_scores(predict, carrier):
    """Call predict(edge, history_end) in the original four-score order.

    The callback must return a scalar link probability, using the appropriate
    snapshot prefix or event history. During training it must preserve gradients.
    """
    if "before_end" in carrier:
        early, late = carrier["before_end"], carrier["after_end"]
    else:
        early, late = carrier["time_before"], carrier["time_after"]
    if not early < late:
        raise ValueError("Expected early history before late history")
    q1, q2 = carrier["q1"], carrier["q2"]
    return [predict(q1, early), predict(q1, late), predict(q2, early), predict(q2, late)]


def carrier_response(predict, carrier):
    return paired_response(carrier_scores(predict, carrier))


def clean_candidate_responses(candidates, predict):
    """Annotate candidates with clean-model responses, preserving input order."""
    records = []
    with torch.no_grad():
        for item in candidates:
            r = float(carrier_response(predict, item))
            if not math.isfinite(r):
                raise ValueError("Non-finite clean response")
            records.append(dict(item, clean_response=r, abs_clean_response=abs(r),
                                clean_extracted_bit=int(r > 0), clean_bit=int(r > 0)))
    return records
