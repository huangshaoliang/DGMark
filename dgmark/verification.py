"""Score-only extraction and ownership verification."""
import math
import torch
from .response import carrier_scores
from .fisher_ownership_verification import build_report, normalize_bits

def _response_record(before_q1, before_q2, after_q1, after_q2, bit, value_prefix):
    delta_q1 = after_q1 - before_q1
    delta_q2 = after_q2 - before_q2
    response = delta_q1 - delta_q2
    extracted_bit = 1 if response > 0 else 0

    return {
        f"{value_prefix}_before_q1": before_q1,
        f"{value_prefix}_before_q2": before_q2,
        f"{value_prefix}_after_q1": after_q1,
        f"{value_prefix}_after_q2": after_q2,
        "delta_q1": delta_q1,
        "delta_q2": delta_q2,
        "response": response,
        "extracted_bit": extracted_bit,
        "correct": int(extracted_bit == int(bit)),
    }


@torch.no_grad()
def extract_bits(predict, carriers):
    records = []
    for item in carriers:
        q1_early, q1_late, q2_early, q2_late = map(float, carrier_scores(predict, item))
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in (q1_early,q1_late,q2_early,q2_late)):
            raise ValueError("Expected finite link probabilities in [0, 1]")
        bit = int(item["bit"])
        if bit not in (0, 1):
            raise ValueError("Owner bit must be binary")
        records.append(_response_record(q1_early, q2_early, q1_late, q2_late, bit, "prob"))
    return [item["extracted_bit"] for item in records]


def verify(owner_bits, extracted_bits, alpha=0.01):
    return build_report(normalize_bits(owner_bits, "owner_bits"),
                        normalize_bits(extracted_bits, "extracted_bits"), alpha, "prediction scores")
