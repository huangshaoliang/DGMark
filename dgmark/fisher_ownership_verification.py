#!/usr/bin/env python3
"""
One-sided Fisher exact ownership verification for DGMark.

The contingency table is

                    extracted 0   extracted 1
    owner 0             n00           n01
    owner 1             n10           n11

The paper uses a one-sided Fisher exact test with the alternative of
positive association (odds ratio > 1). Ownership is verified when
p_F <= alpha.

This script uses only the Python standard library.

Examples
--------
1. Read a DGMark verification JSON containing owner_bits/extracted_bits:

   python fisher_ownership_verification.py \
       --input watermarked_verify.json \
       --alpha 0.01 \
       --output fisher_verification.json

2. Read a DGMark log containing per-bit records with owner_bit and
   extracted_bit:

   python fisher_ownership_verification.py \
       --input owner_after.log \
       --output fisher_verification.json

3. Supply bit strings directly:

   python fisher_ownership_verification.py \
       --owner-bits 0011 \
       --extracted-bits 0011
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


OWNER_KEYS = ("owner_bits", "secret_bits", "target_bits")
EXTRACTED_KEYS = ("extracted_bits", "recovered_bits", "predicted_bits")


def normalize_bits(value: Any, field_name: str) -> List[int]:
    """Convert a bit string/list into a validated list of 0/1 integers."""
    if isinstance(value, str):
        stripped = value.strip()
        # Accepted formatting around bits: whitespace, commas, brackets,
        # quotes, underscores, and hyphens.
        residue = re.sub(r"[01\s,\[\]\(\)\"'_-]", "", stripped)
        if residue:
            raise ValueError(
                f"{field_name} contains unsupported characters: {residue[:40]!r}"
            )
        bits = [int(ch) for ch in re.findall(r"[01]", stripped)]
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        bits = []
        for index, item in enumerate(value):
            if isinstance(item, bool):
                bits.append(int(item))
            elif isinstance(item, int) and item in (0, 1):
                bits.append(item)
            elif isinstance(item, str) and item.strip() in ("0", "1"):
                bits.append(int(item.strip()))
            else:
                raise ValueError(
                    f"{field_name}[{index}] is not a binary value: {item!r}"
                )
    else:
        raise ValueError(
            f"{field_name} must be a bit string or a sequence of binary values"
        )

    if not bits:
        raise ValueError(f"{field_name} is empty")
    return bits


def bits_from_records(records: Any) -> Optional[Tuple[List[int], List[int]]]:
    """Extract owner/extracted bits from a list of per-bit dictionaries."""
    if not isinstance(records, list) or not records:
        return None

    parsed: List[Tuple[int, int, int]] = []
    for position, record in enumerate(records):
        if not isinstance(record, dict):
            return None
        if "owner_bit" not in record or "extracted_bit" not in record:
            return None

        bit_id_raw = record.get("bit_id", record.get("id", position))
        try:
            bit_id = int(bit_id_raw)
            owner_bit = int(record["owner_bit"])
            extracted_bit = int(record["extracted_bit"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid per-bit record at index {position}") from exc

        if owner_bit not in (0, 1) or extracted_bit not in (0, 1):
            raise ValueError(f"Non-binary per-bit record at index {position}")
        parsed.append((bit_id, owner_bit, extracted_bit))

    parsed.sort(key=lambda row: row[0])
    owner = [row[1] for row in parsed]
    extracted = [row[2] for row in parsed]
    return owner, extracted


def find_bits_in_json(document: Any, space: Optional[str]) -> Tuple[List[int], List[int]]:
    """Find owner_bits/extracted_bits or per-bit records in a JSON document."""
    if not isinstance(document, dict):
        raise ValueError("The JSON root must be an object")

    selected: Any = document
    if space is not None:
        spaces = document.get("spaces")
        if not isinstance(spaces, dict) or space not in spaces:
            available = sorted(spaces) if isinstance(spaces, dict) else []
            raise ValueError(
                f"Response space {space!r} is unavailable; available spaces: {available}"
            )
        selected = spaces[space]

    def search(node: Any) -> Optional[Tuple[List[int], List[int]]]:
        if isinstance(node, dict):
            owner_key = next((key for key in OWNER_KEYS if key in node), None)
            extracted_key = next((key for key in EXTRACTED_KEYS if key in node), None)
            if owner_key and extracted_key:
                return (
                    normalize_bits(node[owner_key], owner_key),
                    normalize_bits(node[extracted_key], extracted_key),
                )

            for records_key in ("details", "per_bit", "per_bit_summary", "records"):
                if records_key in node:
                    result = bits_from_records(node[records_key])
                    if result is not None:
                        return result

            for child in node.values():
                result = search(child)
                if result is not None:
                    return result

        elif isinstance(node, list):
            result = bits_from_records(node)
            if result is not None:
                return result
            for child in node:
                result = search(child)
                if result is not None:
                    return result
        return None

    found = search(selected)
    if found is None:
        raise ValueError(
            "Could not find owner_bits/extracted_bits or per-bit owner_bit/"
            "extracted_bit records in the JSON document"
        )
    return found


def find_bits_in_log(text: str) -> Tuple[List[int], List[int]]:
    """Extract per-bit records from a text log."""
    owner_pattern = re.compile(r"""["']owner_bit["']\s*:\s*([01])""")
    extracted_pattern = re.compile(r"""["']extracted_bit["']\s*:\s*([01])""")
    id_pattern = re.compile(r"""["'](?:bit_id|id)["']\s*:\s*(\d+)""")

    by_id: Dict[int, Tuple[int, int]] = {}
    without_id: List[Tuple[int, int]] = []

    for line_number, line in enumerate(text.splitlines(), start=1):
        owner_match = owner_pattern.search(line)
        extracted_match = extracted_pattern.search(line)
        if owner_match is None or extracted_match is None:
            continue

        pair = (int(owner_match.group(1)), int(extracted_match.group(1)))
        id_match = id_pattern.search(line)
        if id_match is None:
            without_id.append(pair)
            continue

        bit_id = int(id_match.group(1))
        previous = by_id.get(bit_id)
        if previous is not None and previous != pair:
            raise ValueError(
                f"Conflicting per-bit records for bit_id={bit_id} near line {line_number}"
            )
        by_id[bit_id] = pair

    if by_id:
        ordered = [by_id[index] for index in sorted(by_id)]
    else:
        ordered = without_id

    if not ordered:
        raise ValueError(
            "Could not find per-bit log records containing owner_bit and extracted_bit"
        )

    owner = [pair[0] for pair in ordered]
    extracted = [pair[1] for pair in ordered]
    return owner, extracted


def load_bits_from_input(path: Path, space: Optional[str]) -> Tuple[List[int], List[int]]:
    """Load a JSON verification file or a text log."""
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    text = path.read_text(encoding="utf-8", errors="replace")
    try:
        document = json.loads(text)
    except json.JSONDecodeError:
        return find_bits_in_log(text)
    return find_bits_in_json(document, space)


def hypergeom_probability(
    a: int, row0: int, col0: int, col1: int, total: int
) -> Fraction:
    """Probability of the top-left cell a under fixed margins."""
    return Fraction(
        math.comb(col0, a) * math.comb(col1, row0 - a),
        math.comb(total, row0),
    )


def fisher_exact_greater(n00: int, n01: int, n10: int, n11: int) -> Fraction:
    """
    One-sided Fisher exact p-value for positive association.

    This is equivalent to scipy.stats.fisher_exact(table, alternative="greater")
    for table = [[n00, n01], [n10, n11]].
    """
    row0 = n00 + n01
    row1 = n10 + n11
    col0 = n00 + n10
    col1 = n01 + n11
    total = row0 + row1

    lower = max(0, row0 - col1)
    upper = min(row0, col0)
    if not (lower <= n00 <= upper):
        raise ValueError("Invalid contingency table margins")

    p_value = Fraction(0, 1)
    for candidate_n00 in range(n00, upper + 1):
        p_value += hypergeom_probability(
            candidate_n00, row0=row0, col0=col0, col1=col1, total=total
        )
    return p_value


def odds_ratio_value(n00: int, n01: int, n10: int, n11: int) -> Any:
    numerator = n00 * n11
    denominator = n01 * n10
    if denominator == 0:
        if numerator > 0:
            return "Infinity"
        return None
    return numerator / denominator


def build_report(
    owner_bits: Sequence[int],
    extracted_bits: Sequence[int],
    alpha: float,
    source: str,
) -> Dict[str, Any]:
    if len(owner_bits) != len(extracted_bits):
        raise ValueError(
            f"Bit-length mismatch: owner={len(owner_bits)}, "
            f"extracted={len(extracted_bits)}"
        )
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")

    n00 = n01 = n10 = n11 = 0
    for owner_bit, extracted_bit in zip(owner_bits, extracted_bits):
        if owner_bit == 0 and extracted_bit == 0:
            n00 += 1
        elif owner_bit == 0 and extracted_bit == 1:
            n01 += 1
        elif owner_bit == 1 and extracted_bit == 0:
            n10 += 1
        else:
            n11 += 1

    num_bits = len(owner_bits)
    matches = n00 + n11
    p_fraction = fisher_exact_greater(n00, n01, n10, n11)
    p_value = float(p_fraction)
    log10_p = (
        math.log10(p_fraction.numerator) - math.log10(p_fraction.denominator)
    )

    warnings: List[str] = []
    if len(set(owner_bits)) < 2:
        warnings.append(
            "Owner bits contain only one class; a balanced owner signature is "
            "recommended for the paper's verification protocol."
        )
    if len(set(extracted_bits)) < 2:
        warnings.append("Extracted bits contain only one class.")

    report: Dict[str, Any] = {
        "source": source,
        "test": "Fisher exact test",
        "alternative": "greater (positive association)",
        "alpha": alpha,
        "num_bits": num_bits,
        "owner_bits": "".join(str(bit) for bit in owner_bits),
        "extracted_bits": "".join(str(bit) for bit in extracted_bits),
        "matches": matches,
        "hamming_distance": num_bits - matches,
        "watermark_success_rate": matches / num_bits,
        "contingency_table_definition": {
            "rows": ["owner_0", "owner_1"],
            "columns": ["extracted_0", "extracted_1"],
        },
        "contingency_table": [[n00, n01], [n10, n11]],
        "counts": {
            "n00": n00,
            "n01": n01,
            "n10": n10,
            "n11": n11,
        },
        "odds_ratio": odds_ratio_value(n00, n01, n10, n11),
        "p_fisher_one_sided": p_value,
        "p_fisher_one_sided_scientific": f"{p_value:.16e}",
        "log10_p_fisher_one_sided": log10_p,
        "verified": p_value <= alpha,
    }
    if warnings:
        report["warnings"] = warnings
    return report


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute DGMark's one-sided Fisher ownership-verification test."
    )
    parser.add_argument(
        "--input",
        type=Path,
        help=(
            "DGMark verification JSON or text log containing owner and extracted bits."
        ),
    )
    parser.add_argument(
        "--owner-bits",
        help="Owner bit string supplied directly, for example 001101.",
    )
    parser.add_argument(
        "--extracted-bits",
        help="Extracted bit string supplied directly, for example 001001.",
    )
    parser.add_argument(
        "--space",
        choices=("output", "encoder_cosine"),
        default=None,
        help="Optional response space when --input is a combined extraction JSON.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.01,
        help="Significance level used for ownership verification (default: 0.01).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path for the JSON report.",
    )
    args = parser.parse_args()

    direct_mode = args.owner_bits is not None or args.extracted_bits is not None
    if args.input is not None and direct_mode:
        parser.error("Use either --input or direct --owner-bits/--extracted-bits, not both.")
    if args.input is None:
        if args.owner_bits is None or args.extracted_bits is None:
            parser.error(
                "Provide --input, or provide both --owner-bits and --extracted-bits."
            )
    return args


def main() -> int:
    args = parse_arguments()
    try:
        if args.input is not None:
            owner_bits, extracted_bits = load_bits_from_input(args.input, args.space)
            source = str(args.input)
        else:
            owner_bits = normalize_bits(args.owner_bits, "owner_bits")
            extracted_bits = normalize_bits(args.extracted_bits, "extracted_bits")
            source = "command-line bit strings"

        report = build_report(
            owner_bits=owner_bits,
            extracted_bits=extracted_bits,
            alpha=args.alpha,
            source=source,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    rendered = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    print(rendered)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"saved: {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
