"""
Reproducible streaming sampler for the PaySim dataset.

Streams PS_20174392719_1491204439457_log.csv (approx. 6.36M rows, 493 MB)
without saving the full file to disk, using per-stratum reservoir sampling
with a fixed random seed.

Source (Kaggle):
    https://www.kaggle.com/datasets/ealaxi/paysim1
Paper:
    Lopez-Rojas, E. A., Elmir, A., & Axelsson, S. (2016/2017).
    "PaySim: A financial mobile money simulator for fraud detection."
    https://arxiv.org/abs/1709.08945
Direct mirror (Hugging Face):
    https://huggingface.co/datasets/vitaliy-sharandin/synthetic-fraud-detection/resolve/main/PS_20174392719_1491204439457_log.csv
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

DEFAULT_URL = (
    "https://huggingface.co/datasets/vitaliy-sharandin/"
    "synthetic-fraud-detection/resolve/main/PS_20174392719_1491204439457_log.csv"
)
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = BASE_DIR / "data" / "paysim_5k.csv"
DEFAULT_METADATA = BASE_DIR / "data" / "sampling_metadata.json"

EXPECTED_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]


def _allocate_counts(
    strata_counts: Dict[str, int], target_total: int
) -> Dict[str, int]:
    """Largest-remainder proportional allocation across strata."""
    total = sum(strata_counts.values())
    if total == 0 or target_total <= 0:
        return {k: 0 for k in strata_counts}
    if target_total >= total:
        return dict(strata_counts)

    raw = {k: (v / total) * target_total for k, v in strata_counts.items()}
    allocated = {k: int(v) for k, v in raw.items()}
    remainder = target_total - sum(allocated.values())

    order = sorted(
        strata_counts.keys(),
        key=lambda k: (raw[k] - allocated[k], strata_counts[k], k),
        reverse=True,
    )
    for k in order[:remainder]:
        allocated[k] += 1
    return allocated


def _iter_rows(
    source_url: Optional[str], source_file: Optional[Path]
) -> Iterable[List[str]]:
    if source_file is not None:
        with source_file.open("r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            for row in reader:
                yield row
        return

    req = urllib.request.Request(
        source_url,
        headers={"User-Agent": "AI-Fraud-Detection-System-Sampler/2.0"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        text_stream = io.TextIOWrapper(resp, encoding="utf-8", newline="")
        reader = csv.reader(text_stream)
        for row in reader:
            yield row


def sample_paysim(
    output_path: Path = DEFAULT_OUTPUT,
    metadata_path: Path = DEFAULT_METADATA,
    source_url: str = DEFAULT_URL,
    source_file: Optional[Path] = None,
    target_size: int = 5000,
    fraud_strategy: str = "stratified_imbalanced",
    fraud_target: int = 250,
    seed: int = 42,
    legit_reservoir_per_type: int = 2500,
) -> Dict:
    """Stream PaySim and write a reproducible stratified sample CSV + metadata JSON."""
    rng = random.Random(seed)
    t0 = time.time()

    total_rows = 0
    fraud_rows_all: List[List[str]] = []
    legit_reservoirs: Dict[str, List[List[str]]] = defaultdict(list)
    legit_seen_by_type: Counter = Counter()
    fraud_seen_by_type: Counter = Counter()

    rows_iter = _iter_rows(source_url=source_url, source_file=source_file)
    header = next(rows_iter)
    if header != EXPECTED_COLUMNS:
        raise ValueError(
            f"Unexpected PaySim header: {header!r} (expected {EXPECTED_COLUMNS!r})"
        )

    type_idx = header.index("type")
    fraud_idx = header.index("isFraud")

    for row in rows_iter:
        if not row or len(row) != len(header):
            continue
        total_rows += 1
        tx_type = row[type_idx]
        is_fraud = row[fraud_idx]

        if is_fraud == "1":
            fraud_seen_by_type[tx_type] += 1
            fraud_rows_all.append(row)
        else:
            seen = legit_seen_by_type[tx_type] + 1
            legit_seen_by_type[tx_type] = seen
            bucket = legit_reservoirs[tx_type]
            if len(bucket) < legit_reservoir_per_type:
                bucket.append(row)
            else:
                j = rng.randint(0, seen - 1)
                if j < legit_reservoir_per_type:
                    bucket[j] = row

        if total_rows % 1_000_000 == 0:
            elapsed = time.time() - t0
            print(
                f"  Streamed {total_rows:,} rows "
                f"(fraud={len(fraud_rows_all):,}, elapsed={elapsed:.1f}s)...",
                flush=True,
            )

    total_fraud = sum(fraud_seen_by_type.values())
    total_legit = sum(legit_seen_by_type.values())
    original_fraud_rate = total_fraud / total_rows if total_rows else 0.0

    # Determine how many fraud vs legitimate rows to sample.
    if total_fraud < target_size:
        # Per user rule: if fraud cases < 5,000, preserve all;
        # Wait: in PaySim, total_fraud is 8,213 (> 5,000).
        n_fraud = total_fraud
        rationale = "Preserved all available fraud cases because total fraud < target_size."
    elif fraud_strategy == "proportional":
        n_fraud = max(1, round(original_fraud_rate * target_size))
        rationale = (
            "Proportional sampling matching original PaySim fraud rate "
            f"({original_fraud_rate:.6f})."
        )
    else:
        n_fraud = min(fraud_target, target_size - 1, total_fraud)
        rationale = (
            f"Stratified imbalanced sampling ({n_fraud} fraud / "
            f"{target_size - n_fraud} legitimate, {n_fraud / target_size:.2%} fraud). "
            f"The original PaySim ratio ({original_fraud_rate:.4%}) would yield only "
            f"~{round(original_fraud_rate * target_size)} fraud rows in a "
            f"{target_size:,}-row sample, which is too few for reliable stratified "
            "train/val/test evaluation (PR-AUC, Recall, F1, calibration)."
        )

    n_legit = target_size - n_fraud

    # Sample fraud rows stratified by transaction type.
    fraud_by_type: Dict[str, List[List[str]]] = defaultdict(list)
    for r in fraud_rows_all:
        fraud_by_type[r[type_idx]].append(r)

    fraud_alloc = _allocate_counts(dict(fraud_seen_by_type), n_fraud)
    sampled_fraud: List[List[str]] = []
    for tx_type in sorted(fraud_alloc.keys()):
        k = fraud_alloc[tx_type]
        pool = fraud_by_type[tx_type]
        rng.shuffle(pool)
        sampled_fraud.extend(pool[:k])

    # Sample legitimate rows stratified by transaction type from reservoirs.
    legit_alloc = _allocate_counts(dict(legit_seen_by_type), n_legit)
    sampled_legit: List[List[str]] = []
    for tx_type in sorted(legit_alloc.keys()):
        k = legit_alloc[tx_type]
        pool = legit_reservoirs[tx_type]
        if k > len(pool):
            raise RuntimeError(
                f"Legitimate reservoir for type={tx_type} has {len(pool)} rows "
                f"but allocation requested {k}. Increase legit_reservoir_per_type."
            )
        rng.shuffle(pool)
        sampled_legit.extend(pool[:k])

    final_rows = sampled_fraud + sampled_legit
    rng.shuffle(final_rows)

    if len(final_rows) != target_size:
        raise RuntimeError(
            f"Expected {target_size} rows, got {len(final_rows)}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(final_rows)

    sample_type_counts = Counter(r[type_idx] for r in final_rows)
    sample_fraud_by_type = Counter(r[type_idx] for r in sampled_fraud)

    elapsed = round(time.time() - t0, 2)
    metadata = {
        "dataset_name": "PaySim1 (Mobile Money Transaction Simulator)",
        "data_nature": (
            "Simulated mobile-money transactions based on aggregated patterns "
            "from real financial logs (NOT actual individual bank transactions)."
        ),
        "kaggle_source": "https://www.kaggle.com/datasets/ealaxi/paysim1",
        "paper": "https://arxiv.org/abs/1709.08945",
        "source_used": str(source_file) if source_file else source_url,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": seed,
        "sampling_strategy": fraud_strategy,
        "sampling_rationale": rationale,
        "original_dataset": {
            "total_rows": total_rows,
            "fraud_rows": total_fraud,
            "legitimate_rows": total_legit,
            "fraud_rate": round(original_fraud_rate, 6),
            "fraud_by_type": dict(sorted(fraud_seen_by_type.items())),
            "legit_by_type": dict(sorted(legit_seen_by_type.items())),
        },
        "sampled_dataset": {
            "path": str(output_path.relative_to(BASE_DIR))
            if output_path.is_relative_to(BASE_DIR)
            else str(output_path),
            "total_rows": len(final_rows),
            "fraud_rows": len(sampled_fraud),
            "legitimate_rows": len(sampled_legit),
            "fraud_rate": round(len(sampled_fraud) / len(final_rows), 6),
            "rows_by_type": dict(sorted(sample_type_counts.items())),
            "fraud_by_type": dict(sorted(sample_fraud_by_type.items())),
            "legit_allocation_by_type": dict(sorted(legit_alloc.items())),
        },
        "elapsed_seconds": elapsed,
        "license": "CC BY-SA 4.0 (as listed on Kaggle ealaxi/paysim1)",
    }

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream PaySim and create a reproducible 5,000-row sample."
    )
    parser.add_argument("--source-url", default=DEFAULT_URL)
    parser.add_argument("--source-file", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--target-size", type=int, default=5000)
    parser.add_argument(
        "--fraud-strategy",
        choices=["stratified_imbalanced", "proportional"],
        default="stratified_imbalanced",
    )
    parser.add_argument("--fraud-target", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("Starting streaming PaySim sampling pipeline...")
    meta = sample_paysim(
        output_path=args.output,
        metadata_path=args.metadata,
        source_url=args.source_url,
        source_file=args.source_file,
        target_size=args.target_size,
        fraud_strategy=args.fraud_strategy,
        fraud_target=args.fraud_target,
        seed=args.seed,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
