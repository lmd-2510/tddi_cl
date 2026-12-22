"""Build the ``drug_id -> 60 molecular descriptors`` table used to generate proxy drug pairs.

Reads only the 120 per-drug descriptor columns and the two drug-ID columns of the extracted
parquets: no labels and no DDI pair is used, so the table carries no task information.  Every
repeated drug must give identical descriptors, which also re-verifies the assumed feature algebra.

    python scripts/build_drug_descriptor_table.py            # -> study_assets/drug_descriptor_table
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.drug_descriptors import (  # noqa: E402
    BASE_COUNT, DRUG_ID_COLUMNS, MANIFEST_FILENAME, build_descriptor_table, save_descriptor_table,
    split_feature_columns,
)

DEFAULT_OUTDIR = PROJECT_ROOT / "study_assets/drug_descriptor_table"
DEFAULT_SPLITS = ("train", "validation")   # never the test split: its drugs (19 not seen elsewhere) are test inputs


def read_batches(path, bare, ex, batch_size):
    import pyarrow.parquet as pq

    file = pq.ParquetFile(path)
    missing = [c for c in (*DRUG_ID_COLUMNS, *bare, *ex) if c not in file.schema.names]
    if missing:
        raise ValueError(f"{path} lacks {len(missing)} required columns, e.g. {missing[:3]}.")
    rows = 0
    for batch in file.iter_batches(batch_size=batch_size, columns=[*DRUG_ID_COLUMNS, *bare, *ex]):
        table = batch.to_pydict()
        rows += len(table[DRUG_ID_COLUMNS[0]])
        yield (table[DRUG_ID_COLUMNS[0]], table[DRUG_ID_COLUMNS[1]],
               np.asarray([table[c] for c in bare], dtype=np.float64).T,
               np.asarray([table[c] for c in ex], dtype=np.float64).T)
    print(f"[DESCRIPTORS] {Path(path).name}: {rows} rows", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--feature-cols", type=Path,
                        default=PROJECT_ROOT / "study_assets/data_schema/feature_columns.json")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--splits", nargs="+", default=list(DEFAULT_SPLITS))
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--force", action="store_true", help="rebuild even if the table already exists")
    args = parser.parse_args(argv)

    if (args.outdir / MANIFEST_FILENAME).is_file() and not args.force:
        print(f"[DESCRIPTORS] {args.outdir} already exists; use --force to rebuild", flush=True)
        return
    columns = json.loads(args.feature_cols.read_text(encoding="utf-8"))
    base_names, bare, _, ex, products = split_feature_columns(columns, expected_base=BASE_COUNT)
    print(f"[DESCRIPTORS] {len(base_names)} descriptors, {len(products)} product columns, "
          f"{len(columns)} features total", flush=True)

    def all_batches():
        for split in args.splits:
            yield from read_batches(args.data / f"{split}_extracted.parquet", bare, ex, args.batch_size)

    drug_ids, descriptors, worst = build_descriptor_table(all_batches(), base_names)
    save_descriptor_table(args.outdir, drug_ids, descriptors, base_names, {
        "splits": list(args.splits), "n_drugs": int(len(drug_ids)), "n_descriptors": int(len(base_names)),
        "n_feature_columns": int(len(columns)), "max_repeat_difference": worst,
        "ordered_pairs_available": int(len(drug_ids)) * (int(len(drug_ids)) - 1),
    })
    print(f"[DESCRIPTORS] {len(drug_ids)} drugs -> {args.outdir} "
          f"(max repeat difference {worst:g}; {len(drug_ids) * (len(drug_ids) - 1):,} ordered pairs available)",
          flush=True)


if __name__ == "__main__":
    main()
