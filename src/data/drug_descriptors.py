"""Per-drug molecular descriptors behind the T-DDI pair features, and proxy-pair inputs built from them.

The 3780 T-DDI feature columns are an exact algebraic function of the two drugs' 60 base
descriptors (verified on ``data/validation_extracted.parquet``):

====================  =====  ==================================
column form           count  value
====================  =====  ==================================
``A*B``                3600  ``d_a[A] * d_b[B]``
``X+X``                  60  ``d_a[X] + d_b[X]``
``Xex``                  60  ``d_b[X]``
``X`` (bare)             60  ``d_a[X]``
====================  =====  ==================================

So a ``drug_id -> 60 descriptors`` table (about 1 MB) regenerates the model input of **any**
ordered drug pair, which makes unlabeled proxy pairs free: no stored examples, no labels, no
RDKit.  This mirrors the DDINet/MFP fingerprint caches the repo already builds from all splits.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TABLE_FILENAME = "drug_descriptors.npz"
MANIFEST_FILENAME = "manifest.json"
TABLE_KIND = "ddi_drug_descriptor_table_v1"
BASE_COUNT = 60
DRUG_ID_COLUMNS = ("drugid-drug_a", "drugid-drug_b")


# --------------------------------------------------------------------------- column algebra


def split_feature_columns(columns, *, expected_base=None):
    """``(base_names, bare, sums, ex, products)`` of the T-DDI feature order.

    ``base_names`` is the descriptor vocabulary; the other four are the column names of each form.
    ``expected_base`` pins the vocabulary size (``BASE_COUNT`` for the real schema).  ``bare`` and
    ``ex`` are returned in the SAME descriptor order, so reading both as blocks gives drug a's and
    drug b's descriptors column by column.
    """

    bare = [c for c in columns if "*" not in c and "+" not in c and not c.endswith("ex")]
    ex = [c for c in columns if "*" not in c and "+" not in c and c.endswith("ex")]
    sums = [c for c in columns if "+" in c]
    products = [c for c in columns if "*" in c]
    if len(bare) + len(ex) + len(sums) + len(products) != len(columns):
        raise ValueError("Feature columns do not split into bare/ex/sum/product forms.")
    if not bare or {c[:-2] for c in ex} != set(bare):
        raise ValueError("Every base descriptor needs a matching '...ex' column.")
    if expected_base is not None and len(bare) != expected_base:
        raise ValueError(f"Expected {expected_base} base descriptors, found {len(bare)}.")
    return bare, bare, sums, [f"{name}ex" for name in bare], products


def column_plan(columns, base_names):
    """Index arrays that assemble the feature matrix from ``d_a`` and ``d_b`` (both ``[N, 60]``).

    Returns ``{"prod": (positions, i_a, j_b), "sum": (positions, i), "bare": (positions, i),
    "ex": (positions, i)}`` where ``positions`` index into the 3780 output columns.
    """

    index = {name: i for i, name in enumerate(base_names)}
    plan = {key: ([], [], []) for key in ("prod", "sum", "bare", "ex")}

    def lookup(name, column):
        if name not in index:
            raise ValueError(f"Feature column {column!r} refers to unknown descriptor {name!r}.")
        return index[name]

    for position, column in enumerate(columns):
        if "*" in column:
            left, _, right = column.partition("*")
            positions, first, second = plan["prod"]
            positions.append(position), first.append(lookup(left, column)), second.append(lookup(right, column))
        elif "+" in column:
            left, _, right = column.partition("+")
            if left != right:
                raise ValueError(f"Expected a symmetric sum column, got {column!r}.")
            positions, first, _ = plan["sum"]
            positions.append(position), first.append(lookup(left, column))
        elif column.endswith("ex") and column[:-2] in index:
            positions, first, _ = plan["ex"]
            positions.append(position), first.append(lookup(column[:-2], column))
        else:
            positions, first, _ = plan["bare"]
            positions.append(position), first.append(lookup(column, column))
    return {key: tuple(np.asarray(part, dtype=np.int64) for part in value) for key, value in plan.items()}


def pair_features(descriptors_a, descriptors_b, plan, width):
    """The ``[N, width]`` raw feature matrix of ordered pairs with the given descriptors."""

    out = np.empty((len(descriptors_a), width), dtype=np.float64)
    positions, first, second = plan["prod"]
    out[:, positions] = descriptors_a[:, first] * descriptors_b[:, second]
    positions, first, _ = plan["sum"]
    out[:, positions] = descriptors_a[:, first] + descriptors_b[:, first]
    positions, first, _ = plan["bare"]
    out[:, positions] = descriptors_a[:, first]
    positions, first, _ = plan["ex"]
    out[:, positions] = descriptors_b[:, first]
    return out


# --------------------------------------------------------------------------- table


def build_descriptor_table(batches, base_names, *, tolerance=1e-6):
    """``(drug_ids, descriptors)`` from ``(drug_id_a, drug_id_b, bare, ex)`` batches.

    ``bare`` is drug a's descriptor block and ``ex`` is drug b's, both in ``base_names`` order.
    Every repeat of a drug must agree within ``tolerance``; the data stores one rounded value per
    drug, so disagreement means the assumed algebra is wrong.
    """

    table, worst = {}, 0.0
    for ids_a, ids_b, bare, ex in batches:
        for ids, block in ((ids_a, bare), (ids_b, ex)):
            unique, first = np.unique(np.asarray(ids).astype(str), return_index=True)
            for drug, row in zip(unique.tolist(), np.asarray(block, dtype=np.float64)[first]):
                if drug in table:
                    worst = max(worst, float(np.abs(table[drug] - row).max()))
                else:
                    table[drug] = row
    if worst > tolerance:
        raise ValueError(f"A drug's descriptors are not constant across rows (max difference {worst:g}).")
    drug_ids = np.asarray(sorted(table), dtype=np.str_)
    return drug_ids, np.stack([table[drug] for drug in drug_ids.tolist()]), worst


def save_descriptor_table(outdir, drug_ids, descriptors, base_names, manifest):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(outdir / TABLE_FILENAME, drug_ids=drug_ids, descriptors=descriptors,
                        base_names=np.asarray(base_names, dtype=np.str_))
    (outdir / MANIFEST_FILENAME).write_text(
        json.dumps({"kind": TABLE_KIND, **manifest}, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return outdir / TABLE_FILENAME


def load_descriptor_table(directory, *, expected_base_names=None):
    """``(drug_ids, descriptors, base_names)``; descriptors are float64 ``[n_drugs, 60]``."""

    directory = Path(directory)
    manifest = json.loads((directory / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    if manifest.get("kind") != TABLE_KIND:
        raise ValueError(f"{directory} is not a {TABLE_KIND}.")
    with np.load(directory / TABLE_FILENAME, allow_pickle=False) as payload:
        drug_ids = payload["drug_ids"].astype(str)
        descriptors = payload["descriptors"].astype(np.float64)
        base_names = payload["base_names"].astype(str).tolist()
    if expected_base_names is not None and base_names != list(expected_base_names):
        raise ValueError("Descriptor table was built for a different descriptor order.")
    if descriptors.shape != (len(drug_ids), len(base_names)) or not np.isfinite(descriptors).all():
        raise ValueError("Descriptor table has an invalid shape or nonfinite values.")
    return drug_ids, descriptors, base_names


# --------------------------------------------------------------------------- proxy pairs


class ProxyPairFeatures:
    """Lazily generated model inputs of random ordered drug pairs.

    Indexing with a slice returns that block only, so a covariance pass never materialises the
    whole ``[count, 3780]`` matrix.  ``len`` / slicing is all ``input_covariances`` needs.
    """

    def __init__(self, descriptors, plan, width, *, mean, scale, count, seed, dtype=np.float32):
        if len(descriptors) < 2:
            raise ValueError("Proxy pairs need at least two drugs.")
        self.descriptors, self.plan, self.width, self.dtype = descriptors, plan, width, dtype
        self.mean = None if mean is None else np.asarray(mean, dtype=np.float64)
        self.scale = None if scale is None else np.asarray(scale, dtype=np.float64)
        if (self.mean is None) != (self.scale is None):
            raise ValueError("Provide both mean and scale, or neither.")
        if self.mean is not None and (self.mean.shape != (width,) or self.scale.shape != (width,)):
            raise ValueError("Preprocessing statistics do not match the feature width.")
        generator = np.random.default_rng(seed)
        self.index_a = generator.integers(0, len(descriptors), count)
        self.index_b = generator.integers(0, len(descriptors), count)
        # Real DDI rows are two distinct drugs; keep the proxy distribution on the same support.
        collisions = self.index_a == self.index_b
        while collisions.any():
            self.index_b[collisions] = generator.integers(0, len(descriptors), int(collisions.sum()))
            collisions = self.index_a == self.index_b
        self.count = int(count)

    def __len__(self):
        return self.count

    def __getitem__(self, item):
        if not isinstance(item, slice):
            raise TypeError("ProxyPairFeatures supports slicing only.")
        values = pair_features(self.descriptors[self.index_a[item]], self.descriptors[self.index_b[item]],
                               self.plan, self.width)
        if self.mean is not None:
            values = (values - self.mean) / self.scale
        values = values.astype(self.dtype)
        if not np.isfinite(values).all():
            raise ValueError("Proxy pair features are not finite after preprocessing.")
        return values


def preprocessing_statistics(path):
    """``(feature_columns, mean, scale)`` of a saved fold-preprocessing artifact; ``raw_identity`` -> ``None``."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    columns = list(payload["provenance"]["feature_columns"])
    if payload["policy"] == "raw_identity":
        return columns, None, None
    statistics = payload["statistics"]
    return columns, np.asarray(statistics["mean"], dtype=np.float64), np.asarray(statistics["scale"], dtype=np.float64)


def build_proxy_pairs(table_directory, feature_columns, preprocessing_path, *, count, seed):
    """``ProxyPairFeatures`` in the model input space of one member."""

    columns, mean, scale = preprocessing_statistics(preprocessing_path)
    if columns != list(feature_columns):
        raise ValueError("Preprocessing feature order differs from the requested feature columns.")
    base_names = split_feature_columns(feature_columns)[0]
    drug_ids, descriptors, _ = load_descriptor_table(table_directory, expected_base_names=base_names)
    plan = column_plan(feature_columns, base_names)
    return ProxyPairFeatures(descriptors, plan, len(feature_columns), mean=mean, scale=scale,
                             count=count, seed=seed), len(drug_ids)
