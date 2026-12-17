"""A seeded random row subset of another dataset config.

The control arm for every data-selection method (SemDeDup and whatever follows)
is "the same row budget, chosen at random". This wrapper is that control: it
builds the inner dataset, draws ONE fixed permutation of its rows from `seed`,
and exposes the first `n` of them (sorted, so reads stay in the inner
dataset's storage order) as a dataset of length `n`.

Why a wrapper rather than a per-source knob. Every ER source is its own config
class; teaching each one to subsample would be 28 edits that all have to agree
on the seed and the permutation. Wrapping keeps the inner config byte-identical
to the full-data arm's, so the subset arm differs from it by row selection and
nothing else.

Nesting for free. Two subsets of the same source at the same `seed` share the
permutation, so a smaller `n` is a strict subset of a larger one -- the 1M arm's
rows are inside the 3M arm's rows, and a scaling curve over the two reads as
"more of the same rows", not as two independent draws.

Traceability. `DeterministicDataset` stamps `metadata["_idx"]` with the index
it fetched, which for a subset is the position in the SUBSET. The wrapper adds
`metadata["_source_idx"]`, the row's index in the full inner dataset, so a
manifest keyed on the full dataset (a SemDeDup keep-list, a loss table) can be
joined to rows drawn through the subset.

`expect_rows` pins the inner dataset's length: a subset arm's quota table is
solved against a specific row count, and a source that silently grew or shrank
(a rebuilt pack, a re-carved holdout) would otherwise change what "keep n rows"
means without a word. Mismatch is an error, not a warning.
"""
import json
import logging
import re
from typing import List, Optional, Tuple

import datasets
import numpy as np

from olmo.data.dataset import BaseDatasetConfig, Dataset, FormattedData

log = logging.getLogger(__name__)


class RandomSubsetConfig(BaseDatasetConfig):
    """Keep `n` rows of `dataset`, chosen once by a seeded permutation."""

    dataset: Optional[BaseDatasetConfig] = None
    """The source to subsample; built as-is, so its own options all apply."""

    n: int = 0
    """Rows to keep. Must be in 1..len(dataset)."""

    seed: int = 0
    """Seed of the row permutation. Same seed + same source -> nested subsets."""

    source_name: Optional[str] = None
    """The registry name the source was resolved from (e.g. `robopoint_native`).
    Reported as this config's `name`, so `--exclude_dataset`, the mixture
    printers and the launch preflight see the SOURCE's name, as they would on
    the full-data arm."""

    expect_rows: Optional[int] = None
    """If set, the inner dataset must have exactly this many rows."""

    @property
    def name(self):
        if self.source_name:
            return self.source_name
        return self.dataset.name if self.dataset is not None else self._name

    def build(self, split: str) -> "RandomSubset":
        if self.dataset is None:
            raise ValueError("RandomSubsetConfig needs a `dataset` to subsample")
        inner = self.dataset.build(split)
        rows = len(inner)
        if self.expect_rows is not None and rows != self.expect_rows:
            raise ValueError(
                f"{self.name}: the {split} split has {rows:,} rows but the subset "
                f"quota was solved against {self.expect_rows:,}; the source changed "
                f"under the quota table -- re-solve it (er_subset_quotas.py) rather "
                f"than training a subset of a different dataset under the same name")
        if not 0 < self.n <= rows:
            raise ValueError(
                f"{self.name}: cannot keep {self.n:,} of {rows:,} rows")
        perm = np.random.RandomState(self.seed).permutation(rows)
        indices = np.sort(perm[:self.n])
        log.info(f"{self.name}: random subset of {self.n:,} / {rows:,} rows "
                 f"({100 * self.n / rows:.1f}%), seed {self.seed}")
        return RandomSubset(inner, indices)


class RandomSubset(Dataset):
    """`dataset` seen through a fixed list of row indices."""

    def __init__(self, dataset: Dataset, indices: np.ndarray):
        self.dataset = dataset
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def get(self, item, rng):
        source_idx = int(self.indices[item])
        example = dict(self.dataset.get(source_idx, rng))
        metadata = dict(example.get("metadata") or {})
        metadata["_source_idx"] = source_idx
        example["metadata"] = metadata
        return example


_YES_NO_RE = re.compile(r"^\W*(yes|no)\b", re.I)


class YesNoBalanceConfig(BaseDatasetConfig):
    """`dataset` with rows redrawn so `yes_fraction` of its yes/no answers are yes, same length.

    Only all-yes and all-no rows are redrawn; every other row is kept once.
    """

    dataset: Optional[BaseDatasetConfig] = None
    yes_fraction: float = 0.5
    seed: int = 0

    @property
    def name(self):
        return self.dataset.name

    def build(self, split: str) -> "RandomSubset":
        inner = self.dataset.build(split)
        n_yes, n_no = yes_no_counts(inner)
        positions = balanced_positions(n_yes, n_no, self.yes_fraction, self.seed)
        log.info(f"{self.name}: yes rate of yes/no answers {_rate(n_yes, n_no):.3f} -> "
                 f"{_rate(n_yes[positions], n_no[positions]):.3f} (target {self.yes_fraction}), "
                 f"seed {self.seed}")
        if isinstance(inner, RandomSubset):
            return RandomSubset(inner.dataset, inner.indices[positions])
        return RandomSubset(inner, positions)


def _rate(n_yes: np.ndarray, n_no: np.ndarray) -> float:
    return n_yes.sum() / max(1, n_yes.sum() + n_no.sum())


def balanced_positions(n_yes: np.ndarray, n_no: np.ndarray, yes_fraction: float,
                       seed: int) -> np.ndarray:
    """Row positions, as many as rows, with the all-yes and all-no rows redrawn so that
    `yes_fraction` of the yes/no answers are yes (as near as the row counts allow)."""
    yes = np.flatnonzero((n_yes > 0) & (n_no == 0))
    no = np.flatnonzero((n_no > 0) & (n_yes == 0))
    kept = np.setdiff1d(np.arange(len(n_yes)), np.concatenate([yes, no]))
    kept_yes, kept_no = n_yes[kept].sum(), n_no[kept].sum()
    a = n_yes[yes].mean() if len(yes) else 1.0
    b = n_no[no].mean() if len(no) else 1.0
    t, rows = yes_fraction, len(yes) + len(no)
    # solves (kept_yes + a*k) / (kept_yes + kept_no + a*k + b*(rows - k)) = t for k yes rows
    k = (t * (kept_yes + kept_no + b * rows) - kept_yes) / (a * (1 - t) + t * b)
    n_yes_rows = int(round(np.clip(k, 0, rows)))
    for pool, need in ((yes, n_yes_rows), (no, rows - n_yes_rows)):
        if need and not len(pool):
            raise ValueError(f"cannot draw {need} rows from an empty yes/no class")
    rng = np.random.RandomState(seed)
    return np.sort(np.concatenate([kept, _draw(yes, n_yes_rows, rng),
                                   _draw(no, rows - n_yes_rows, rng)]))


def _draw(rows: np.ndarray, k: int, rng: np.random.RandomState) -> np.ndarray:
    if not k:
        return rows[:0]
    reps, rest = divmod(k, len(rows))
    return np.concatenate([np.tile(rows, reps), rng.choice(rows, rest, replace=False)])


def yes_no_counts(dataset: Dataset) -> Tuple[np.ndarray, np.ndarray]:
    """Yes and no answer counts per row of a built ER QA source."""
    return _counts(dataset, np.arange(len(dataset)))


def _counts(dataset: Dataset, rows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if isinstance(dataset, RandomSubset):
        return _counts(dataset.dataset, dataset.indices[rows])
    if not isinstance(dataset, FormattedData):
        raise TypeError(f"no yes/no answers for {type(dataset).__name__}")
    n_yes, n_no = np.zeros(len(rows), np.int32), np.zeros(len(rows), np.int32)
    for i, answers in enumerate(_answers(dataset.data, rows)):
        labels = [m.group(1).lower() for m in map(_YES_NO_RE.match, answers) if m]
        n_yes[i], n_no[i] = labels.count("yes"), labels.count("no")
    return n_yes, n_no


def _answers(data, rows: np.ndarray) -> List[List[str]]:
    """Answer strings of each raw row, read by the column schema of the ER QA sources."""
    if not isinstance(data, datasets.Dataset):
        return [[str(a) for _, a in data[int(i)]["turns"]] for i in rows]  # EVUD
    cols = set(data.column_names)
    data = data.select(rows)
    if "correct_answer" in cols:  # SAT
        return [[str(a)] for a in data["correct_answer"]]
    if "answers" in cols:  # RefSpatial
        return data["answers"]
    if "answer" in cols:  # SenseNova, EmbSpatial
        return [[a] for a in data["answer"]]
    if "turns_json" in cols:  # VST
        return [[t["a"] for t in json.loads(s)] for s in data["turns_json"]]
    if "chat" in cols:  # ER1.5 QA
        return [[t["value"] for t in json.loads(s)[1::2]] for s in data["chat"]]
    raise ValueError(f"no answer column among {sorted(cols)}")
