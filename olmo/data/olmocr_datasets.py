"""allenai/olmOCR-mix-1025 — page-level PDF transcription.

The hub repo holds, for each of four subsets and each of the ``train``/``eval`` splits, one
parquet of page records plus the source PDFs bundled into ``pdf_tarballs/*.tar.gz``. ``download``
fetches those and expands every tarball into individual ``.pdf`` files so a row can be resolved to
a single path; nothing else needs the tarballs afterwards.

Each subset/split is downloadable and loadable on its own, which matters because the subsets are
very unevenly sized (documents is 54 tarballs, books is 4)::

    python scripts/download_data.py olmocr_mix                     # everything
    OlmOcrMixConfig.download(subsets=["books"], splits=["eval"])    # just one piece

    OlmOcrMixConfig(subset="books").build("train")
    OlmOcrMixConfig(subset="loc_transcripts").build("validation")   # "eval" on the hub
"""
import dataclasses
import logging
import os
import threading
import shutil
import tarfile
from os.path import basename, exists, join
from typing import Any, ClassVar, Dict, List, Optional, Tuple

import datasets

from olmo.data.dataset import DATA_HOME, ListDatasetConfig

log = logging.getLogger(__name__)

OLMOCR_MIX = join(DATA_HOME, "olmocr_mix_1025") if DATA_HOME else None

SUBSETS = ["00_documents", "01_books", "02_loc_transcripts", "03_national_archives"]
"""Hub config names. The numeric prefix is part of the filenames, so it can't just be dropped."""

SPLITS = ["train", "eval"]


def canonical_subset(subset: str) -> str:
    """Accept either the hub name (``00_documents``) or the bare one (``documents``)."""
    if subset in SUBSETS:
        return subset
    matches = [s for s in SUBSETS if s.split("_", 1)[1] == subset]
    if not matches:
        raise ValueError(f"Unknown olmOCR-mix subset {subset!r}, expected one of "
                         f"{[s.split('_', 1)[1] for s in SUBSETS]} (or a full name from {SUBSETS})")
    return matches[0]


def canonical_split(split: str) -> str:
    """The hub calls the held-out split ``eval``; accept the repo's usual ``validation`` too."""
    if split == "validation":
        return "eval"
    if split not in SPLITS:
        raise ValueError(f"Unknown olmOCR-mix split {split!r}, expected one of {SPLITS} or 'validation'")
    return split


def _chunk_and_arcname(pdf_relpath: str):
    """``pdf_tarballs/00_documents_train_00000.tar.gz:0000/abc-1.pdf`` -> (chunk stem, arcname).

    Split from the right: arcnames are paths and could in principle contain a colon, whereas the
    separator is always the last one before the member path.
    """
    tar_part, arcname = pdf_relpath.rsplit(":", 1)
    return basename(tar_part)[: -len(".tar.gz")], arcname


def _extract_tarball(args) -> int:
    """Expand one tarball into its own directory. Idempotent: a ``.done`` marker means skip, and
    extraction goes to a temp dir first so an interrupted run can't leave a half-populated
    directory that later looks complete."""
    tar_path, out_dir = args
    done_marker = out_dir + ".done"
    if exists(done_marker):
        return 0
    tmp_dir = out_dir + ".tmp"
    if exists(tmp_dir):
        shutil.rmtree(tmp_dir)
    os.makedirs(tmp_dir, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        members = [m for m in tf.getmembers() if m.isfile()]
        # `data` filter blocks absolute/`..` member paths; it is the default from 3.14 and
        # available (with a DeprecationWarning if omitted) from 3.12, but not in every 3.11.
        try:
            tf.extractall(tmp_dir, members=members, filter="data")
        except TypeError:
            tf.extractall(tmp_dir, members=members)
    if exists(out_dir):
        shutil.rmtree(out_dir)
    os.rename(tmp_dir, out_dir)
    with open(done_marker, "w") as f:
        f.write(str(len(members)))
    return len(members)


_PDFIUM_LOCK = threading.Lock()


def render_pdf_page(pdf_path: str, target_longest_image_dim: int):
    """Render a shipped PDF to a PIL image, sized so its longest side is
    ``target_longest_image_dim`` pixels.

    Matches olmOCR's own rendering convention (``render_pdf_to_base64png`` in
    ``olmocr/data/renderpdf.py``, verified against their source): DPI is computed **per page** as
    ``target_longest_image_dim * 72 / longest_mediabox_dim_in_points``, not a fixed value, since
    page sizes vary. ``scale = dpi / 72``, so this goes straight from points to a render scale
    (``target_longest_image_dim / longest_dim``) without a DPI intermediate. olmOCR itself renders
    via poppler's ``pdftoppm`` rather than pypdfium2 -- fonts/antialiasing can differ slightly, but
    the target-dimension logic is what this function follows; see decision 1 in the handoff notes
    if you also want to switch rasterizers to match pixel-for-pixel.

    The tarballs hold "single page PDF documents extracted from various sources" (per the dataset
    card, and every file checked has ``/Count 1``), so there is only ever page 0 to render. The
    row's ``page_number`` is the page in the *original* document -- it's provenance, encoded in the
    arcname (``mss83434054-8.pdf`` is page 8) -- and indexing with it would run off the end.

    Rendering happens here rather than during ``download`` because rasterising every page up front
    would dwarf the PDFs on disk and fix the target dimension forever.
    """
    try:
        import pypdfium2
    except ImportError as e:
        raise ImportError(
            "olmOCR-mix stores source PDFs, so rendering a page needs pypdfium2 "
            "(`pip install pypdfium2`)."
        ) from e

    # pypdfium2 is not thread-safe to defensively lock in case we enable multi-threaded data loader
    with _PDFIUM_LOCK:
        pdf = pypdfium2.PdfDocument(pdf_path)
        try:
            if len(pdf) != 1:
                raise RuntimeError("Paths should be to pre-split PDF pages")
            page = pdf[0]
            longest_dim = max(page.get_size())   # (width, height) in PDF points
            scale = target_longest_image_dim / longest_dim
            return page.render(scale=scale).to_pil().convert("RGB")
        finally:
            pdf.close()


class OlmOcrMixConfig(ListDatasetConfig):
    """One subset of olmOCR-mix-1025; transcribe a rendered PDF page into `natural_text`."""

    DEFAULT_MAX_TOKENS: ClassVar[int] = 4096  # full-page transcriptions run long
    PATH: ClassVar[str] = "allenai/olmOCR-mix-1025"
    SRC: ClassVar[Optional[str]] = OLMOCR_MIX

    subset: str = "documents"

    target_longest_image_dim_range: Optional[Tuple[int, int]] = (1024, 2048)
    """Size of the PDF render's longest dim to use"""

    target_longest_image_dim: int = 1536
    """Size of the longest dim to use during eval"""

    languages: Optional[List[str]] = dataclasses.field(default_factory=lambda: ["en"])
    """Keep only rows whose `primary_language` (ISO 639-1, e.g. "en"/"es"/"fr" -- 77 values in the
    hub data, English ~94% of the corpus) is in this list. `None` disables filtering, keeping every
    language."""

    keep_in_memory: bool = dataclasses.field(default=False, repr=False)

    def __post_init__(self):
        super().__post_init__()   # BasePolymorphicConfig sets _name here; don't drop it
        if self.target_longest_image_dim_range is not None:
            lo, hi = self.target_longest_image_dim_range
            if lo <= 0 or hi < lo:
                raise ValueError(
                    f"target_longest_image_dim_range must be a positive (lo, hi) with lo <= hi, "
                    f"got {(lo, hi)}")
        if self.languages is not None and len(self.languages) == 0:
            raise ValueError("languages=[] would filter out every row; use None to keep all "
                             "languages instead")

    def target_dim_for(self, rng, split: str) -> int:
        """Render target for one example: sampled on train when a range is set, fixed otherwise."""
        if self.target_longest_image_dim_range is None or canonical_split(split) != "train":
            return self.target_longest_image_dim
        lo, hi = self.target_longest_image_dim_range
        return int(rng.randint(lo, hi + 1))   # numpy's randint excludes `high`

    @property
    def name(self):
        return "olmocr_mix_" + canonical_subset(self.subset).split("_", 1)[1]

    # ── download ────────────────────────────────────────────────────────────────

    @classmethod
    def download(cls, n_procs=1, subsets: Optional[List[str]] = None,
                 splits: Optional[List[str]] = None):
        """Fetch the parquets + PDF tarballs, then expand the tarballs into individual PDFs.

        Restricted to `subsets`/`splits` when given, so you needn't pull all 54 documents
        tarballs to work on books. Re-running only does the missing work.
        """
        from huggingface_hub import snapshot_download
        from multiprocessing import Pool
        from tqdm import tqdm

        if cls.SRC is None:
            raise ValueError("MOLMO_DATA_DIR is not set, cannot download olmOCR-mix")
        subsets = [canonical_subset(s) for s in (subsets or SUBSETS)]
        splits = [canonical_split(s) for s in (splits or SPLITS)]

        patterns = ["README.md", "pdf_chunk_manifest.jsonl"]
        for subset in subsets:
            for split in splits:
                patterns.append(f"{subset}_{split}.parquet")
                patterns.append(f"pdf_tarballs/{subset}_{split}_*.tar.gz")

        log.info(f"Downloading {cls.PATH} ({', '.join(subsets)}; {', '.join(splits)})...")
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
        snapshot_download(
            repo_id=cls.PATH,
            repo_type="dataset",
            local_dir=cls.SRC,
            allow_patterns=patterns,
            max_workers=max(1, n_procs),
        )

        # Each tarball lands in its own directory keyed by chunk, so identical arcnames in two
        # chunks can never overwrite each other -- `pdf_relpath` names the chunk, so lookup stays
        # exact. (The manifest only covers 02_loc_transcripts, so it can't be relied on to prove
        # arcnames are globally unique.)
        tarball_dir = join(cls.SRC, "pdf_tarballs")
        jobs = []
        for subset in subsets:
            for split in splits:
                prefix = f"{subset}_{split}_"
                for fname in sorted(os.listdir(tarball_dir)) if exists(tarball_dir) else []:
                    if fname.startswith(prefix) and fname.endswith(".tar.gz"):
                        stem = fname[: -len(".tar.gz")]
                        jobs.append((join(tarball_dir, fname), join(cls.SRC, "pdfs", stem)))
        if not jobs:
            log.warning("No tarballs found to extract")
            return

        os.makedirs(join(cls.SRC, "pdfs"), exist_ok=True)
        log.info(f"Extracting {len(jobs)} tarball(s) into {join(cls.SRC, 'pdfs')}...")
        n_files = 0
        if n_procs == 1:
            for job in tqdm(jobs, desc="extracting"):
                n_files += _extract_tarball(job)
        else:
            with Pool(n_procs) as pool:
                for n in tqdm(pool.imap_unordered(_extract_tarball, jobs), total=len(jobs),
                              desc="extracting"):
                    n_files += n
        log.info(f"Extracted {n_files} PDF(s)")

    # ── loading ─────────────────────────────────────────────────────────────────

    def pdf_path(self, example) -> str:
        """Absolute path of the PDF a row refers to, from its ``pdf_relpath``."""
        chunk, arcname = _chunk_and_arcname(example["pdf_relpath"])
        return join(self.SRC, "pdfs", chunk, arcname)

    def build_data(self, split: str):
        subset, split = canonical_subset(self.subset), canonical_split(split)
        path = join(self.SRC, f"{subset}_{split}.parquet")
        if not exists(path):
            raise FileNotFoundError(
                f"{path} not found; run OlmOcrMixConfig.download(subsets=['{self.subset}'])")
        log.info(f"Loading olmOCR-mix {subset}/{split} from {path}")
        ds = datasets.Dataset.from_parquet(path, keep_in_memory=self.keep_in_memory)
        if self.languages is not None:
            n_before = len(ds)
            languages = set(self.languages)
            ds = ds.filter(lambda lang: lang in languages, input_columns=["primary_language"])
            log.info(f"Filtered to languages={self.languages}: {len(ds)}/{n_before} rows kept")
        return ds

    def format_example(self, example, rng, split: str) -> Dict[str, Any]:
        target_dim = self.target_dim_for(rng, split)
        text = example["natural_text"]
        if not text:
            text = "No text found"
        pdf_path = self.pdf_path(example)
        return dict(
            image=render_pdf_page(pdf_path, target_dim),
            style="olmocr",
            text=text,
            metadata=dict(
                page_path=pdf_path,
                example_id=example["id"],
                url=example["url"],
                page_number=example["page_number"],
                primary_language=example["primary_language"],
                is_table=example["is_table"],
                is_diagram=example["is_diagram"],
                rotation_correction=example["rotation_correction"],
                is_rotation_valid=example["is_rotation_valid"],
                render_target_longest_dim=target_dim,   # recorded so a render can be reproduced
            ),
        )
