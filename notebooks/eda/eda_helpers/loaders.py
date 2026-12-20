"""Data discovery and stage loaders for the issue-to-code retrieval corpus.

Pure loading utilities for the 7-stage pipeline outputs (``data/step*_output``):
per-repository shard scanning, per-repository shard loading, corpus summaries,
and the Stage 1 repository funnel. Every Stage 1 statistic is computed directly
from the Parquet shards on disk — no gdrive manifests are read anywhere in this
package. Importing this module is side-effect free apart from ``Path.exists()``
probes performed by :func:`resolve_data_dir`.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import json
from array import array as _c_array
from collections import Counter
import os
import re
import struct
import tempfile
import warnings
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

try:
    from src.process.helpers import step5_codec
except ImportError:
    step5_codec = None

from .memory import (
    check_ram_budget,
    configure_memory_cap,
    get_active_ram_cap_mb,
    release_buffers,
    trim_memory,
)
from .metrics import (
    _hard_negative_band_stats,
    _patch_counts_fast,
    _STAGE5_BAND_MAX_RANK,
    _STAGE5_BAND_MIN_RANK,
    _STAGE5_RANK_CUTOFF,
    audit_split_feasibility,
    audit_step2_urls,
    count_pypi_repo_collisions,
    step2_crawl_dropoffs,
    summarize_counter,
    summarize_distribution,
)

_COLAB_DRIVE_DATA_DIRS = (
    "/content/drive/MyDrive/Data Science/data",
    "/content/MyDrive/MyDrive/Data Science/data",
)

_REPO_SHARD_SUFFIXES = ("-pairs", "-mined", "-filtered", "-task-instances", "-prs")
_PAIR_COLUMNS = [
    "query",
    "positive_id",
    "positive_code",
    "negative_ids",
    "negative_codes",
    "repo",
    "base_commit",
    "instance_id",
]
_COMPACT_INDEX_COLUMNS = [
    "query_idx",
    "pos_id_idx",
    "pos_code_idx",
    "neg_pool_idx",
    "repo_idx",
    "commit_idx",
    "inst_idx",
]
_COMPACT_ALL_COLUMNS = ["kind", "str_val", "neg_id_idxs", "neg_code_idxs"] + _COMPACT_INDEX_COLUMNS
_STEP1_COLUMNS = ["rank", "name", "url", "github", "stars", "pulls"]

# Stage 1 pair-shard stages and their on-disk filename suffixes.
_STAGE_SHARD_SUFFIXES = {"step5": "-pairs", "step6": "-mined", "step7": "-filtered"}
_DRIVE_DUP_RE = re.compile(r" \(\d+\)$")


def resolve_data_dir() -> Path:
    """Locate the pipeline ``data/`` directory.

    Order: ``DATA_DIR`` env var, ``DS_DATA_DIR`` env var, ``./data`` relative to
    the current directory, the known Colab Drive mount points, and finally
    ``<repo root>/data`` inferred from this file's location.
    """
    for env_key in ("DATA_DIR", "DS_DATA_DIR"):
        value = os.environ.get(env_key)
        if value:
            return Path(value)
    local_data = Path("data")
    if local_data.exists():
        return local_data.absolute()
    for candidate in _COLAB_DRIVE_DATA_DIRS:
        candidate_path = Path(candidate)
        if candidate_path.exists():
            return candidate_path
    try:
        # eda_helpers/loaders.py sits three levels below the repo root
        # (notebooks/eda/eda_helpers/loaders.py -> parents[3] == repo root).
        repo_root = Path(__file__).resolve().parents[3]
    except NameError:
        repo_root = Path.cwd()
    return repo_root / "data"


DATA_DIR: Path = resolve_data_dir()
EDA_CACHE_DIR: Path = (
    Path(os.environ["EDA_CACHE_DIR"]) if os.environ.get("EDA_CACHE_DIR") else DATA_DIR / "eda_cache"
)
SELECTED_REPOS: list[str] | None = None


def presentation_dirs() -> tuple[Path, Path]:
    """Return ``(data_dir, cache_dir)`` for the presentation notebook cells.

    Small indirection so notebook cells reference the resolved locations via
    neutral lowercase names — the rendered deck shows cell source, and the
    implementation constant names should never appear in it.
    """
    return DATA_DIR, EDA_CACHE_DIR


def normalize_repo_stem(raw: str | None) -> str:
    """Map any repo reference (``owner/repo``, shard filename, stem) to its canonical stem.

    Strips paths, extensions, and the well-known shard suffixes
    (``-pairs``, ``-mined``, ``-filtered``, ``-task-instances``) and replaces
    ``/`` with ``__`` so owner/repo pairs stay single-token DataFrame keys.
    """
    if raw is None:
        return ""
    text = str(raw).strip().replace("\\", "/")
    if not text:
        return ""
    last_segment = text.rstrip("/").split("/")[-1]
    stem, dot, ext = last_segment.rpartition(".")
    if dot and stem and ext and ext.replace("-", "").replace("_", "").isalnum():
        base = stem
        changed = True
        while changed:
            changed = False
            for suffix in _REPO_SHARD_SUFFIXES:
                if base.endswith(suffix) and len(base) > len(suffix):
                    base = base[: -len(suffix)]
                    changed = True
                    break
        return base.replace("/", "__")
    if "/" in text:
        return text.replace("/", "__")
    return text


def _is_compact_schema(schema: pa.Schema) -> bool:
    return set(schema.names) == set(_COMPACT_ALL_COLUMNS)


def decode_step5_compact_fallback(path: Path) -> pd.DataFrame:
    """Decode a compact step5 pairs parquet without ``src.process.helpers.step5_codec``.

    The compact layout interleaves three row kinds: string-dictionary rows
    (``kind == 0``), negative-pool rows (``kind == 1``), and pair rows
    (``kind == 2``) whose index columns point into the dictionaries and pools.
    Non-compact shards are read directly with the declared pair columns.
    """
    path = Path(path)
    parquet_file = pq.ParquetFile(str(path))
    schema = parquet_file.schema_arrow
    if not _is_compact_schema(schema):
        data: dict[str, list] = {}
        for name in _PAIR_COLUMNS:
            if name in schema.names:
                data[name] = parquet_file.read(columns=[name])[name].to_pylist()
        return pd.DataFrame(data, columns=[name for name in _PAIR_COLUMNS if name in data])

    strings: list[str | None] = []
    neg_id_pools: list[list[int] | None] = []
    neg_code_pools: list[list[int] | None] = []
    pair_sources: list[tuple[int, int | None]] = []

    for row_group in range(parquet_file.metadata.num_row_groups):
        kind_values = parquet_file.read_row_group(row_group, columns=["kind"])["kind"].to_pylist()
        kind_min, kind_max = min(kind_values), max(kind_values)
        if kind_min == kind_max == 0:
            strings.extend(
                parquet_file.read_row_group(row_group, columns=["str_val"])["str_val"].to_pylist()
            )
        elif kind_min == kind_max == 1:
            pool_table = parquet_file.read_row_group(
                row_group, columns=["neg_id_idxs", "neg_code_idxs"]
            )
            neg_id_pools.extend(pool_table["neg_id_idxs"].to_pylist())
            neg_code_pools.extend(pool_table["neg_code_idxs"].to_pylist())
        elif kind_min == kind_max == 2:
            pair_sources.append((row_group, None))
        else:
            mixed = parquet_file.read_row_group(row_group, columns=_COMPACT_ALL_COLUMNS)
            kinds = mixed["kind"].to_pylist()
            str_values = mixed["str_val"].to_pylist()
            neg_id_values = mixed["neg_id_idxs"].to_pylist()
            neg_code_values = mixed["neg_code_idxs"].to_pylist()
            for offset, kind in enumerate(kinds):
                if kind == 0:
                    strings.append(str_values[offset])
                elif kind == 1:
                    neg_id_pools.append(neg_id_values[offset])
                    neg_code_pools.append(neg_code_values[offset])
                else:
                    pair_sources.append((row_group, offset))

    def decoded_string(index: int | None) -> str | None:
        return None if index is None else strings[index]

    def decoded_pool(pool_indices: list[int] | None) -> list[str] | None:
        if pool_indices is None:
            return None
        return [None if i is None else strings[i] for i in pool_indices]

    rows: list[dict] = []

    def emit_pair(index_values: list) -> None:
        (
            query_idx,
            pos_id_idx,
            pos_code_idx,
            neg_pool_idx,
            repo_idx,
            commit_idx,
            inst_idx,
        ) = index_values
        neg_id_indices = None if neg_pool_idx is None else neg_id_pools[neg_pool_idx]
        neg_code_indices = None if neg_pool_idx is None else neg_code_pools[neg_pool_idx]
        rows.append(
            {
                "query": decoded_string(query_idx),
                "positive_id": decoded_string(pos_id_idx),
                "positive_code": decoded_string(pos_code_idx),
                "negative_ids": decoded_pool(neg_id_indices),
                "negative_codes": decoded_pool(neg_code_indices),
                "repo": decoded_string(repo_idx),
                "base_commit": decoded_string(commit_idx),
                "instance_id": decoded_string(inst_idx),
            }
        )

    for row_group, row_offset in pair_sources:
        index_table = parquet_file.read_row_group(row_group, columns=_COMPACT_INDEX_COLUMNS)
        if row_offset is None:
            columns = {
                name: index_table[name].to_pylist() for name in _COMPACT_INDEX_COLUMNS
            }
            for offset in range(len(columns["query_idx"])):
                emit_pair([columns[name][offset] for name in _COMPACT_INDEX_COLUMNS])
        else:
            emit_pair([index_table[name].to_pylist()[row_offset] for name in _COMPACT_INDEX_COLUMNS])

    return pd.DataFrame(rows, columns=_PAIR_COLUMNS)


def _normalize_repos_arg(repos: Sequence[str] | str | None) -> set[str] | None:
    if repos is None:
        return None
    if isinstance(repos, str):
        repos = [repos]
    normalized = {normalize_repo_stem(repo) for repo in repos}
    normalized.discard("")
    return normalized or None


def _read_jsonl_records(path: Path) -> list[dict]:
    records: list[dict] = []
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                warnings.warn(f"Skipping malformed JSONL line {line_number} in {path}: {exc}")
    return records


_ARROW_TRIM_BYTES = 64 * 1024 * 1024


def _stream_budget_checkpoint(shard_index: int, max_ram_mb: int | None, stage: str) -> None:
    """Streaming guard between shard frames: trim, then enforce the RAM cap.

    Trims every ~50 shards (so freed Arrow buffers actually leave the RSS) or
    as soon as Arrow holds more than 64 MB, then raises
    :class:`MemoryBudgetExceeded` when the live RSS exceeds the cap — so huge
    multi-shard loads stop cleanly instead of swapping.
    """
    if shard_index and shard_index % 50 == 0:
        trim_memory()
    if pa.total_allocated_bytes() > _ARROW_TRIM_BYTES:
        trim_memory()
    check_ram_budget(max_ram_mb, context=f"load {stage}")


def _empty_stage_frame(stage: str) -> pd.DataFrame:
    if stage == "step1":
        return pd.DataFrame(columns=_STEP1_COLUMNS)
    if stage == "step2":
        return pd.DataFrame(columns=["owner_repo"])
    if stage == "step5":
        return pd.DataFrame(columns=_PAIR_COLUMNS)
    return pd.DataFrame()


def _read_parquet_columns_scalar_first(
    path: Path,
    columns: Sequence[str] | None = None,
    include_nested: bool = False,
) -> pd.DataFrame:
    """Read a parquet shard column-by-column, skipping nested (large_list) columns.

    Whole-table reads on nested large_list columns raise ArrowNotImplementedError,
    so nested columns are skipped unless ``include_nested=True`` is passed.
    """
    schema = pq.read_schema(str(path))
    requested = None if columns is None else [str(name) for name in columns]
    if requested is not None:
        unknown = [name for name in requested if name not in schema.names]
        if unknown:
            raise ValueError(f"Columns not present in {Path(path).name}: {unknown}")
        for name in requested:
            field_type = schema.field(name).type
            if pa.types.is_nested(field_type) and not include_nested:
                raise ValueError(
                    f"Column '{name}' has nested type {field_type}; whole-table reads on "
                    "nested large_list columns raise ArrowNotImplementedError. Re-run "
                    "with include_nested=True to opt in."
                )
    data: dict[str, list] = {}
    for field in schema:
        name = field.name
        if requested is not None and name not in requested:
            continue
        if pa.types.is_nested(field.type) and not include_nested:
            continue
        data[name] = pq.read_table(str(path), columns=[name])[name].to_pylist()
    return pd.DataFrame(data)


def _load_step1_frame(data_dir: Path, repos_norm: set[str] | None, max_rows: int | None) -> pd.DataFrame:
    path = data_dir / "step1_output" / "pypi_rankings.jsonl"
    if not path.exists():
        warnings.warn(f"{path} not found; returning empty step1 frame")
        return _empty_stage_frame("step1")
    records = _read_jsonl_records(path)
    if not records:
        return _empty_stage_frame("step1")
    frame = pd.DataFrame(records).reindex(columns=_STEP1_COLUMNS)
    return frame.head(max_rows) if max_rows else frame


def _load_step2_frame(data_dir: Path, repos_norm: set[str] | None, max_rows: int | None) -> pd.DataFrame:
    path = data_dir / "step2_output" / "valid_top_pypi_gitrepos.jsonl"
    if not path.exists():
        warnings.warn(f"{path} not found; returning empty step2 frame")
        return _empty_stage_frame("step2")
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict):
        payload = payload.get("repos") or payload.get("owner_repos") or []
    if not isinstance(payload, list):
        payload = [payload]
    owner_repos = [item if isinstance(item, str) else str(item) for item in payload]
    if repos_norm:
        owner_repos = [repo for repo in owner_repos if normalize_repo_stem(repo) in repos_norm]
    frame = pd.DataFrame({"owner_repo": owner_repos})
    return frame.head(max_rows) if max_rows else frame


def _load_step3_frame(
    data_dir: Path,
    repos_norm: set[str] | None,
    max_rows: int | None,
    max_ram_mb: int | None = None,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    stage_dir = data_dir / "step3_output"
    frames: list[pd.DataFrame] = []
    shard_index = 0
    for sub_dir_name in ("tasks", "prs"):
        sub_dir = stage_dir / sub_dir_name
        if not sub_dir.exists():
            continue
        for shard in sorted(sub_dir.glob("*.parquet")) + sorted(sub_dir.glob("*.jsonl")):
            stem = normalize_repo_stem(shard.name)
            if repos_norm and stem not in repos_norm:
                continue
            if shard.suffix == ".parquet":
                if columns is None:
                    frame = _read_parquet_columns_scalar_first(shard)
                else:
                    # Task and PR shards carry different fields, so intersect
                    # the request with each shard's schema instead of failing
                    # the whole load on the first heterogeneous shard.
                    schema_names = pq.read_schema(str(shard)).names
                    selected = [str(name) for name in columns if str(name) in schema_names]
                    if not selected:
                        continue
                    frame = _read_parquet_columns_scalar_first(shard, columns=selected)
            else:
                records = _read_jsonl_records(shard)
                frame = pd.DataFrame(records) if records else pd.DataFrame()
                if columns is not None and not frame.empty:
                    frame = frame.reindex(columns=[str(name) for name in columns])
            if frame.empty:
                continue
            frame["repo_stem"] = stem
            if max_rows:
                frame = frame.head(max_rows)
            _stream_budget_checkpoint(shard_index, max_ram_mb, "step3")
            frames.append(frame)
            shard_index += 1
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _decode_step4_records(records: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for record in records:
        row = dict(record)
        payload_raw = row.pop("payload_json", None)
        payload, _malformed = _decode_payload_dict_counted(payload_raw)
        for key, value in payload.items():
            row.setdefault(key, value)
        row["test_patch"] = row.get("test_patch")
        rows.append(row)
    return rows


def _load_step4_frame(
    data_dir: Path,
    repos_norm: set[str] | None,
    max_rows: int | None,
    max_ram_mb: int | None = None,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    stage_dir = data_dir / "step4_output"
    shards: list[tuple[Path, str]] = [
        (shard, normalize_repo_stem(shard.name))
        for shard in sorted(stage_dir.glob("*.jsonl"))
    ]
    shards += [
        (shard, normalize_repo_stem(shard.name))
        for shard in sorted(stage_dir.glob("*.parquet"))
    ]
    tasks_dir = stage_dir / "tasks"
    if tasks_dir.is_dir():
        for shard in sorted(tasks_dir.rglob("part-*.parquet")):
            owner_repo = "/".join(shard.relative_to(stage_dir).parts[1:-1])
            stem = normalize_repo_stem(owner_repo) if owner_repo else normalize_repo_stem(shard.name)
            shards.append((shard, stem))
    frames: list[pd.DataFrame] = []
    for shard_index, (shard, stem) in enumerate(shards):
        if repos_norm and stem not in repos_norm:
            continue
        if shard.suffix == ".parquet":
            records: list[dict] = _read_parquet_columns_scalar_first(shard).to_dict("records")
        else:
            records = _read_jsonl_records(shard)
        rows = _decode_step4_records(records)
        del records
        if not rows:
            continue
        frame = pd.DataFrame(rows)
        frame["repo_stem"] = stem
        if max_rows:
            frame = frame.head(max_rows)
        if columns is not None:
            # Decoded payload fields only exist after decoding, so the
            # column selection happens on the decoded frame (the raw
            # payload column itself is replaced by its decoded fields).
            selected = [str(name) for name in columns if str(name) in frame.columns]
            if "repo_stem" not in selected:
                selected.append("repo_stem")
            frame = frame[selected]
        _stream_budget_checkpoint(shard_index, max_ram_mb, "step4")
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _load_step5_frame(
    data_dir: Path,
    repos_norm: set[str] | None,
    max_rows: int | None,
    decode_step5: bool,
    include_nested: bool,
    max_ram_mb: int | None = None,
) -> pd.DataFrame:
    stage_dir = data_dir / "step5_output"
    frames: list[pd.DataFrame] = []
    for shard_index, shard in enumerate(sorted(stage_dir.glob("*-pairs.parquet"))):
        stem = normalize_repo_stem(shard.name)
        if repos_norm and stem not in repos_norm:
            continue
        if not decode_step5:
            frame = _read_parquet_columns_scalar_first(shard, include_nested=include_nested)
        elif step5_codec is not None and _is_compact_schema(pq.read_schema(str(shard))):
            table = step5_codec.decode_compact_table(str(shard))
            frame = (
                _empty_stage_frame("step5")
                if table.num_rows == 0
                else table.combine_chunks().to_pandas()
            )
            del table
        else:
            frame = decode_step5_compact_fallback(shard)
        if max_rows:
            frame = frame.head(max_rows)
        _stream_budget_checkpoint(shard_index, max_ram_mb, "step5")
        frames.append(frame)
    if not frames:
        return _empty_stage_frame("step5")
    return pd.concat(frames, ignore_index=True)


def _load_step6_7_frame(
    data_dir: Path,
    stage: str,
    repos_norm: set[str] | None,
    columns: Sequence[str] | None,
    max_rows: int | None,
    include_nested: bool,
    max_ram_mb: int | None = None,
) -> pd.DataFrame:
    stage_dir = data_dir / f"{stage}_output"
    frames: list[pd.DataFrame] = []
    for shard_index, shard in enumerate(sorted(stage_dir.glob("*.parquet"))):
        stem = normalize_repo_stem(shard.name)
        if repos_norm and stem not in repos_norm:
            continue
        frame = _read_parquet_columns_scalar_first(
            shard, columns=columns, include_nested=include_nested
        )
        if max_rows:
            frame = frame.head(max_rows)
        _stream_budget_checkpoint(shard_index, max_ram_mb, stage)
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_stage_data(
    data_dir: Path,
    stage: str,
    repos: Sequence[str] | str | None = None,
    columns: Sequence[str] | None = None,
    max_rows_per_repo: int | None = None,
    decode_step5: bool = True,
    include_nested: bool = False,
    max_ram_mb: int | None = None,
) -> pd.DataFrame:
    """Load one pipeline stage as a DataFrame, optionally subset to ``repos``.

    Step 1 stays unfiltered (whole-corpus ranking); step 2 filters rows by repo
    stem; steps 3-7 filter per-repository shard files. Absent stage directories
    warn and return an empty frame so any stage can be analyzed over a partial
    ``data/`` checkout. During multi-shard loads the live RSS is checked against
    the RAM cap (``max_ram_mb``, else ``EDA_MAX_RAM_MB`` / the configured cap /
    the 1,536 MB default) before every appended frame and :class:`MemoryBudgetExceeded`
    is raised past it, after a best-effort trim.
    """
    data_dir = Path(data_dir)
    stage = str(stage)
    known_stages = ("step1", "step2", "step3", "step4", "step5", "step6", "step7")
    if stage not in known_stages:
        raise ValueError(f"Unknown stage '{stage}'; expected one of {known_stages}")
    repos_norm = _normalize_repos_arg(repos)
    stage_dir = data_dir / f"{stage}_output"
    if not stage_dir.exists():
        warnings.warn(f"{stage_dir} not found; returning empty DataFrame for {stage}")
        return _empty_stage_frame(stage)
    if stage == "step1":
        return _load_step1_frame(data_dir, repos_norm, max_rows_per_repo)
    if stage == "step2":
        return _load_step2_frame(data_dir, repos_norm, max_rows_per_repo)
    if stage == "step3":
        return _load_step3_frame(
            data_dir, repos_norm, max_rows_per_repo, max_ram_mb, columns=columns
        )
    if stage == "step4":
        return _load_step4_frame(
            data_dir, repos_norm, max_rows_per_repo, max_ram_mb, columns=columns
        )
    if stage == "step5":
        return _load_step5_frame(
            data_dir, repos_norm, max_rows_per_repo, decode_step5, include_nested, max_ram_mb
        )
    return _load_step6_7_frame(
        data_dir, stage, repos_norm, columns, max_rows_per_repo, include_nested, max_ram_mb
    )


def _kind_bounds(parquet_file: pq.ParquetFile, rg_idx: int, kind_col_idx: int) -> tuple[int | None, int | None]:
    """Min/max of the ``kind`` column for one row group (statistics fast path)."""
    col_meta = parquet_file.metadata.row_group(rg_idx).column(kind_col_idx)
    stats = col_meta.statistics if col_meta.is_stats_set else None
    if stats is not None and stats.has_min_max:
        return stats.min, stats.max
    kind_col = parquet_file.read_row_group(rg_idx, columns=["kind"])["kind"]
    return pc.min(kind_col).as_py(), pc.max(kind_col).as_py()


def _count_compact_pairs(parquet_file: pq.ParquetFile) -> tuple[int, int]:
    """Count pair rows and distinct instances in a compact step5 shard.

    Pair rows are the ``kind == 2`` records. Pure-pair row groups (``kind``
    min == max == 2) are counted from row-group metadata alone; mixed row
    groups are filtered on ``kind``. Distinct instances are the distinct
    ``inst_idx`` dictionary indices of the pair rows, accumulated per row
    group via ``pc.unique`` — each row group's Arrow object is released
    immediately so 22k-shard scans never accumulate instance arrays.
    """
    metadata = parquet_file.metadata
    kind_col_idx = parquet_file.schema_arrow.get_field_index("kind")
    pairs = 0
    seen_inst: set[int] = set()
    for rg in range(metadata.num_row_groups):
        kmin, kmax = _kind_bounds(parquet_file, rg, kind_col_idx)
        if kmin is None and kmax is None:
            continue  # all-null kind column: no pair rows
        if kmin == 2 and kmax == 2:
            pairs += metadata.row_group(rg).num_rows
            inst_idx = pc.cast(
                parquet_file.read_row_group(rg, columns=["inst_idx"])["inst_idx"], pa.int64()
            )
            seen_inst.update(v for v in pc.unique(inst_idx).to_pylist() if v is not None)
            del inst_idx
        else:
            mixed = parquet_file.read_row_group(rg, columns=["kind", "inst_idx"])
            mask = pc.equal(mixed["kind"], pa.scalar(2, type=mixed["kind"].type))
            n = int(pc.sum(pc.cast(mask, pa.int64())).as_py() or 0)
            if n:
                pairs += n
                filtered = pc.cast(mixed["inst_idx"].filter(mask), pa.int64())
                seen_inst.update(v for v in pc.unique(filtered).to_pylist() if v is not None)
                del filtered
            del mixed, mask
    return pairs, len(seen_inst)


def _count_shard_pairs(path: Path) -> tuple[int, int]:
    """Return ``(pairs, distinct_instances)`` for one step5/6/7 pair shard.

    Compact step5 shards are counted via the ``kind`` row-group layout; plain
    (unpacked) shards report ``num_rows`` pairs and stream ``instance_id`` in
    8 KiB-row batches into a set of seen ids (every batch is released
    immediately, so whole repo columns are never loaded at once). Empty shards
    report ``(0, 0)``.
    """
    parquet_file = pq.ParquetFile(str(path))
    metadata = parquet_file.metadata
    if metadata.num_rows == 0:
        return 0, 0
    schema = parquet_file.schema_arrow
    if _is_compact_schema(schema):
        return _count_compact_pairs(parquet_file)
    pairs = int(metadata.num_rows)
    distinct = 0
    if "instance_id" in schema.names:
        seen_ids: set[str] = set()
        for batch in parquet_file.iter_batches(batch_size=8192, columns=["instance_id"]):
            seen_ids.update(v for v in pc.unique(batch["instance_id"]).to_pylist() if v is not None)
            del batch
        distinct = len(seen_ids)
    return pairs, distinct


def scan_stage_shards(data_dir: Path, stage: str, max_ram_mb: int | None = None) -> pd.DataFrame:
    """Scan one pair-shard stage (step5/6/7) directly from disk.

    Returns one row per canonical repository shard with columns ``repo_stem``,
    ``size_bytes``, ``pairs``, and ``distinct_instances``. Drive upload
    duplicates (``name (N).parquet``) are ignored whenever the canonical shard
    exists (one duplicate copy is used as fallback only when the canonical
    shard is missing — duplicates are never summed onto a canonical scan), and
    non-parquet strays (``.zip``, ``.jsonl``, ...) are ignored. A missing stage
    directory yields an empty frame so partial ``data/`` trees work cleanly.

    The RAM cap is installed at scan entry via :func:`configure_memory_cap`
    (``max_ram_mb`` argument, else ``EDA_MAX_RAM_MB`` / the 1,536 MB default);
    every 200 shards freed memory is trimmed and the live RSS is checked
    against the cap, raising :class:`MemoryBudgetExceeded` past it.
    """
    if stage not in _STAGE_SHARD_SUFFIXES:
        raise ValueError(f"Unknown stage '{stage}'; expected one of {sorted(_STAGE_SHARD_SUFFIXES)}")
    stage_dir = Path(data_dir) / f"{stage}_output"
    scan_columns = ["repo_stem", "size_bytes", "pairs", "distinct_instances"]
    if not stage_dir.is_dir():
        return pd.DataFrame(columns=scan_columns)
    cap = configure_memory_cap(max_ram_mb)
    suffix = _STAGE_SHARD_SUFFIXES[stage]
    canonical: dict[str, Path] = {}
    dup_copies: dict[str, list[Path]] = {}
    for path in sorted(stage_dir.iterdir()):
        if not path.is_file() or path.suffix != ".parquet":
            continue
        stem = path.stem
        dup_match = _DRIVE_DUP_RE.search(stem)
        base_stem = stem[: dup_match.start()] if dup_match else stem
        if not base_stem.endswith(suffix) or len(base_stem) <= len(suffix):
            continue
        # normalize_repo_stem strips shard suffixes only in the presence of an
        # extension, so re-attach one before normalizing.
        repo_stem = normalize_repo_stem(base_stem + ".parquet")
        if not repo_stem:
            continue
        if dup_match:
            dup_copies.setdefault(repo_stem, []).append(path)
        else:
            canonical[repo_stem] = path
    rows: list[dict] = []
    shard_keys = sorted(set(canonical) | set(dup_copies))
    for shard_count, repo_stem in enumerate(shard_keys):
        # Never sum a duplicate onto the canonical shard's counts: the copies
        # are byte-identical Drive uploads of the same scan.
        paths = [canonical[repo_stem]] if repo_stem in canonical else dup_copies[repo_stem][:1]
        pairs = 0
        distinct = 0
        for shard_path in paths:
            shard_pairs, shard_distinct = _count_shard_pairs(shard_path)
            pairs += shard_pairs
            distinct += shard_distinct
        size_bytes = sum(path.stat().st_size for path in paths)
        rows.append(
            {
                "repo_stem": repo_stem,
                "size_bytes": size_bytes,
                "pairs": pairs,
                "distinct_instances": distinct,
            }
        )
        if (shard_count + 1) % 200 == 0:
            trim_memory()
            check_ram_budget(cap, context=f"scan {stage}")
    return pd.DataFrame(rows, columns=scan_columns)


def scan_upstream_stage_counts(data_dir: Path, max_ram_mb: int | None = None) -> pd.DataFrame:
    """Count upstream (steps 1-4) corpus inputs directly from disk.

    Returns a long-format frame with columns ``stage``, ``metric``, ``value``.
    Missing stage directories are skipped silently so partial ``data/`` trees
    work cleanly. During the step3/step4 shard-metadata scans, freed memory is
    trimmed every 200 shards and the live RSS is checked against the RAM cap
    (``max_ram_mb``, else ``EDA_MAX_RAM_MB`` / the configured cap / the
    1,536 MB default).
    """
    data_dir = Path(data_dir)
    cap = get_active_ram_cap_mb(max_ram_mb)
    rows: list[dict] = []

    def _sum_shard_rows(paths: list[Path], stage: str) -> int:
        total = 0
        for shard_index, path in enumerate(paths):
            total += pq.read_metadata(str(path)).num_rows
            if (shard_index + 1) % 200 == 0:
                trim_memory()
                check_ram_budget(cap, context=f"scan {stage}")
        return total

    step1_path = data_dir / "step1_output" / "pypi_rankings.jsonl"
    if step1_path.exists():
        with open(step1_path, encoding="utf-8") as handle:
            packages = sum(1 for line in handle if line.strip())
        rows.append({"stage": "step1", "metric": "packages ranked", "value": packages})

    step2_path = data_dir / "step2_output" / "valid_top_pypi_gitrepos.jsonl"
    if step2_path.exists():
        with open(step2_path, encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, dict):
            payload = payload.get("repos") or payload.get("owner_repos") or []
        if not isinstance(payload, list):
            payload = [payload]
        rows.append({"stage": "step2", "metric": "valid github repos", "value": len(payload)})

    tasks_dir = data_dir / "step3_output" / "tasks"
    if tasks_dir.is_dir():
        shards = sorted(tasks_dir.glob("*-task-instances.parquet"))
        rows.append({"stage": "step3", "metric": "task-instance shards", "value": len(shards)})
        rows.append(
            {
                "stage": "step3",
                "metric": "task-instance rows",
                "value": _sum_shard_rows(shards, "step3"),
            }
        )
    prs_dir = data_dir / "step3_output" / "prs"
    if prs_dir.is_dir():
        pr_shards = sorted(prs_dir.glob("*-prs.parquet"))
        rows.append({"stage": "step3", "metric": "PR shards", "value": len(pr_shards)})
        rows.append(
            {
                "stage": "step3",
                "metric": "PR rows",
                "value": _sum_shard_rows(pr_shards, "step3"),
            }
        )

    step4_tasks = data_dir / "step4_output" / "tasks"
    if step4_tasks.is_dir():
        part_files = sorted(step4_tasks.rglob("part-*.parquet"))
        repo_dirs = {path.parent for path in part_files}
        rows.append({"stage": "step4", "metric": "repos with task instances", "value": len(repo_dirs)})
        rows.append(
            {
                "stage": "step4",
                "metric": "task-instance rows",
                "value": _sum_shard_rows(part_files, "step4"),
            }
        )
    return pd.DataFrame(rows, columns=["stage", "metric", "value"])


def assign_repo_tier(pair_count: int) -> str:
    """Bucket a per-repository pair count into zero/small/medium/large/heavy."""
    if pair_count <= 0:
        return "zero"
    if pair_count <= 5:
        return "small"
    if pair_count <= 30:
        return "medium"
    if pair_count <= 100:
        return "large"
    return "heavy"


_FUNNEL_COLUMNS = [
    "repo_stem",
    "step5_size_bytes",
    "step6_size_bytes",
    "step7_size_bytes",
    "step5_pairs",
    "step5_distinct_instances",
    "step6_pairs",
    "step6_distinct_instances",
    "step7_pairs",
    "step7_distinct_instances",
    "in_step5",
    "in_step6",
    "in_step7",
    "dropped_after_step5",
    "repo_tier",
]


def _build_funnel_frame(data_dir: Path, max_ram_mb: int | None = None) -> pd.DataFrame:
    scans = {
        step: scan_stage_shards(data_dir, step, max_ram_mb=max_ram_mb)
        for step in _STAGE_SHARD_SUFFIXES
    }
    repo_order: list[str] = []
    seen: set[str] = set()
    for step in _STAGE_SHARD_SUFFIXES:
        for stem in scans[step]["repo_stem"]:
            if stem not in seen:
                seen.add(stem)
                repo_order.append(str(stem))
    indexed = {step: frame.set_index("repo_stem") for step, frame in scans.items() if len(frame)}
    rows: list[dict] = []
    for stem in repo_order:
        row: dict = {"repo_stem": stem}
        for step in _STAGE_SHARD_SUFFIXES:
            scan = indexed.get(step)
            present = scan is not None and stem in scan.index
            row[f"{step}_size_bytes"] = int(scan.at[stem, "size_bytes"]) if present else 0
            row[f"{step}_pairs"] = int(scan.at[stem, "pairs"]) if present else 0
            row[f"{step}_distinct_instances"] = int(scan.at[stem, "distinct_instances"]) if present else 0
            row[f"in_{step}"] = bool(present)
        row["dropped_after_step5"] = row["in_step5"] and not row["in_step6"]
        row["repo_tier"] = assign_repo_tier(row["step6_pairs"])
        rows.append(row)
    return pd.DataFrame(rows, columns=_FUNNEL_COLUMNS)


def build_stage1_repo_funnel(
    data_dir: Path,
    cache_dir: Path | None = None,
    force: bool = False,
    max_ram_mb: int | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Build the per-repository step5 -> step6 -> step7 funnel from disk shards.

    Every count is computed by :func:`scan_stage_shards` over the local
    ``step5_output`` / ``step6_output`` / ``step7_output`` Parquet shards — no
    manifests are read. When ``cache_dir`` is given, the funnel frame is cached
    as ``stage1_repo_funnel.parquet`` via :func:`load_or_compute_stage`
    (pass ``force=True`` to rescan). ``max_ram_mb`` (else ``EDA_MAX_RAM_MB`` /
    the 1,536 MB default) is forwarded to the shard scans on cache misses.
    Raises FileNotFoundError only when none of the three stage directories
    exist under ``data_dir``.
    """
    data_dir = Path(data_dir)
    stage_dirs = [data_dir / f"{step}_output" for step in _STAGE_SHARD_SUFFIXES]
    if not any(stage_dir.is_dir() for stage_dir in stage_dirs):
        raise FileNotFoundError(
            f"None of step5_output/step6_output/step7_output exist under {data_dir}"
        )

    def _compute() -> pd.DataFrame:
        return _build_funnel_frame(data_dir, max_ram_mb=max_ram_mb)

    if cache_dir is not None:
        funnel_df = load_or_compute_stage(
            Path(cache_dir) / "stage1_repo_funnel.parquet", force=force, compute_fn=_compute
        )
    else:
        funnel_df = _compute()
    summary = summarize_corpus_funnel(funnel_df)
    return funnel_df, summary


def summarize_corpus_funnel(funnel_df: pd.DataFrame, upstream_df: pd.DataFrame | None = None) -> dict:
    """Aggregate the scanned funnel frame into step-level counts and attrition.

    Everything is computed strictly from ``funnel_df`` (per-repository shard
    scan results) plus, optionally, the upstream counts frame from
    :func:`scan_upstream_stage_counts`.
    """
    funnel_df = pd.DataFrame(funnel_df)
    summary: dict = {}
    has_rows = len(funnel_df) > 0
    for step in _STAGE_SHARD_SUFFIXES:
        pairs_col = f"{step}_pairs"
        inst_col = f"{step}_distinct_instances"
        in_col = f"in_{step}"
        if pairs_col in funnel_df.columns and has_rows:
            if in_col in funnel_df.columns:
                sub = funnel_df[funnel_df[in_col].astype(bool)]
            else:
                sub = funnel_df
            pairs = pd.to_numeric(sub[pairs_col], errors="coerce").fillna(0)
            instances = pd.to_numeric(sub[inst_col], errors="coerce").fillna(0)
            summary[step] = {
                "shards": int(len(sub)),
                "repos_with_pairs": int((pairs > 0).sum()),
                "repos_zero_pairs": int((pairs == 0).sum()),
                "total_pairs": int(pairs.sum()),
                "total_distinct_instances": int(instances.sum()),
            }
        else:
            summary[step] = {
                "shards": 0,
                "repos_with_pairs": 0,
                "repos_zero_pairs": 0,
                "total_pairs": 0,
                "total_distinct_instances": 0,
            }
    total5 = summary["step5"]["total_pairs"]
    total6 = summary["step6"]["total_pairs"]
    total7 = summary["step7"]["total_pairs"]
    inst6 = summary["step6"]["total_distinct_instances"]
    inst7 = summary["step7"]["total_distinct_instances"]
    has_membership = {"in_step5", "in_step6", "in_step7"}.issubset(funnel_df.columns)
    if has_membership and len(funnel_df):
        dropped = funnel_df[funnel_df["in_step5"] & ~funnel_df["in_step6"]]
        lost67 = funnel_df[funnel_df["in_step6"] & ~funnel_df["in_step7"]]
    else:
        dropped = funnel_df.iloc[0:0]
        lost67 = funnel_df.iloc[0:0]
    summary["attrition"] = {
        "repos_dropped_step5_to_step6": int(len(dropped)),
        "repos_dropped_step5_to_step6_names": sorted(str(s) for s in dropped.get("repo_stem", pd.Series(dtype=object))),
        "repos_lost_step6_to_step7": int(len(lost67)),
        "pair_retention_pct_step5_to_step6": round(100.0 * total6 / total5, 1) if total5 else 0.0,
        "pair_retention_pct_step6_to_step7": round(100.0 * total7 / total6, 1) if total6 else 0.0,
        "instance_retention_pct_step6_to_step7": round(100.0 * inst7 / inst6, 1) if inst6 else 0.0,
    }
    if upstream_df is not None and len(upstream_df):
        summary["upstream"] = [
            {"stage": str(row["stage"]), "metric": str(row["metric"]), "value": int(row["value"])}
            for _, row in pd.DataFrame(upstream_df).iterrows()
        ]
    return summary


def load_representative_step7_sample(
    data_dir: Path,
    repos: list[str] | str | None = None,
    max_ram_mb: int | None = None,
) -> pd.DataFrame:
    """Load one representative filtered repository sample for schema profiling.

    When ``repos`` is given, loads those repositories; otherwise picks the
    largest filtered repository present under ``data_dir / 'step7_output'`` so
    the schema profile sees rich, non-empty rows without scanning the entire
    corpus.
    """
    data_dir = Path(data_dir)
    if repos is not None:
        return load_stage_data(data_dir, "step7", repos=repos, max_ram_mb=max_ram_mb)
    step7_dir = data_dir / "step7_output"
    if not step7_dir.is_dir():
        return load_stage_data(data_dir, "step7", repos=None, max_ram_mb=max_ram_mb)
    candidates = sorted(
        (p for p in step7_dir.glob("*-filtered.parquet") if not _DRIVE_DUP_RE.search(p.name)),
        key=lambda path: path.stat().st_size,
        reverse=True,
    )
    if not candidates:
        return load_stage_data(data_dir, "step7", repos=None, max_ram_mb=max_ram_mb)
    sample_stem = normalize_repo_stem(candidates[0].name)
    return load_stage_data(data_dir, "step7", repos=[sample_stem], max_ram_mb=max_ram_mb)


_UPSTREAM_PRESENTATION_MAP: dict[tuple[str, str], tuple[str, str]] = {
    ("step1", "packages ranked"): ("1. PyPI Package Ranking", "Packages ranked"),
    ("step2", "valid github repos"): ("2. GitHub Repository Filter", "Valid GitHub repositories"),
    ("step3", "task-instance shards"): ("3. PR & Issue Scraping", "Repositories with candidate tasks"),
    ("step3", "task-instance rows"): ("3. PR & Issue Scraping", "Candidate task instances"),
    ("step3", "PR shards"): ("3. PR & Issue Scraping", "Repositories with pull requests"),
    ("step3", "PR rows"): ("3. PR & Issue Scraping", "Pull requests collected"),
    ("step4", "repos with task instances"): ("4. Task-Instance Assembly", "Repositories with assembled tasks"),
    ("step4", "task-instance rows"): ("4. Task-Instance Assembly", "Assembled task instances"),
}

# Fallback so an unmapped upstream metric still renders under the stage's
# presentation heading instead of leaking the raw "step3"-style key.
_UPSTREAM_STAGE_LABELS: dict[str, str] = {
    "step1": "1. PyPI Package Ranking",
    "step2": "2. GitHub Repository Filter",
    "step3": "3. PR & Issue Scraping",
    "step4": "4. Task-Instance Assembly",
}


def load_or_compute_upstream_counts(
    data_dir: Path, cache_dir: Path | None = None, force: bool = False
) -> pd.DataFrame:
    """Load or compute the upstream (steps 1-4) stage-count frame.

    Counts come from :func:`scan_upstream_stage_counts`; when ``cache_dir`` is
    given the frame is cached as ``stage_upstream_counts.parquet`` via
    :func:`load_or_compute_stage` (pass ``force=True`` to rescan).
    """
    data_dir = Path(data_dir)

    def _compute() -> pd.DataFrame:
        return scan_upstream_stage_counts(data_dir)

    if cache_dir is None:
        return _compute()
    return load_or_compute_stage(
        Path(cache_dir) / "stage_upstream_counts.parquet", force=force, compute_fn=_compute
    )


def format_presentation_funnel_table(summary: dict) -> pd.DataFrame:
    """Render ``summary`` in chronological stage order with presentation labels."""
    rows: list[tuple[str, str, str]] = []
    for entry in summary.get("upstream", []):
        stage_key = str(entry.get("stage", ""))
        key = (stage_key, str(entry.get("metric", "")))
        stage_label, metric_label = _UPSTREAM_PRESENTATION_MAP.get(
            key,
            (
                _UPSTREAM_STAGE_LABELS.get(stage_key, stage_key),
                str(entry.get("metric", "")).capitalize(),
            ),
        )
        rows.append((stage_label, metric_label, f"{int(entry.get('value', 0)):,}"))

    stage_labels = (
        ("step5", "5. Function-Level Pair Mining", "Mined query-function pairs"),
        ("step6", "6. Instance Expansion", "Expanded training pairs"),
        ("step7", "7. Quality Filtering", "Filtered training pairs"),
    )
    for step, label, pair_metric in stage_labels:
        stats = summary.get(step, {})
        rows += [
            (label, "Repositories processed", f"{int(stats.get('shards', 0)):,}"),
            (label, "Repositories with >= 1 pair", f"{int(stats.get('repos_with_pairs', 0)):,}"),
            (label, "Repositories with 0 pairs", f"{int(stats.get('repos_zero_pairs', 0)):,}"),
            (label, pair_metric, f"{int(stats.get('total_pairs', 0)):,}"),
            (
                label,
                "Distinct task instances",
                f"{int(stats.get('total_distinct_instances', 0)):,}",
            ),
        ]

    attrition = summary.get("attrition", {})
    rows += [
        (
            "Stage Attrition",
            "Repositories dropped (Step 5 -> Step 6)",
            f"{int(attrition.get('repos_dropped_step5_to_step6', 0)):,}",
        ),
        (
            "Stage Attrition",
            "Repositories lost (Step 6 -> Step 7)",
            f"{int(attrition.get('repos_lost_step6_to_step7', 0)):,}",
        ),
        (
            "Stage Attrition",
            "Pair retention (Step 5 -> Step 6)",
            f"{float(attrition.get('pair_retention_pct_step5_to_step6', 0.0)):.1f}%",
        ),
        (
            "Stage Attrition",
            "Pair retention (Step 6 -> Step 7)",
            f"{float(attrition.get('pair_retention_pct_step6_to_step7', 0.0)):.1f}%",
        ),
        (
            "Stage Attrition",
            "Distinct-instance retention (Step 6 -> Step 7)",
            f"{float(attrition.get('instance_retention_pct_step6_to_step7', 0.0)):.1f}%",
        ),
    ]
    return pd.DataFrame(rows, columns=["Pipeline Stage", "Metric", "Value"])


def format_corpus_summary_table(summary: dict) -> pd.DataFrame:
    """Render a :func:`summarize_corpus_funnel` summary as a readable long-format table."""
    rows: list[tuple[str, str, object]] = []
    stage_labels = (
        ("step5", "step5 — pair mining"),
        ("step6", "step6 — mined instances"),
        ("step7", "step7 — filtered instances"),
    )
    for step, label in stage_labels:
        stats = summary.get(step, {})
        rows += [
            (label, "repo shards", stats.get("shards", 0)),
            (label, "repos with >= 1 pair", stats.get("repos_with_pairs", 0)),
            (label, "repos with 0 pairs", stats.get("repos_zero_pairs", 0)),
            (label, "total pairs", stats.get("total_pairs", 0)),
            (label, "total distinct instances", stats.get("total_distinct_instances", 0)),
        ]
    for entry in summary.get("upstream", []):
        rows.append((f"{entry['stage']} — upstream input", entry["metric"], entry["value"]))
    attrition = summary.get("attrition", {})
    rows += [
        ("attrition", "repos dropped step5 -> step6", attrition.get("repos_dropped_step5_to_step6", 0)),
        ("attrition", "repos lost step6 -> step7", attrition.get("repos_lost_step6_to_step7", 0)),
        (
            "attrition",
            "pair retention step5 -> step6 (%)",
            attrition.get("pair_retention_pct_step5_to_step6", 0.0),
        ),
        (
            "attrition",
            "pair retention step6 -> step7 (%)",
            attrition.get("pair_retention_pct_step6_to_step7", 0.0),
        ),
        (
            "attrition",
            "distinct-instance retention step6 -> step7 (%)",
            attrition.get("instance_retention_pct_step6_to_step7", 0.0),
        ),
    ]
    return pd.DataFrame(rows, columns=["stage", "metric", "value"])


def load_or_compute_stage(
    cache_path: Path,
    force: bool = False,
    compute_fn: Callable[[], pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Read a parquet cache or compute it once via ``compute_fn`` and persist it.

    A corrupt cache file is warned about and recomputed rather than raising.
    """
    cache_path = Path(cache_path)
    if cache_path.exists() and not force:
        try:
            return pd.read_parquet(cache_path)
        except Exception as exc:
            warnings.warn(f"Corrupt cache at {cache_path}; recomputing ({exc})")
    frame = compute_fn()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache_path)
    return frame


def load_or_compute_stage2_audit(
    data_dir: Path, cache_dir: Path | None = None, force: bool = False
) -> dict:
    """Step 2 URL audit, repository collisions, and crawl drop-off stems.

    The audit itself is computed from the small Step 1 ranking frame, the
    collision counts are cached as ``stage2_collisions.parquet`` when
    ``cache_dir`` is given, and crawl coverage compares only shard
    *filenames* under the task/PR scraping outputs — no task or PR rows are
    read for this summary. Those shard filenames predominantly key by
    repository name alone (the owner is omitted, with occasional
    owner-prefixed variants), so coverage is matched on the repository-name
    component and then mapped back to the original owner/repository strings
    for display. Missing stage directories warn and simply yield empty
    components so partial data checkouts still work.
    """
    data_dir = Path(data_dir)
    step1_df = load_stage_data(data_dir, "step1")
    audit = audit_step2_urls(step1_df)

    def _compute_collisions() -> pd.DataFrame:
        return count_pypi_repo_collisions(step1_df)

    if cache_dir is not None:
        collisions = load_or_compute_stage(
            Path(cache_dir) / "stage2_collisions.parquet",
            force=force,
            compute_fn=_compute_collisions,
        )
    else:
        collisions = _compute_collisions()

    step2_df = load_stage_data(data_dir, "step2")
    step2_stems = (
        [str(value) for value in step2_df["owner_repo"]] if "owner_repo" in step2_df.columns else []
    )

    def _shard_names(sub_dir: Path) -> list[str]:
        if not sub_dir.is_dir():
            return []
        return [path.name for path in sorted(sub_dir.glob("*.parquet"))]

    def _repository_name_key(value: str, is_filename: bool = False) -> str:
        text = str(value)
        if is_filename:
            text = Path(text).name
            stem, dot, ext = text.rpartition(".")
            if dot and stem and ext.replace("-", "").replace("_", "").isalnum():
                text = stem
            changed = True
            while changed:
                changed = False
                for suffix in _REPO_SHARD_SUFFIXES:
                    if text.endswith(suffix) and len(text) > len(suffix):
                        text = text[: -len(suffix)]
                        changed = True
                        break
        else:
            text = text.rstrip("/").split("/")[-1]
        if "__" in text:
            text = text.rsplit("__", 1)[-1]
        return text

    step2_keys = [_repository_name_key(stem) for stem in step2_stems]
    task_keys = [
        _repository_name_key(name, is_filename=True)
        for name in _shard_names(data_dir / "step3_output" / "tasks")
    ]
    pr_keys = [
        _repository_name_key(name, is_filename=True)
        for name in _shard_names(data_dir / "step3_output" / "prs")
    ]
    key_dropoffs = step2_crawl_dropoffs(step2_keys, task_keys, pr_keys)

    def _expand_to_originals(missing_keys: list[str]) -> list[str]:
        queues: dict[str, list[str]] = {}
        for original, key in zip(step2_stems, step2_keys):
            queues.setdefault(key, []).append(original)
        expanded = []
        for key in missing_keys:
            queue = queues.get(key) or []
            if queue:
                expanded.append(queue.pop(0))
        return sorted(expanded)

    dropoffs = {
        "tasks_missing": _expand_to_originals(key_dropoffs["tasks_missing"]),
        "prs_missing": _expand_to_originals(key_dropoffs["prs_missing"]),
    }
    return {
        "audit": audit,
        "collisions": collisions,
        "dropoffs": dropoffs,
        "total_step2_repositories": int(len(step2_stems)),
    }


# Streaming batch cap for task-metric extraction. Real 1,024-row task
# batches can exceed 1 GiB of patch/test-patch text (generated-code and
# tree-sitter shards), which breaches the RAM cap on batch materialization
# alone; 128-row batches bound the transient decode/copy footprint while
# keeping per-shard checkpoint trimming effective.
_STREAM_BATCH_SIZE = 128
_STEP3_STREAM_COLUMNS = [
    "repo",
    "problem_statement",
    "hints_text",
    "patch",
    "test_patch",
    "created_at",
]
_STEP4_STREAM_COLUMNS = ["repo", "payload_json"]
# Shards whose patch/payload column exceeds this uncompressed size are
# decoded with the bounded page-streaming column reader below: Arrow
# materializes whole row groups, and a handful of shards carry >1 GiB of
# patch text in a single row group, which would spike past the RAM cap no
# matter how small the streaming batch is. Only a few percent of shards trip this.
_GIANT_SHARD_BYTES = 32 * 1048576
_STAGE3_METRIC_COLUMNS = [
    "stage",
    "repo",
    "ps_chars",
    "ps_words",
    "hints_chars",
    "hints_words",
    "files_changed",
    "hunks",
    "lines_added",
    "lines_deleted",
    "created_at_utc",
]


def _empty_stage3_task_metrics() -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "stage": pd.Series([], dtype=object),
            "repo": pd.Series([], dtype=object),
            "ps_chars": pd.Series([], dtype="int64"),
            "ps_words": pd.Series([], dtype="int64"),
            "hints_chars": pd.Series([], dtype="int64"),
            "hints_words": pd.Series([], dtype="int64"),
            "files_changed": pd.Series([], dtype="int64"),
            "hunks": pd.Series([], dtype="int64"),
            "lines_added": pd.Series([], dtype="int64"),
            "lines_deleted": pd.Series([], dtype="int64"),
            "created_at_utc": pd.Series([], dtype="datetime64[ns, UTC]"),
        }
    )
    return frame[_STAGE3_METRIC_COLUMNS]


def _metric_text(value: object) -> str:
    if value is None:
        return ""
    try:
        missing = pd.isna(value)
    except Exception:
        missing = False
    if isinstance(missing, (bool,)) and bool(missing):
        return ""
    return value if isinstance(value, str) else str(value)


def _decode_payload_dict_counted(raw: object) -> tuple[dict, bool]:
    """Decode one ``payload_json`` value, returning ``(payload, malformed)``.

    Dict payloads pass through unchanged and empty/``None`` payloads decode
    to ``{}`` without being flagged; unparseable JSON, JSON that is not an
    object, and non-string/non-dict values are flagged malformed and also
    decode to ``{}`` so callers can emit one summary warning per shard
    instead of warning per row.
    """
    if isinstance(raw, dict):
        return raw, False
    if isinstance(raw, str) and raw.strip():
        try:
            decoded = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return {}, True
        return (decoded, False) if isinstance(decoded, dict) else ({}, True)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}, False
    return {}, True


def _decode_payload_dict(raw: object) -> dict:
    """Decode one ``payload_json`` value to a dict (``{}`` when malformed)."""
    payload, _malformed = _decode_payload_dict_counted(raw)
    return payload


def _parse_created_list(values, count: int) -> list:
    if not values:
        return [pd.NaT] * count
    try:
        return pd.to_datetime(
            pd.Series(list(values)), errors="coerce", utc=True, format="mixed"
        ).tolist()
    except (TypeError, ValueError):
        return pd.to_datetime(pd.Series(list(values)), errors="coerce", utc=True).tolist()


def _compact_row(stage_label, repo_value, problem, hints, patch, created_ts) -> tuple:
    problem_text = _metric_text(problem)
    hints_text = _metric_text(hints)
    patch_text = _metric_text(patch)
    files_changed, hunks, lines_added, lines_deleted = _patch_counts_fast(patch_text)
    return (
        stage_label,
        _metric_text(repo_value),
        len(problem_text),
        len(problem_text.split()),
        len(hints_text),
        len(hints_text.split()),
        files_changed,
        hunks,
        lines_added,
        lines_deleted,
        created_ts,
    )


def _compact_row_from_payload(stage_label, payload, column_repo, fallback_repo, created_ts) -> tuple:
    """Compact metric row for one decoded payload (shared by both readers)."""
    return _compact_row(
        stage_label,
        payload.get("repo") or column_repo or fallback_repo,
        payload.get("problem_statement", ""),
        payload.get("hints_text", ""),
        payload.get("patch", ""),
        created_ts,
    )


def _extract_compact_rows(
    shard_path: Path, stage_label: str, fallback_repo: str, payload_mode: bool | None
) -> list[tuple]:
    """Decode one task shard into compact metric rows (see _compute_stage3...)."""
    shard_path = Path(shard_path)
    parquet_file = pq.ParquetFile(str(shard_path))
    names = parquet_file.schema_arrow.names
    use_payload = ("payload_json" in names) if payload_mode is None else payload_mode
    rows: list[tuple] = []
    if use_payload and "payload_json" in names:
        read_columns = [name for name in _STEP4_STREAM_COLUMNS if name in names]
        malformed_payloads = 0
        for batch in parquet_file.iter_batches(
            batch_size=_STREAM_BATCH_SIZE, columns=read_columns
        ):
            repo_column = batch.column("repo").to_pylist() if "repo" in read_columns else []
            decoded = [
                _decode_payload_dict_counted(raw)
                for raw in batch.column("payload_json").to_pylist()
            ]
            malformed_payloads += sum(1 for _payload, bad in decoded if bad)
            payloads = [payload for payload, _bad in decoded]
            created_values = [payload.get("created_at") for payload in payloads]
            parsed_dates = _parse_created_list(created_values, batch.num_rows)
            for index, payload in enumerate(payloads):
                column_repo = repo_column[index] if index < len(repo_column) else None
                rows.append(
                    _compact_row_from_payload(
                        stage_label,
                        payload,
                        column_repo,
                        fallback_repo,
                        parsed_dates[index] if index < len(parsed_dates) else pd.NaT,
                    )
                )
            del batch, decoded, payloads, repo_column, created_values, parsed_dates
            trim_memory()
            check_ram_budget(context="Stage 3 task metrics")
        if malformed_payloads:
            warnings.warn(
                f"Found {malformed_payloads} malformed payload_json rows in "
                f"{shard_path.name}; treated as empty payloads"
            )
    else:
        # test_patch values are not needed for breadth metrics, and decoding
        # them spikes memory on shards where test patches are GB-scale.
        read_columns = [
            name for name in _STEP3_STREAM_COLUMNS if name in names and name != "test_patch"
        ]
        for batch in parquet_file.iter_batches(
            batch_size=_STREAM_BATCH_SIZE, columns=read_columns
        ):
            data = {name: batch.column(name).to_pylist() for name in read_columns}
            count = batch.num_rows
            repos = data.get("repo") or [fallback_repo] * count
            problems = data.get("problem_statement") or [""] * count
            hints = data.get("hints_text") or [""] * count
            patches = data.get("patch") or [""] * count
            parsed_dates = _parse_created_list(data.get("created_at") or [None] * count, count)
            for index in range(count):
                rows.append(
                    _compact_row(
                        stage_label,
                        repos[index] if index < len(repos) else fallback_repo,
                        problems[index] if index < len(problems) else "",
                        hints[index] if index < len(hints) else "",
                        patches[index] if index < len(patches) else "",
                        parsed_dates[index] if index < len(parsed_dates) else pd.NaT,
                    )
                )
            del batch, data, repos, problems, hints, patches, parsed_dates
            trim_memory()
            check_ram_budget(context="Stage 3 task metrics")
    del parquet_file
    return rows


def _shard_uncompressed_size(shard_path: Path, columns: set[str]) -> tuple[int, list[str]]:
    try:
        parquet_file = pq.ParquetFile(str(shard_path))
    except Exception:
        return (0, [])
    names = parquet_file.schema_arrow.names
    total = 0
    for rg_index in range(parquet_file.metadata.num_row_groups):
        row_group = parquet_file.metadata.row_group(rg_index)
        for col_index, name in enumerate(names):
            if name in columns:
                total += int(row_group.column(col_index).total_uncompressed_size)
    del parquet_file
    return (total, names)


class _ManualColumnError(ValueError):
    """Raised when the bounded column reader cannot decode a column chunk."""


def _read_uvarint(data: bytes, pos: int) -> tuple[int, int]:
    """Decode one unsigned varint at ``pos``; return ``(value, next_pos)``."""
    result = 0
    shift = 0
    while True:
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7


def _zigzag_decode(value: int) -> int:
    """Map an unsigned zigzag-encoded integer back to its signed value."""
    return (value >> 1) ^ -(value & 1)


def _parse_thrift_value(data: bytes, pos: int, type_id: int):
    """Parse one Thrift-compact value of ``type_id`` at ``pos`` in ``data``.

    Returns ``(value, next_pos)``; supports the primitive, binary, list,
    map, and struct compact type ids the Parquet page headers use.
    """
    if type_id == 1:
        return True, pos
    if type_id == 2:
        return False, pos
    if type_id == 3:
        return struct.unpack_from("<b", data, pos)[0], pos + 1
    if type_id in (4, 5, 6):
        raw, pos = _read_uvarint(data, pos)
        return _zigzag_decode(raw), pos
    if type_id == 7:
        return struct.unpack_from("<d", data, pos)[0], pos + 8
    if type_id == 8:
        size, pos = _read_uvarint(data, pos)
        return data[pos : pos + size], pos + size
    if type_id in (9, 10):
        header = data[pos]
        pos += 1
        size = (header >> 4) & 0xF
        elem_type = header & 0xF
        if size == 15:
            size, pos = _read_uvarint(data, pos)
        values = []
        for _ in range(size):
            value, pos = _parse_thrift_value(data, pos, elem_type)
            values.append(value)
        return values, pos
    if type_id == 11:
        size, pos = _read_uvarint(data, pos)
        if size == 0:
            return {}, pos
        key_type = (data[pos] >> 4) & 0xF
        value_type = data[pos] & 0xF
        pos += 1
        values = {}
        for _ in range(size):
            key, pos = _parse_thrift_value(data, pos, key_type)
            value, pos = _parse_thrift_value(data, pos, value_type)
            values[key] = value
        return values, pos
    if type_id == 12:
        return _parse_thrift_struct(data, pos)
    raise _ManualColumnError(f"unsupported thrift compact type {type_id}")


def _parse_thrift_struct(data: bytes, pos: int):
    """Parse a Thrift-compact struct at ``pos`` into ``{field_id: value}``."""
    fields: dict[int, object] = {}
    last_field_id = 0
    while True:
        header = data[pos]
        pos += 1
        if header == 0:
            return fields, pos
        type_id = header & 0xF
        delta = (header >> 4) & 0xF
        if delta == 0:
            raw, pos = _read_uvarint(data, pos)
            field_id = _zigzag_decode(raw)
        else:
            field_id = last_field_id + delta
        fields[field_id], pos = _parse_thrift_value(data, pos, type_id)
        last_field_id = field_id


def _decode_rle_hybrid(data: bytes, bit_width: int, count: int) -> list[int]:
    """Decode a Parquet RLE/bit-packed hybrid run of ``count`` integers."""
    values: list[int] = []
    pos = 0
    mask = (1 << bit_width) - 1 if bit_width else 0
    run_bytes = (bit_width + 7) // 8
    while len(values) < count:
        header, pos = _read_uvarint(data, pos)
        if header & 1 == 0:
            run = header >> 1
            value = int.from_bytes(data[pos : pos + run_bytes], "little") & mask if run_bytes else 0
            pos += run_bytes
            values.extend([value] * run)
        else:
            total = (header >> 1) * 8
            packed_bytes = (total * bit_width + 7) // 8
            chunk = int.from_bytes(data[pos : pos + packed_bytes], "little")
            pos += packed_bytes
            for index in range(total):
                values.append(((chunk >> (index * bit_width)) & mask) if bit_width else 0)
    return values[:count]


class _ZstdInBuffer(ctypes.Structure):
    """``ZSTD_inBuffer`` view over one compressed chunk for streaming decode."""

    _fields_ = [("src", ctypes.c_void_p), ("size", ctypes.c_size_t), ("pos", ctypes.c_size_t)]


class _ZstdOutBuffer(ctypes.Structure):
    """``ZSTD_outBuffer`` view over one reusable decompression chunk."""

    _fields_ = [("dst", ctypes.c_void_p), ("size", ctypes.c_size_t), ("pos", ctypes.c_size_t)]


_libzstd_cache: dict = {}


def _load_libzstd():
    """Load and cache ``libzstd`` via ctypes; ``None`` when unavailable."""
    if "lib" in _libzstd_cache:
        return _libzstd_cache["lib"]
    lib = None
    for candidate in (ctypes.util.find_library("zstd"), "libzstd.so.1", "libzstd.so"):
        if not candidate:
            continue
        try:
            lib = ctypes.CDLL(candidate)
            break
        except OSError:
            continue
    if lib is not None:
        lib.ZSTD_createDCtx.restype = ctypes.c_void_p
        lib.ZSTD_createDCtx.argtypes = []
        lib.ZSTD_freeDCtx.argtypes = [ctypes.c_void_p]
        lib.ZSTD_decompressStream.restype = ctypes.c_size_t
        lib.ZSTD_decompressStream.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_ZstdOutBuffer),
            ctypes.POINTER(_ZstdInBuffer),
        ]
        lib.ZSTD_isError.restype = ctypes.c_uint
        lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
    _libzstd_cache["lib"] = lib
    return lib


def _zstd_decompress_to_file(compressed: bytes, out_file) -> None:
    """Stream-decompress one zstd frame into ``out_file`` in bounded chunks."""
    lib = _load_libzstd()
    if lib is None:
        raise _ManualColumnError("libzstd is not available")
    dctx = lib.ZSTD_createDCtx()
    if not dctx:
        raise _ManualColumnError("failed to create zstd decompression context")
    try:
        source = ctypes.create_string_buffer(compressed, len(compressed))
        inbuf = _ZstdInBuffer(ctypes.cast(source, ctypes.c_void_p), len(compressed), 0)
        out_chunk = ctypes.create_string_buffer(1 << 20)
        while inbuf.pos < inbuf.size:
            outbuf = _ZstdOutBuffer(ctypes.cast(out_chunk, ctypes.c_void_p), 1 << 20, 0)
            result = lib.ZSTD_decompressStream(dctx, ctypes.byref(outbuf), ctypes.byref(inbuf))
            if lib.ZSTD_isError(result):
                raise _ManualColumnError("zstd decompression failed")
            if outbuf.pos:
                out_file.write(out_chunk.raw[: outbuf.pos])
            if result == 0:
                break
    finally:
        lib.ZSTD_freeDCtx(dctx)


def _iter_column_values_bounded(shard_path: Path, column: str):
    """Yield one column's string values row by row with bounded memory.

    Only for giant dictionary-encoded ZSTD/UNCOMPRESSED chunks: the
    dictionary page is stream-decompressed into a temporary spill file
    (never held as one bytes object), each data page is decoded on its own,
    and values are yielded one at a time so callers can discard each string
    before the next is decoded. Raises :class:`_ManualColumnError` for any
    unsupported encoding/compression so callers can fall back to Arrow.
    """
    parquet_file = pq.ParquetFile(str(shard_path))
    names = parquet_file.schema_arrow.names
    if column not in names:
        raise _ManualColumnError(f"column {column!r} not present")
    col_index = names.index(column)
    nullable = parquet_file.schema_arrow.field(column).nullable
    zstd_codec = pa.Codec("zstd") if _load_libzstd() is not None else None
    for rg_index in range(parquet_file.metadata.num_row_groups):
        row_group = parquet_file.metadata.row_group(rg_index)
        chunk = row_group.column(col_index)
        compression = str(chunk.compression).upper()
        if compression not in ("ZSTD", "UNCOMPRESSED"):
            raise _ManualColumnError(f"unsupported compression {compression}")
        dict_offset = chunk.dictionary_page_offset
        start = dict_offset if dict_offset is not None else chunk.data_page_offset
        with open(shard_path, "rb") as handle:
            handle.seek(start)
            compressed = handle.read(int(chunk.total_compressed_size))
        spill = None
        try:
            offsets: list[tuple[int, int]] | None = None
            spill_fd = -1
            pos = 0
            while pos < len(compressed):
                header, header_end = _parse_thrift_struct(compressed, pos)
                header_len = header_end - pos
                page_size = int(header[3])
                page = compressed[pos + header_len : pos + header_len + page_size]
                pos += header_len + page_size
                page_type = int(header[1])
                if page_type == 2:
                    dict_header = header[7]
                    if int(dict_header[2]) != 0:
                        raise _ManualColumnError("dictionary page is not PLAIN encoded")
                    spill = tempfile.TemporaryFile()
                    if compression == "ZSTD":
                        _zstd_decompress_to_file(page, spill)
                    else:
                        spill.write(page)
                    spill.flush()
                    spill_fd = spill.fileno()
                    offsets = []
                    spill_pos = 0
                    for _ in range(int(dict_header[1])):
                        entry_len = struct.unpack("<i", os.pread(spill_fd, 4, spill_pos))[0]
                        offsets.append((spill_pos + 4, entry_len))
                        spill_pos += 4 + entry_len
                    del page
                    continue
                if page_type != 0 or 5 not in header:
                    raise _ManualColumnError(f"unsupported page type {page_type}")
                data_header = header[5]
                num_values = int(data_header[1])
                encoding = int(data_header[2])
                if compression == "ZSTD":
                    if zstd_codec is None:
                        raise _ManualColumnError("zstd codec unavailable")
                    raw = bytes(zstd_codec.decompress(page, decompressed_size=int(header[2])))
                else:
                    raw = page
                del page
                if nullable:
                    enc_len = struct.unpack_from("<i", raw, 0)[0]
                    levels = _decode_rle_hybrid(raw[4 : 4 + enc_len], 1, num_values)
                    rest = raw[4 + enc_len :]
                else:
                    levels = [1] * num_values
                    rest = raw
                num_defined = sum(1 for level in levels if level > 0)
                if encoding == 8:
                    if offsets is None or spill_fd < 0:
                        raise _ManualColumnError("dictionary-encoded page without dictionary")
                    bit_width = rest[0]
                    indices = iter(_decode_rle_hybrid(rest[1:], bit_width, num_defined))
                    for level in levels:
                        if level == 0:
                            yield None
                        else:
                            entry_offset, entry_len = offsets[next(indices)]
                            yield os.pread(spill_fd, entry_len, entry_offset).decode("utf-8")
                elif encoding == 0:
                    cursor = 0
                    for level in levels:
                        if level == 0:
                            yield None
                        else:
                            entry_len = struct.unpack_from("<i", rest, cursor)[0]
                            cursor += 4
                            yield rest[cursor : cursor + entry_len].decode("utf-8")
                            cursor += entry_len
                else:
                    raise _ManualColumnError(f"unsupported data encoding {encoding}")
                del raw, rest
        finally:
            if spill is not None:
                spill.close()
    del parquet_file


def _extract_compact_rows_bounded(
    shard_path: Path, stage_label: str, fallback_repo: str, payload_mode: bool
) -> list[tuple]:
    """Compact rows for one giant shard: bounded giant column, Arrow for the rest."""
    shard_path = Path(shard_path)
    parquet_file = pq.ParquetFile(str(shard_path))
    names = parquet_file.schema_arrow.names
    manual_column = "payload_json" if payload_mode else "patch"
    if manual_column not in names:
        raise _ManualColumnError(f"column {manual_column!r} not present")
    num_rows = int(parquet_file.metadata.num_rows)
    other_columns = (
        ["repo"]
        if payload_mode
        else [name for name in ("repo", "problem_statement", "hints_text", "created_at") if name in names]
    )
    other_data: dict[str, list] = {}
    for other_column in other_columns:
        table = parquet_file.read(columns=[other_column])
        other_data[other_column] = table.column(other_column).to_pylist()
        del table
        release_buffers()
    del parquet_file
    repos_other = other_data.get("repo") or []
    rows: list[tuple] = []
    if payload_mode:
        created_raw: list[object] = []
        malformed_payloads = 0
        for idx, payload_text in enumerate(_iter_column_values_bounded(shard_path, manual_column)):
            payload, malformed = _decode_payload_dict_counted(payload_text or "")
            malformed_payloads += int(malformed)
            column_repo = repos_other[idx] if idx < len(repos_other) else None
            created_raw.append(payload.get("created_at"))
            rows.append(
                _compact_row_from_payload(
                    stage_label,
                    payload,
                    column_repo,
                    fallback_repo,
                    pd.NaT,
                )
            )
            del payload, payload_text
            if idx % 256 == 255:
                trim_memory()
                check_ram_budget(context="Stage 3 task metrics")
        if malformed_payloads:
            warnings.warn(
                f"Found {malformed_payloads} malformed payload_json rows in "
                f"{shard_path.name}; treated as empty payloads"
            )
        created_ts = _parse_created_list(created_raw, len(rows))
        rows = [row[:-1] + (created_ts[i],) for i, row in enumerate(rows)]
    else:
        problems = other_data.get("problem_statement") or [""] * num_rows
        hints = other_data.get("hints_text") or [""] * num_rows
        created_ts = _parse_created_list(other_data.get("created_at") or [None] * num_rows, num_rows)
        for idx, patch_text in enumerate(_iter_column_values_bounded(shard_path, manual_column)):
            rows.append(
                _compact_row(
                    stage_label,
                    repos_other[idx] if idx < len(repos_other) else fallback_repo,
                    problems[idx] if idx < len(problems) else "",
                    hints[idx] if idx < len(hints) else "",
                    patch_text or "",
                    created_ts[idx] if idx < len(created_ts) else pd.NaT,
                )
            )
            del patch_text
            if idx % 256 == 255:
                trim_memory()
                check_ram_budget(context="Stage 3 task metrics")
    if len(rows) != num_rows:
        raise _ManualColumnError("bounded reader row count mismatch")
    return rows


def _compute_stage3_task_metrics(
    data_dir: Path, max_ram_mb: int | None = None
) -> pd.DataFrame:
    """Stream raw and deduplicated tasks into compact per-row numeric metrics.

    Only the columns needed for the metrics are read, in small streaming
    batches capped by ``_STREAM_BATCH_SIZE``; raw text and batch objects
    are discarded immediately after the compact numbers are extracted.
    Memory is trimmed periodically and the RAM budget re-checked at every
    shard boundary so peak RSS stays bounded on multi-gigabyte task
    corpora that must never be loaded whole. The rare shards whose
    patch/payload column exceeds ``_GIANT_SHARD_BYTES`` uncompressed are
    decoded with the bounded page-streaming column reader because Arrow
    materializes whole row groups regardless of streaming batch size.
    """
    data_dir = Path(data_dir)
    cap = configure_memory_cap(max_ram_mb)
    # Numeric/timestamp accumulation in C arrays: retaining millions of
    # Python int/Timestamp objects in lists would itself grow the live heap
    # by hundreds of MB over a full-corpus stream.
    gathered_stage: list[str] = []
    gathered_repo: list[str] = []
    numeric_columns = _STAGE3_METRIC_COLUMNS[2:-1]
    gathered_numeric: dict[str, object] = {name: _c_array("q") for name in numeric_columns}
    gathered_created_ns = _c_array("q")
    _INAT = -9223372036854775808
    repo_cache: dict[str, str] = {}
    shard_counter = 0

    def checkpoint() -> None:
        nonlocal shard_counter
        shard_counter += 1
        _stream_budget_checkpoint(shard_counter, cap, "Stage 3 task metrics")

    def extend_gathered(rows) -> None:
        for row in rows:
            gathered_stage.append(row[0])
            repo_value = row[1]
            gathered_repo.append(repo_cache.setdefault(repo_value, repo_value))
            for offset, column in enumerate(numeric_columns, start=2):
                gathered_numeric[column].append(int(row[offset]))
            stamp = row[-1]
            gathered_created_ns.append(_INAT if pd.isna(stamp) else int(pd.Timestamp(stamp).value))

    def append_rows(stage_label, repos, problems, hints, patches, created_values) -> None:
        count = len(repos)
        if count == 0:
            return
        parsed_dates = _parse_created_list(created_values, count)
        rows = [
            _compact_row(
                stage_label,
                repos[index],
                problems[index] if index < len(problems) else "",
                hints[index] if index < len(hints) else "",
                patches[index] if index < len(patches) else "",
                parsed_dates[index] if index < len(parsed_dates) else pd.NaT,
            )
            for index in range(count)
        ]
        extend_gathered(rows)
        del rows

    def extract_shard_rows(shard, stage_label, fallback_repo, payload_mode, manual_column):
        total_bytes, _names = _shard_uncompressed_size(shard, {manual_column})
        if total_bytes > _GIANT_SHARD_BYTES:
            try:
                return _extract_compact_rows_bounded(
                    shard, stage_label, fallback_repo, payload_mode
                )
            except Exception as exc:
                warnings.warn(
                    "Bounded reader failed on a large shard; retrying with the "
                    f"standard reader: {exc!r}"
                )
        return _extract_compact_rows(shard, stage_label, fallback_repo, payload_mode)

    raw_tasks_dir = data_dir / "step3_output" / "tasks"
    if not raw_tasks_dir.is_dir():
        warnings.warn("Raw task data not found; continuing with available stages only")
    else:
        for shard in sorted(raw_tasks_dir.glob("*.parquet")):
            fallback_repo = normalize_repo_stem(shard.name).replace("__", "/")
            shard_rows = extract_shard_rows(shard, "raw", fallback_repo, False, "patch")
            extend_gathered(shard_rows)
            del shard_rows
            release_buffers()
            checkpoint()
        for shard in sorted(raw_tasks_dir.glob("*.jsonl")):
            records = _read_jsonl_records(shard)
            fallback_repo = normalize_repo_stem(shard.name).replace("__", "/")
            for start in range(0, len(records), _STREAM_BATCH_SIZE):
                chunk = records[start : start + _STREAM_BATCH_SIZE]
                append_rows(
                    "raw",
                    [record.get("repo", fallback_repo) for record in chunk],
                    [record.get("problem_statement", "") for record in chunk],
                    [record.get("hints_text", "") for record in chunk],
                    [record.get("patch", "") for record in chunk],
                    [record.get("created_at") for record in chunk],
                )
            del records
            checkpoint()

    dedup_tasks_dir = data_dir / "step4_output" / "tasks"
    if not dedup_tasks_dir.is_dir():
        warnings.warn("Deduplicated task data not found; continuing with available stages only")
    else:
        for shard in sorted(dedup_tasks_dir.rglob("part-*.parquet")):
            relative = shard.relative_to(data_dir / "step4_output")
            owner_repo = "/".join(relative.parts[1:-1])
            fallback_repo = owner_repo or normalize_repo_stem(shard.name).replace("__", "/")
            payload_mode = "payload_json" in pq.read_schema(str(shard)).names
            manual_column = "payload_json" if payload_mode else "patch"
            shard_rows = extract_shard_rows(
                shard, "deduplicated", fallback_repo, payload_mode, manual_column
            )
            extend_gathered(shard_rows)
            del shard_rows
            release_buffers()
            checkpoint()

    if not gathered_stage:
        return _empty_stage3_task_metrics()
    frame_data: dict = {"stage": gathered_stage, "repo": gathered_repo}
    for column in numeric_columns:
        frame_data[column] = pd.array(gathered_numeric[column], dtype="int64")
    frame_data["created_at_utc"] = pd.to_datetime(
        pd.array(gathered_created_ns, dtype="int64"), errors="coerce", utc=True
    )
    return pd.DataFrame(frame_data, columns=_STAGE3_METRIC_COLUMNS)


def load_or_compute_stage3_task_metrics(
    data_dir: Path,
    cache_dir: Path | None = None,
    force: bool = False,
    max_ram_mb: int | None = None,
) -> pd.DataFrame:
    """Load compact Stage 3/4 task metrics from cache or stream them from disk.

    The cached frame (``stage3_task_metrics.parquet``) holds only numeric
    and timestamp columns, so the multi-gigabyte raw task corpora are never
    held in memory. Missing task directories warn and return an empty typed
    frame so partial data checkouts still work.
    """
    data_dir = Path(data_dir)

    def _compute() -> pd.DataFrame:
        return _compute_stage3_task_metrics(data_dir, max_ram_mb=max_ram_mb)

    if cache_dir is None:
        return _compute()
    return load_or_compute_stage(
        Path(cache_dir) / "stage3_task_metrics.parquet", force=force, compute_fn=_compute
    )


# ---------------------------------------------------------------------------
# Stage 4 & 5: RAM-safe full-corpus streaming over the compact pair shards and
# the mined/filtered stage outputs, with JSON result caches.
# ---------------------------------------------------------------------------

_STEP5_PAIR_INDEX_COLUMNS = [
    "query_idx",
    "pos_id_idx",
    "pos_code_idx",
    "neg_pool_idx",
    "repo_idx",
    "commit_idx",
    "inst_idx",
]
_STEP67_AUDIT_COLUMNS = [
    "repo",
    "query",
    "positive_id",
    "positive_code",
    "positive_code_score",
    "positive_code_rank",
    "negative_ids",
    "negative_codes",
    "negative_code_scores",
    "negative_code_rank",
    "negative_scores",
    "negative_ranks",
]


def load_or_compute_json_stage(
    cache_path: Path,
    force: bool = False,
    compute_fn: Callable[[], dict] | None = None,
) -> dict:
    """Read a JSON cache or compute it once via ``compute_fn`` and persist it.

    Mirrors :func:`load_or_compute_stage` for JSON payloads: a corrupt or
    non-object cache file is warned about (``UserWarning``) and recomputed
    rather than raising, and writes are atomic (temp file + rename).
    """
    cache_path = Path(cache_path)
    if cache_path.exists() and not force:
        try:
            with open(cache_path, encoding="utf-8") as handle:
                payload = json.load(handle)
            if not isinstance(payload, dict):
                raise ValueError(f"expected a JSON object, got {type(payload).__name__}")
            return payload
        except Exception as exc:
            warnings.warn(f"Corrupt JSON cache at {cache_path}; recomputing ({exc})")
    payload = compute_fn() if compute_fn is not None else {}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(cache_path.name + f".tmp_{os.getpid()}")
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True)
        os.replace(tmp_path, cache_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return payload


def _jsonable(value):
    """Recursively convert numpy scalars so payloads survive ``json.dump``."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, np.floating):
        return value.item()
    return value


def _stage_shard_paths(stage_dir: Path, suffix: str) -> list[Path]:
    """Canonical Parquet shards under ``stage_dir`` ending in ``suffix``.

    Mirrors the enumeration rules of :func:`scan_stage_shards`: non-parquet
    files are ignored and Drive upload duplicates (``name (N).parquet``) are
    never summed onto a canonical shard — one duplicate is used only when the
    canonical shard is missing.
    """
    stage_dir = Path(stage_dir)
    if not stage_dir.is_dir():
        return []
    grouped: dict[str, list[Path]] = {}
    for path in sorted(stage_dir.iterdir()):
        if not path.is_file() or path.suffix != ".parquet":
            continue
        stem = path.stem
        dup_match = _DRIVE_DUP_RE.search(stem)
        base_stem = stem[: dup_match.start()] if dup_match else stem
        if not base_stem.endswith(suffix) or len(base_stem) <= len(suffix):
            continue
        grouped.setdefault(base_stem, []).append(path)
    shards: list[Path] = []
    for base_stem in sorted(grouped):
        candidates = grouped[base_stem]
        canonical = [p for p in candidates if not _DRIVE_DUP_RE.search(p.stem)]
        shards.append(canonical[0] if canonical else candidates[0])
    return shards


def _int64_numpy(column, fill: int = -1) -> np.ndarray:
    """Nullable integer Arrow column as int64 numpy with nulls mapped to ``fill``."""
    filled = pc.fill_null(pc.cast(column, pa.int64()), fill)
    data = filled.to_numpy(zero_copy_only=False)
    return np.asarray(data, dtype=np.int64)


def _split_list_column(list_col, sentinel: int) -> list[np.ndarray]:
    """Per-row int64 index slices from a ``list<int32>`` column.

    Null list rows yield empty slices; null elements are mapped to
    ``sentinel`` (callers size their lookup table so ``sentinel`` reads as a
    neutral entry), as are any out-of-range indices.
    """
    parts: list[np.ndarray] = []
    chunks = list_col.chunks if isinstance(list_col, pa.ChunkedArray) else [list_col]
    for chunk in chunks:
        if len(chunk) == 0:
            continue
        offsets = np.asarray(chunk.offsets, dtype=np.int64)
        values = chunk.values
        if pa.types.is_integer(values.type):
            if values.null_count:
                values = pc.fill_null(values, sentinel)
            arr = np.asarray(values.to_numpy(zero_copy_only=False), dtype=np.int64)
            arr = np.minimum(np.where(arr < 0, sentinel, arr), sentinel)
        else:
            arr = np.zeros(0, dtype=np.int64)
        for row in range(len(chunk)):
            parts.append(arr[offsets[row] : offsets[row + 1]])
    return parts


def _update_counter_from_array(counter: Counter, values, weight: int = 1) -> None:
    """Add an exact value histogram of ``values`` (optionally weighted) to ``counter``."""
    values = np.asarray(values)
    if values.size == 0:
        return
    unique_vals, counts = np.unique(values, return_counts=True)
    for value, count in zip(unique_vals.tolist(), counts.tolist()):
        counter[int(value)] += int(count) * weight


def _compact_row_group_classes(pf: pq.ParquetFile) -> list[tuple[int, int | None, int | None]]:
    """Per-row-group ``(rg, kind_min, kind_max)`` classes of a compact shard."""
    kind_col_idx = pf.schema_arrow.get_field_index("kind")
    return [
        (rg, *_kind_bounds(pf, rg, kind_col_idx))
        for rg in range(pf.metadata.num_row_groups)
    ]


def _count_compact_kind_rows(pf: pq.ParquetFile, classes, kind: int) -> int:
    """Number of ``kind`` rows across a compact shard's row groups."""
    total = 0
    for rg, kmin, kmax in classes:
        if kmin is None:
            continue
        if kmin == kind and kmax == kind:
            total += pf.metadata.row_group(rg).num_rows
        elif kmin <= kind <= kmax:
            tbl = pf.read_row_group(rg, columns=["kind"])
            mask = pc.equal(tbl["kind"], pa.scalar(kind, type=tbl["kind"].type))
            total += int(pc.sum(pc.cast(mask, pa.int64())).as_py() or 0)
    return total


def _read_compact_kind_columns(
    pf: pq.ParquetFile, classes, kind: int, columns: list[str]
) -> dict[str, np.ndarray]:
    """Concatenated int64 columns of all ``kind`` rows across a compact shard."""
    collected: dict[str, list[np.ndarray]] = {name: [] for name in columns}
    for rg, kmin, kmax in classes:
        if kmin is None or not (kmin <= kind <= kmax):
            continue
        if kmin == kind and kmax == kind:
            tbl = pf.read_row_group(rg, columns=columns)
        else:
            tbl = pf.read_row_group(rg, columns=["kind", *columns])
            mask = pc.equal(tbl["kind"], pa.scalar(kind, type=tbl["kind"].type))
            tbl = tbl.filter(mask).select(columns)
        if tbl.num_rows == 0:
            continue
        for name in columns:
            collected[name].append(_int64_numpy(tbl[name]))
        del tbl
    return {
        name: np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int64)
        for name, chunks in collected.items()
    }


def _iter_compact_strings(pf: pq.ParquetFile, classes):
    """Yield per-row-group ``str_val`` arrays of the ``kind == 0`` rows, in order."""
    for rg, kmin, kmax in classes:
        if kmin is None or not (kmin <= 0 <= kmax):
            continue
        if kmin == 0 and kmax == 0:
            tbl = pf.read_row_group(rg, columns=["str_val"])
        else:
            tbl = pf.read_row_group(rg, columns=["kind", "str_val"])
            mask = pc.equal(tbl["kind"], pa.scalar(0, type=tbl["kind"].type))
            tbl = tbl.filter(mask).select(["str_val"])
        if tbl.num_rows:
            yield tbl["str_val"]
        del tbl


def _norm_digest_int(text: str) -> int:
    """63-bit digest of the whitespace-collapsed text (near-duplicate key).

    Truncated to 63 bits so digest keys stay representable as signed int64
    numpy values; collisions remain astronomically unlikely at corpus scale.
    """
    collapsed = " ".join(text.split()).encode("utf-8")
    digest = hashlib.blake2b(collapsed, digest_size=8).digest()
    return int.from_bytes(digest, "big") & 0x7FFFFFFFFFFFFFFF


def _accumulate_stage4_rows(cols: dict[str, list], acc: dict, per_instance_sets: dict) -> None:
    """Fold decoded pair rows (column lists) into the Stage 4 accumulators."""
    rows = len(next(iter(cols.values()))) if cols else 0
    pos_ids = cols.get("positive_id")
    pos_codes = cols.get("positive_code")
    neg_ids = cols.get("negative_ids")
    neg_codes = cols.get("negative_codes")
    repos = cols.get("repo")
    instances = cols.get("instance_id")
    for i in range(rows):
        neg = neg_ids[i] if neg_ids is not None and i < len(neg_ids) else None
        if isinstance(neg, (list, tuple, np.ndarray)):
            acc["pool_size"][len(neg)] += 1
        else:
            acc["pool_size"][0] += 1
        pos_code = pos_codes[i] if pos_codes is not None and i < len(pos_codes) else None
        if isinstance(pos_code, str):
            acc["pos_code_len"][len(pos_code)] += 1
        codes = neg_codes[i] if neg_codes is not None and i < len(neg_codes) else None
        if isinstance(codes, (list, tuple, np.ndarray)):
            for code in codes:
                if isinstance(code, str):
                    acc["neg_code_len"][len(code)] += 1
        pos_id = pos_ids[i] if pos_ids is not None and i < len(pos_ids) else None
        if isinstance(pos_id, str):
            key = (
                repos[i] if repos is not None and i < len(repos) else None,
                instances[i] if instances is not None and i < len(instances) else None,
            )
            per_instance_sets.setdefault(key, set()).add(pos_id)
    acc["pairs"] += rows


def _accumulate_stage4_compact(pf: pq.ParquetFile, acc: dict) -> bool:
    """Fold one compact Step 5 shard into the Stage 4 accumulators.

    Reads ``kind = 0`` strings once to build a string-length table,
    accumulates ``kind = 1`` pool lengths and per-element code-length
    histograms weighted by each pool's pair refcount, and streams the
    ``kind = 2`` pair rows — negative codes are never decoded to strings.
    Returns ``False`` when the shard's layout defeats the fast path so the
    caller can fall back to a full decode.
    """
    classes = _compact_row_group_classes(pf)
    length_chunks: list[np.ndarray] = []
    for str_col in _iter_compact_strings(pf, classes):
        lengths = pc.utf8_length(str_col)
        length_chunks.append(
            np.asarray(pc.fill_null(pc.cast(lengths, pa.int64()), 0), dtype=np.int64)
        )
        del str_col
    lengths = np.concatenate(length_chunks) if length_chunks else np.zeros(0, dtype=np.int64)
    del length_chunks
    lengths_padded = np.append(lengths, np.int64(0))  # sentinel slot reads as length 0
    sentinel = len(lengths)

    shard_acc: dict = {
        "pool_size": Counter(),
        "pos_code_len": Counter(),
        "neg_code_len": Counter(),
        "funcs_per_instance": Counter(),
        "pairs": 0,
    }
    pairs = _read_compact_kind_columns(pf, classes, 2, _STEP5_PAIR_INDEX_COLUMNS)
    n_pairs = int(len(pairs["query_idx"]))
    shard_acc["pairs"] += n_pairs

    pos_code_idx = pairs["pos_code_idx"]
    valid_pos = (pos_code_idx >= 0) & (pos_code_idx < sentinel)
    if ((pos_code_idx >= 0).sum() and len(lengths) == 0) or (
        (pos_code_idx >= 0).sum() != int(valid_pos.sum())
    ):
        return False
    _update_counter_from_array(shard_acc["pos_code_len"], lengths_padded[pos_code_idx[valid_pos]])

    groupable = (
        (pairs["pos_id_idx"] >= 0)
        & (pairs["repo_idx"] >= 0)
        & (pairs["inst_idx"] >= 0)
        & (pairs["pos_id_idx"] < sentinel)
    )
    if groupable.any():
        triples = np.stack(
            [
                pairs["repo_idx"][groupable],
                pairs["inst_idx"][groupable],
                pairs["pos_id_idx"][groupable],
            ],
            axis=1,
        )
        unique_triples = np.unique(triples, axis=0)
        _unique_pairs, per_instance_counts = np.unique(
            unique_triples[:, :2], axis=0, return_counts=True
        )
        _update_counter_from_array(shard_acc["funcs_per_instance"], per_instance_counts)
        del triples, unique_triples, _unique_pairs, per_instance_counts

    neg_pool_idx = pairs["neg_pool_idx"]
    valid_pool_mask = neg_pool_idx >= 0
    n_pools = _count_compact_kind_rows(pf, classes, 1)
    if valid_pool_mask.any() and int(neg_pool_idx[valid_pool_mask].max()) >= max(n_pools, 1):
        return False
    if valid_pool_mask.any():
        refcount = np.bincount(neg_pool_idx[valid_pool_mask], minlength=n_pools)
    else:
        refcount = np.zeros(max(n_pools, 0), dtype=np.int64)
    shard_acc["pool_size"][0] += int((~valid_pool_mask).sum())  # pairs without negatives

    pool_ordinal = 0
    for rg, kmin, kmax in classes:
        if kmin is None or not (kmin <= 1 <= kmax):
            continue
        if kmin == 1 and kmax == 1:
            tbl = pf.read_row_group(rg, columns=["neg_id_idxs", "neg_code_idxs"])
        else:
            wide = pf.read_row_group(
                rg, columns=["kind", "neg_id_idxs", "neg_code_idxs"]
            )
            mask = pc.equal(wide["kind"], pa.scalar(1, type=wide["kind"].type))
            tbl = wide.filter(mask).select(["neg_id_idxs", "neg_code_idxs"])
        if tbl.num_rows == 0:
            continue
        id_parts = _split_list_column(tbl["neg_id_idxs"], sentinel)
        code_parts = _split_list_column(tbl["neg_code_idxs"], sentinel)
        for row in range(len(id_parts)):
            weight = int(refcount[pool_ordinal]) if pool_ordinal < len(refcount) else 0
            if weight > 0:
                shard_acc["pool_size"][len(id_parts[row])] += weight
                if len(code_parts[row]):
                    _update_counter_from_array(
                        shard_acc["neg_code_len"],
                        lengths_padded[code_parts[row]],
                        weight=weight,
                    )
            pool_ordinal += 1
        del tbl, id_parts, code_parts
    acc["pairs"] += shard_acc["pairs"]
    for key in ("pool_size", "pos_code_len", "neg_code_len", "funcs_per_instance"):
        acc[key].update(shard_acc[key])
    return True


def _accumulate_stage4_plain(pf: pq.ParquetFile, acc: dict, cap: int, warned: dict) -> None:
    """Stream a plain (non-compact) pair shard into the Stage 4 accumulators."""
    wanted = ["positive_id", "positive_code", "negative_ids", "negative_codes", "repo", "instance_id"]
    present = [name for name in wanted if name in pf.schema_arrow.names]
    missing = [name for name in ("positive_id", "negative_ids") if name not in present]
    if missing and not warned["missing_columns"]:
        warnings.warn(
            "Pair shards are missing columns (" + ", ".join(missing) + "); "
            "pool statistics cover the available fields only"
        )
        warned["missing_columns"] = True
    per_instance_sets: dict = {}
    for batch in pf.iter_batches(batch_size=128, columns=present):
        cols = {name: batch.column(name).to_pylist() for name in present}
        _accumulate_stage4_rows(cols, acc, per_instance_sets)
        del cols
        release_buffers()
        check_ram_budget(cap, context="stage 4 pool stats")
    for ids in per_instance_sets.values():
        acc["funcs_per_instance"][len(ids)] += 1
    per_instance_sets.clear()


def _compute_stage4_pool_stats(data_dir: Path, max_ram_mb: int | None = None, cache_dir: Path | None = None) -> dict:
    """Stream every Step 5 shard into exact Stage 4 pool statistics."""
    data_dir = Path(data_dir)
    cap = configure_memory_cap(max_ram_mb)
    acc: dict = {
        "pool_size": Counter(),
        "pos_code_len": Counter(),
        "neg_code_len": Counter(),
        "funcs_per_instance": Counter(),
        "pairs": 0,
    }
    shards = _stage_shard_paths(data_dir / "step5_output", "-pairs")
    if not shards:
        warnings.warn(f"No pair shards under {data_dir / 'step5_output'}; returning empty pool statistics")
    warned = {"missing_columns": False}
    for shard_index, shard in enumerate(shards):
        try:
            pf = pq.ParquetFile(str(shard))
        except Exception as exc:
            warnings.warn(f"Skipping unreadable shard {shard.name}: {exc}")
            continue
        handled = False
        if _is_compact_schema(pf.schema_arrow):
            try:
                handled = _accumulate_stage4_compact(pf, acc)
            except pa.ArrowException as exc:
                warnings.warn(f"Compact fast path failed on {shard.name}; falling back ({exc})")
                handled = False
        if not handled:
            if not _is_compact_schema(pf.schema_arrow):
                _accumulate_stage4_plain(pf, acc, cap, warned)
            elif step5_codec is not None:
                for batch in step5_codec.iter_pairs_batches(str(shard), batch_size=64):
                    cols = {
                        name: batch.column(name).to_pylist()
                        for name in batch.schema.names
                    }
                    _accumulate_stage4_rows(cols, acc, {})
                    del cols
                    release_buffers()
                    check_ram_budget(cap, context="stage 4 pool stats")
            else:
                warnings.warn(
                    f"Skipping shard {shard.name}: compact layout not fast-path "
                    "compatible and no step5 codec available"
                )
        del pf
        release_buffers()
        _stream_budget_checkpoint(shard_index + 1, cap, "stage 4 pool stats")

    zero_task_repos_pct = None
    zero_pair_repos_pct = None
    try:
        funnel_df, _summary = build_stage1_repo_funnel(
            data_dir, cache_dir=cache_dir, force=False, max_ram_mb=cap
        )
        funnel = funnel_df
        if "in_step5" in funnel.columns:
            funnel = funnel[funnel["in_step5"].astype(bool)]
        if len(funnel):
            if "step5_distinct_instances" in funnel.columns:
                instances = pd.to_numeric(
                    funnel["step5_distinct_instances"], errors="coerce"
                ).fillna(0)
                zero_task_repos_pct = float(100.0 * (instances == 0).mean())
            if "step6_pairs" in funnel.columns:
                expanded = pd.to_numeric(funnel["step6_pairs"], errors="coerce").fillna(0)
                zero_pair_repos_pct = float(100.0 * (expanded == 0).mean())
    except FileNotFoundError:
        pass

    return _jsonable(
        {
            "repos_scanned": len(shards),
            "pairs_scanned": acc["pairs"],
            "modified_functions_per_instance": summarize_counter(
                acc["funcs_per_instance"], name="modified_functions_per_instance"
            ),
            "pool_size": summarize_counter(acc["pool_size"], name="pool_size"),
            "code_lengths": {
                "positive": summarize_counter(acc["pos_code_len"], name="positive_code_chars"),
                "negative": summarize_counter(acc["neg_code_len"], name="negative_code_chars"),
            },
            "zero_task_repos_pct": zero_task_repos_pct,
            "zero_pair_repos_pct": zero_pair_repos_pct,
        }
    )


def load_or_compute_stage4_pool_stats(
    data_dir: Path,
    cache_dir: Path | None = None,
    force: bool = False,
    max_ram_mb: int | None = None,
) -> dict:
    """Stage 4 function-pool statistics, cached as ``stage4_pool_stats.json``.

    Streams every Step 5 shard (compact layout via the kind row-group fast
    path, plain shards in small batches) so multi-gigabyte pair corpora are
    never loaded whole; the RSS is checked against the RAM cap at every shard
    boundary. Drop-off percentages reuse the cached repository funnel when
    available.
    """
    data_dir = Path(data_dir)

    def _compute() -> dict:
        return _compute_stage4_pool_stats(data_dir, max_ram_mb=max_ram_mb, cache_dir=cache_dir)

    if cache_dir is None:
        return _compute()
    return load_or_compute_json_stage(
        Path(cache_dir) / "stage4_pool_stats.json", force=force, compute_fn=_compute
    )


def _single_arrow_array(column):
    """Coerce a column/ChunkedArray into one contiguous Array."""
    if isinstance(column, pa.ChunkedArray):
        if column.num_chunks == 0:
            return pa.array([], type=column.type)
        if column.num_chunks == 1:
            return column.chunk(0)
        return column.combine_chunks()
    return column


def _filled_float64(column) -> np.ndarray:
    """Nullable numeric column as float64 numpy with nulls mapped to NaN."""
    arr = _single_arrow_array(column)
    if len(arr) == 0:
        return np.zeros(0, dtype=np.float64)
    filled = pc.fill_null(pc.cast(arr, pa.float64()), np.float64(np.nan))
    return np.asarray(filled, dtype=np.float64)


def _list_offsets_and_child(column):
    """``(offsets int64[n+1], values Array)`` of a list column, null-safe."""
    arr = _single_arrow_array(column)
    if len(arr) == 0:
        return np.zeros(1, dtype=np.int64), arr.values.slice(0, 0)
    offsets = arr.offsets
    if offsets.null_count:
        lengths = np.asarray(pc.fill_null(pc.list_value_length(arr), 0), dtype=np.int64)
        rebuilt = np.zeros(len(arr) + 1, dtype=np.int64)
        np.cumsum(lengths, out=rebuilt[1:])
        return rebuilt, arr.values
    return np.asarray(offsets, dtype=np.int64), arr.values


def _float64_list_child(column) -> np.ndarray:
    """Float64 numpy values of a list column's element segment (nulls to NaN)."""
    offsets, child = _list_offsets_and_child(column)
    start, end = int(offsets[0]), int(offsets[-1])
    if end <= start:
        return np.zeros(0, dtype=np.float64)
    seg = child.slice(start, end - start)
    return _filled_float64(seg)


def _list_membership_hits(list_column, values_column, n_rows: int) -> np.ndarray:
    """Per-row "some list element equals the row's own value" flags.

    Dictionary-encodes the concatenated row values and list elements so the
    element-level comparison runs on integer codes; null row values never
    match, mirroring the decoded per-row ``value in list`` semantics.
    """
    hits = np.zeros(n_rows, dtype=bool)
    if values_column is None or n_rows == 0:
        return hits
    offsets, child = _list_offsets_and_child(list_column)
    lengths = np.diff(offsets)
    n_elems = int(lengths.sum())
    if n_elems == 0:
        return hits
    values_arr = _single_arrow_array(values_column)
    start, end = int(offsets[0]), int(offsets[-1])
    seg = child.slice(start, end - start)
    if seg.type != values_arr.type:
        seg = pc.cast(seg, values_arr.type)
    encoded = pc.dictionary_encode(pa.concat_arrays([values_arr, seg]))
    codes = np.asarray(pc.fill_null(encoded.indices, -1), dtype=np.int64)
    pos_codes = codes[: len(values_arr)]
    elem_codes = codes[len(values_arr) :]
    row_of_elem = np.repeat(np.arange(n_rows, dtype=np.int64), lengths)
    pos_valid = ~np.asarray(
        values_arr.is_null().to_numpy(zero_copy_only=False), dtype=bool
    )
    elem_hit = (elem_codes == pos_codes[row_of_elem]) & pos_valid[row_of_elem]
    if elem_hit.any():
        hits[np.bincount(row_of_elem[elem_hit], minlength=n_rows) > 0] = True
    return hits


def _pool_element_arrays(pf: pq.ParquetFile, classes, sentinel: int):
    """Flattened int32 negative id/code elements with per-pool offsets.

    Returns ``(id_values, id_offsets, code_values, code_offsets)`` where the
    offsets arrays have ``n_pools + 1`` entries into the flattened values.
    """
    sentinel_fill = min(sentinel, np.iinfo(np.int32).max)

    def _flatten(columns):
        arrays: list[np.ndarray] = []
        offset_lists: list[np.ndarray] = []
        base = 0
        for column in columns:
            arr = _single_arrow_array(column)
            offsets, child = _list_offsets_and_child(arr)
            start, end = int(offsets[0]), int(offsets[-1])
            seg = child.slice(start, end - start) if end > start else child.slice(0, 0)
            values = np.asarray(pc.fill_null(seg, np.int32(sentinel_fill)), dtype=np.int32)
            arrays.append(values)
            offset_lists.append(offsets - start + base)
            base += len(values)
        if not arrays:
            return np.zeros(0, dtype=np.int32), np.zeros(1, dtype=np.int64)
        flat = (
            np.concatenate(arrays)
            if len(arrays) > 1
            else arrays[0]
        )
        all_offsets = np.concatenate(
            [np.zeros(1, dtype=np.int64)] + [off[1:] for off in offset_lists]
        )
        return flat, all_offsets

    id_columns, code_columns = [], []
    for rg, kmin, kmax in classes:
        if kmin is None or not (kmin <= 1 <= kmax):
            continue
        if kmin == 1 and kmax == 1:
            tbl = pf.read_row_group(rg, columns=["neg_id_idxs", "neg_code_idxs"])
        else:
            wide = pf.read_row_group(rg, columns=["kind", "neg_id_idxs", "neg_code_idxs"])
            mask = pc.equal(wide["kind"], pa.scalar(1, type=wide["kind"].type))
            tbl = wide.filter(mask).select(["neg_id_idxs", "neg_code_idxs"])
        if tbl.num_rows:
            id_columns.append(tbl["neg_id_idxs"])
            code_columns.append(tbl["neg_code_idxs"])
        del tbl
    return (*_flatten(id_columns), *_flatten(code_columns))


def _audit_step5_compact_shard(pf: pq.ParquetFile, acc: dict) -> bool:
    """Fold one compact Step 5 shard into the leakage-audit accumulators.

    Exact duplicate detection uses the shard's string-interning indices (exact
    string identity without decoding), near-duplicate hashing normalizes only
    the strings referenced by pairs, and positive-in-negatives contamination
    is checked with sorted-vector membership per interned negative pool.
    Returns ``False`` when the layout defeats the fast path.
    """
    classes = _compact_row_group_classes(pf)
    pairs = _read_compact_kind_columns(
        pf, classes, 2, ["query_idx", "pos_id_idx", "pos_code_idx", "neg_pool_idx", "repo_idx"]
    )
    n_pairs = int(len(pairs["query_idx"]))
    repo_idx = pairs["repo_idx"]
    query_idx = pairs["query_idx"]
    pos_code_idx = pairs["pos_code_idx"]
    neg_pool_idx = pairs["neg_pool_idx"]
    n_strings = _count_compact_kind_rows(pf, classes, 0)
    n_pools = _count_compact_kind_rows(pf, classes, 1)

    for index_col in (query_idx, pos_code_idx):
        valid = index_col >= 0
        if valid.any() and (n_strings == 0 or int((index_col[valid] >= n_strings).sum())):
            return False
    valid_pool_mask = neg_pool_idx >= 0
    if valid_pool_mask.any() and int(neg_pool_idx[valid_pool_mask].max()) >= max(n_pools, 1):
        return False

    acc["pairs"] += n_pairs

    referenced = np.zeros(0, dtype=np.int64)
    if n_strings:
        gathered = [
            query_idx[(query_idx >= 0) & (query_idx < n_strings)],
            pos_code_idx[(pos_code_idx >= 0) & (pos_code_idx < n_strings)],
        ]
        referenced = np.unique(np.concatenate(gathered)) if any(g.size for g in gathered) else referenced
    digests = np.zeros(n_strings, dtype=np.int64)
    base = 0
    for str_col in _iter_compact_strings(pf, classes):
        count = len(str_col)
        lo = int(np.searchsorted(referenced, base, "left"))
        hi = int(np.searchsorted(referenced, base + count, "left"))
        if hi > lo:
            local = (referenced[lo:hi] - base).astype(np.int64)
            texts = str_col.take(local).to_pylist()
            for global_idx, text in zip(referenced[lo:hi].tolist(), texts):
                digests[global_idx] = _norm_digest_int(text) if text is not None else 0
        base += count
        del str_col

    def _near_dups(index_col: np.ndarray, rows_key: str) -> None:
        valid = index_col >= 0
        if not valid.any():
            return
        in_range = valid & (index_col < n_strings)
        exact_combos = np.stack([repo_idx[in_range], index_col[in_range]], axis=1)
        acc[rows_key + "_exact_dups"] += int(in_range.sum()) - len(np.unique(exact_combos, axis=0))
        del exact_combos
        hash_combos = np.stack([repo_idx[in_range], digests[index_col[in_range]]], axis=1)
        acc[rows_key + "_hash_dups"] += int(in_range.sum()) - len(np.unique(hash_combos, axis=0))
        del hash_combos

    _near_dups(query_idx, "query")
    _near_dups(pos_code_idx, "code")

    if not valid_pool_mask.any():
        return True
    id_values, id_offsets, code_values, code_offsets = _pool_element_arrays(
        pf, classes, n_strings
    )
    ref_ords = np.nonzero(valid_pool_mask)[0]
    pool_of_ref = neg_pool_idx[ref_ords]
    order = np.argsort(pool_of_ref, kind="stable")
    ref_ords = ref_ords[order]
    pool_of_ref = pool_of_ref[order]
    uniq_pools, starts = np.unique(pool_of_ref, return_index=True)
    ends = np.append(starts[1:], len(pool_of_ref))
    pos_ids = pairs["pos_id_idx"]
    pos_codes = pos_code_idx
    for pool, lo, hi in zip(uniq_pools.tolist(), starts.tolist(), ends.tolist()):
        refs = ref_ords[lo:hi]
        pv = pos_ids[refs]
        cv = pos_codes[refs]
        pv_ok = (pv >= 0) & (pv < n_strings)
        cv_ok = (cv >= 0) & (cv < n_strings)
        if not pv_ok.any() and not cv_ok.any():
            continue
        hit = np.zeros(len(refs), dtype=bool)
        if pv_ok.any():
            id_slice = id_values[id_offsets[pool] : id_offsets[pool + 1]]
            if id_slice.size:
                hit[pv_ok] = np.isin(pv[pv_ok], id_slice)
        if cv_ok.any():
            code_slice = code_values[code_offsets[pool] : code_offsets[pool + 1]]
            if code_slice.size:
                hit[cv_ok] |= np.isin(cv[cv_ok], code_slice)
        acc["contaminated"] += int(hit.sum())
    return True


def _audit_step5_plain_columns(cols: dict[str, list], acc: dict, shard_state: dict) -> None:
    """Fold one chunk of decoded pair rows into the Step 5 leakage audit."""
    rows = len(next(iter(cols.values()))) if cols else 0
    queries = cols.get("query")
    pos_ids = cols.get("positive_id")
    pos_codes = cols.get("positive_code")
    neg_ids = cols.get("negative_ids")
    neg_codes = cols.get("negative_codes")
    repos = cols.get("repo")
    for i in range(rows):
        repo_val = repos[i] if repos is not None and i < len(repos) else ""
        hit = False
        neg_id_list = neg_ids[i] if neg_ids is not None and i < len(neg_ids) else None
        pos_id = pos_ids[i] if pos_ids is not None and i < len(pos_ids) else None
        if isinstance(neg_id_list, (list, tuple, np.ndarray)) and pos_id is not None:
            hit = pos_id in list(neg_id_list)
        neg_code_list = neg_codes[i] if neg_codes is not None and i < len(neg_codes) else None
        pos_code = pos_codes[i] if pos_codes is not None and i < len(pos_codes) else None
        if not hit and isinstance(neg_code_list, (list, tuple, np.ndarray)) and pos_code is not None:
            hit = pos_code in list(neg_code_list)
        acc["contaminated"] += int(hit)
        query = queries[i] if queries is not None and i < len(queries) else None
        if isinstance(query, str):
            shard_state["rows_query"][repo_val] = shard_state["rows_query"].get(repo_val, 0) + 1
            shard_state["exact_query"].setdefault(repo_val, set()).add(query)
            shard_state["hash_query"].setdefault(repo_val, set()).add(_norm_digest_int(query))
        if isinstance(pos_code, str):
            shard_state["rows_code"][repo_val] = shard_state["rows_code"].get(repo_val, 0) + 1
            shard_state["exact_code"].setdefault(repo_val, set()).add(pos_code)
            shard_state["hash_code"].setdefault(repo_val, set()).add(_norm_digest_int(pos_code))
    acc["pairs"] += rows


def _fold_step5_shard_state(acc: dict, shard_state: dict) -> None:
    """Convert per-repository near-duplicate sets into dup counts."""
    for repo_val, count in shard_state["rows_query"].items():
        acc["query_exact_dups"] += count - len(shard_state["exact_query"].get(repo_val, ()))
        acc["query_hash_dups"] += count - len(shard_state["hash_query"].get(repo_val, ()))
    for repo_val, count in shard_state["rows_code"].items():
        acc["code_exact_dups"] += count - len(shard_state["exact_code"].get(repo_val, ()))
        acc["code_hash_dups"] += count - len(shard_state["hash_code"].get(repo_val, ()))


def _audit_step5_stream(data_dir: Path, cap: int) -> dict:
    """Stream Step 5 shards into the positive-leakage and near-duplicate audit."""
    acc: dict = {
        "pairs": 0,
        "contaminated": 0,
        "query_exact_dups": 0,
        "query_hash_dups": 0,
        "code_exact_dups": 0,
        "code_hash_dups": 0,
    }
    shards = _stage_shard_paths(data_dir / "step5_output", "-pairs")
    for shard_index, shard in enumerate(shards):
        try:
            pf = pq.ParquetFile(str(shard))
        except Exception as exc:
            warnings.warn(f"Skipping unreadable shard {shard.name}: {exc}")
            continue
        if _is_compact_schema(pf.schema_arrow):
            try:
                handled = _audit_step5_compact_shard(pf, acc)
            except pa.ArrowException as exc:
                warnings.warn(f"Compact fast path failed on {shard.name}; falling back ({exc})")
                handled = False
            if not handled:
                _audit_step5_decoded_shard(shard, acc, cap)
        else:
            _audit_step5_plain_shard(pf, acc, cap)
        del pf
        release_buffers()
        _stream_budget_checkpoint(shard_index + 1, cap, "stage 5 leakage audit (mined pairs)")

    total = acc["pairs"]
    return {
        "contamination": {
            "pairs_audited": total,
            "contaminated_pairs": acc["contaminated"],
            "contamination_pct": (100.0 * acc["contaminated"] / total) if total else 0.0,
            "score_separation": None,
        },
        "near_duplicates": {
            "query_exact_dups": acc["query_exact_dups"],
            "positive_code_exact_dups": acc["code_exact_dups"],
            "query_hash_dups": acc["query_hash_dups"],
            "positive_code_hash_dups": acc["code_hash_dups"],
        },
    }


def _audit_step5_plain_shard(pf: pq.ParquetFile, acc: dict, cap: int) -> None:
    """Stream a plain (non-compact) pair shard into the Step 5 leakage audit."""
    wanted = ["query", "positive_id", "positive_code", "negative_ids", "negative_codes", "repo"]
    present = [name for name in wanted if name in pf.schema_arrow.names]
    shard_state: dict = {
        "rows_query": {},
        "rows_code": {},
        "exact_query": {},
        "hash_query": {},
        "exact_code": {},
        "hash_code": {},
    }
    for batch in pf.iter_batches(batch_size=128, columns=present):
        cols = {name: batch.column(name).to_pylist() for name in present}
        _audit_step5_plain_columns(cols, acc, shard_state)
        del cols
        release_buffers()
        check_ram_budget(cap, context="stage 5 leakage audit (mined pairs)")
    _fold_step5_shard_state(acc, shard_state)
    shard_state.clear()


def _audit_step5_decoded_shard(shard: Path, acc: dict, cap: int) -> None:
    """Leakage audit for a compact shard the fast path could not handle."""
    if step5_codec is not None:
        shard_state: dict = {
            "rows_query": {},
            "rows_code": {},
            "exact_query": {},
            "hash_query": {},
            "exact_code": {},
            "hash_code": {},
        }
        wanted = ["query", "positive_id", "positive_code", "negative_ids", "negative_codes", "repo"]
        for batch in step5_codec.iter_pairs_batches(str(shard), batch_size=64):
            names = batch.schema.names
            cols = {
                name: batch.column(name).to_pylist()
                for name in wanted
                if name in names
            }
            _audit_step5_plain_columns(cols, acc, shard_state)
            del cols
            release_buffers()
            check_ram_budget(cap, context="stage 5 leakage audit (mined pairs)")
        _fold_step5_shard_state(acc, shard_state)
        return
    warnings.warn(f"Decoding shard {shard.name} with the fallback decoder (slow)")
    frame = decode_step5_compact_fallback(shard)
    chunk_size = 256
    shard_state: dict = {
        "rows_query": {},
        "rows_code": {},
        "exact_query": {},
        "hash_query": {},
        "exact_code": {},
        "hash_code": {},
    }
    for start in range(0, len(frame), chunk_size):
        chunk = frame.iloc[start : start + chunk_size]
        cols = {name: chunk[name].tolist() for name in frame.columns}
        _audit_step5_plain_columns(cols, acc, shard_state)
        del cols, chunk
        release_buffers()
        check_ram_budget(cap, context="stage 5 leakage audit (mined pairs)")
    _fold_step5_shard_state(acc, shard_state)
    del frame


_ASCII_WS_CHARS = ("\n", "\t", "\r", "\x0b", "\x0c")


def _canonicalize_uniques(uniques: np.ndarray) -> np.ndarray:
    """Whitespace-collapse each distinct string once (exact ``split/join``).

    Strings that already are canonical — ASCII-only, single-spaced, stripped —
    pass through after cheap C-level checks; only the rest pay the Python
    ``" ".join(text.split())`` normalization, preserving the exact
    whitespace-insensitive grouping of the per-row implementation.
    """
    for i in range(len(uniques)):
        text = uniques[i]
        if (
            text.isascii()
            and "  " not in text
            and all(ch not in text for ch in _ASCII_WS_CHARS)
            and text == text.strip()
        ):
            continue
        uniques[i] = " ".join(text.split())
    return uniques


def _fold_step67_near_dups(acc: dict, table) -> None:
    """Fold one shard's scalar strings into the near-duplicate counters.

    Rows - distinct per repository, exact on raw text and on
    whitespace-collapsed text, matching the per-row set semantics.
    """
    names = set(table.column_names)
    n = table.num_rows
    if n == 0 or ("query" not in names and "positive_code" not in names):
        return
    repos = (
        pd.Series(table["repo"].to_pylist(), dtype=object)
        if "repo" in names
        else pd.Series([""] * n, dtype=object)
    )
    for exact_key, hash_key, column in (
        ("query_exact_dups", "query_hash_dups", "query"),
        ("code_exact_dups", "code_hash_dups", "positive_code"),
    ):
        if column not in names:
            continue
        values = pd.Series(table[column].to_pylist(), dtype=object)
        keep = values.notna().to_numpy()
        if not keep.any():
            continue
        sub_values = values[keep]
        row_codes, uniques = pd.factorize(sub_values, use_na_sentinel=False)
        uniques = np.asarray(uniques, dtype=object)
        _canonicalize_uniques(uniques)
        group_codes = pd.factorize(pd.Series(uniques, dtype=object), use_na_sentinel=False)[0]
        norm_codes = group_codes[row_codes]
        repo_codes = pd.factorize(repos[keep], sort=False)[0]
        exact_combos = np.stack([repo_codes, row_codes], axis=1)
        acc[exact_key] += len(row_codes) - len(np.unique(exact_combos, axis=0))
        del exact_combos
        hash_combos = np.stack([repo_codes, norm_codes], axis=1)
        acc[hash_key] += len(row_codes) - len(np.unique(hash_combos, axis=0))
        del hash_combos


def _accumulate_step67_band(
    acc: dict,
    ranks,
    scores,
    pos_scores: np.ndarray | None,
) -> None:
    """Vectorized hard-negative band, separation, and gap accumulation."""
    n = len(ranks)
    ranks = _single_arrow_array(ranks)
    valid_list = ~np.asarray(pc.is_null(ranks).to_numpy(zero_copy_only=False), dtype=bool)
    roff, _ = _list_offsets_and_child(ranks)
    rlen = np.diff(roff)
    rvals = _float64_list_child(ranks)
    ne = int(rlen.sum())
    band_counts_full = np.zeros(n, dtype=np.int64)
    band_max = np.full(n, -np.inf)
    if ne:
        row_of = np.repeat(np.arange(n, dtype=np.int64), rlen)
        j_idx = np.arange(ne, dtype=np.int64) - np.repeat(
            roff[:-1] - int(roff[0]), rlen
        )
        band = (
            ~np.isnan(rvals)
            & (rvals >= _STAGE5_BAND_MIN_RANK)
            & (rvals <= _STAGE5_BAND_MAX_RANK)
        )
        gathered = None
        if scores is not None:
            soff, _ = _list_offsets_and_child(scores)
            slen = np.diff(soff)
            svals = _float64_list_child(scores)
            s_pos = np.repeat(soff[:-1], rlen) + j_idx
            j_valid = j_idx < np.repeat(slen, rlen)
            j_valid &= (s_pos >= 0) & (s_pos < int(soff[-1]))
            gathered = np.full(ne, np.nan, dtype=np.float64)
            gathered[j_valid] = svals[s_pos[j_valid]]
            band &= ~np.isnan(gathered)
        if band.any():
            band_counts_full = np.bincount(row_of[band], minlength=n)
            acc["band_ranks"].frombytes(
                rvals[band].astype(np.int32, copy=False).tobytes()
            )
            if gathered is not None:
                acc["band_scores"].frombytes(
                    gathered[band].astype(np.float32, copy=False).tobytes()
                )
                masked = np.where(band, gathered, -np.inf)
            else:
                masked = np.where(band, rvals, -np.inf)
            clipped = np.clip(roff[:-1] - int(roff[0]), 0, max(ne - 1, 0))
            seg = np.maximum.reduceat(masked, clipped)
            seg[rlen == 0] = -np.inf
            band_max = seg
    kept_counts = band_counts_full[valid_list] if n else band_counts_full
    if len(kept_counts):
        acc["band_counts"].frombytes(
            kept_counts.astype(np.int32, copy=False).tobytes()
        )
    row_max = np.full(n, -np.inf)
    row_min = np.full(n, np.inf)
    if scores is not None:
        soff, _ = _list_offsets_and_child(scores)
        slen = np.diff(soff)
        svals = _float64_list_child(scores)
        ne_s = int(slen.sum())
        if ne_s:
            finite_s = ~np.isnan(svals)
            if finite_s.any():
                local_starts = np.clip(soff[:-1] - int(soff[0]), 0, ne_s - 1)
                row_max = np.maximum.reduceat(np.where(finite_s, svals, -np.inf), local_starts)
                row_max[slen == 0] = -np.inf
                row_min = np.minimum.reduceat(np.where(finite_s, svals, np.inf), local_starts)
                row_min[slen == 0] = np.inf
    if pos_scores is not None:
        pos_finite = np.isfinite(pos_scores)
        gap_rows = pos_finite & (band_counts_full > 0)
        if gap_rows.any():
            gaps = pos_scores[gap_rows] - band_max[gap_rows]
            acc["gaps"].frombytes(gaps.astype(np.float32, copy=False).tobytes())
        sep_rows = pos_finite & (row_max > -np.inf)
        if sep_rows.any():
            strongest = pos_scores[sep_rows] - row_max[sep_rows]
            weakest = pos_scores[sep_rows] - row_min[sep_rows]
            acc["sep_strongest"].frombytes(
                strongest.astype(np.float32, copy=False).tobytes()
            )
            acc["sep_weakest"].frombytes(
                weakest.astype(np.float32, copy=False).tobytes()
            )


def _audit_step67_batch(batch, acc: dict) -> None:
    """Fold one Arrow record batch into the Stage 5 audit accumulators."""
    n = batch.num_rows
    if n == 0:
        return
    names = set(batch.schema.names)
    pos_scores = None
    if "positive_code_score" in names:
        pos_scores = _filled_float64(batch.column("positive_code_score"))
        acc["pos_scores"].frombytes(
            pos_scores.astype(np.float32, copy=False).tobytes()
        )
    if "positive_code_rank" in names:
        pos_ranks = _filled_float64(batch.column("positive_code_rank"))
        acc["pos_ranks"].frombytes(
            pos_ranks.astype(np.float32, copy=False).tobytes()
        )
    rank_column = next(
        (name for name in ("negative_code_rank", "negative_ranks") if name in names),
        None,
    )
    score_column = next(
        (name for name in ("negative_code_scores", "negative_scores") if name in names),
        None,
    )
    if rank_column is not None:
        _accumulate_step67_band(
            acc,
            batch.column(rank_column),
            batch.column(score_column) if score_column is not None else None,
            pos_scores,
        )
    hit = np.zeros(n, dtype=bool)
    if "negative_ids" in names and "positive_id" in names:
        hit |= _list_membership_hits(
            batch.column("negative_ids"), batch.column("positive_id"), n
        )
    if "negative_codes" in names and "positive_code" in names:
        hit |= _list_membership_hits(
            batch.column("negative_codes"), batch.column("positive_code"), n
        )
    acc["contaminated"] += int(hit.sum())
    acc["pairs"] += n


def _audit_step67_shard(
    pf: pq.ParquetFile, shard_path: Path, acc: dict, cap: int, stage_label: str
) -> None:
    """Stream one mined/filtered shard into the Stage 5 audit accumulators.

    Numeric band/gap statistics and positive-leakage membership are computed
    with Arrow/numpy vector operations on flattened list children; the
    near-duplicate counters fold once per shard from a scalar-column pass so
    Python-level string work happens once per distinct value.
    """
    present = [name for name in _STEP67_AUDIT_COLUMNS if name in pf.schema_arrow.names]
    batch_size = 32 if shard_path.stat().st_size > _GIANT_SHARD_BYTES else 128
    batch_count = 0
    for batch in pf.iter_batches(batch_size=batch_size, columns=present):
        _audit_step67_batch(batch, acc)
        del batch
        batch_count += 1
        if batch_count % 64 == 0:
            release_buffers()
        check_ram_budget(cap, context=f"stage 5 audit ({stage_label})")
    near_columns = [
        name for name in ("repo", "query", "positive_code") if name in pf.schema_arrow.names
    ]
    if near_columns:
        check_ram_budget(cap, context=f"stage 5 audit ({stage_label})")
        table = pf.read(columns=near_columns)
        check_ram_budget(cap, context=f"stage 5 audit ({stage_label})")
        _fold_step67_near_dups(acc, table)
        del table
    release_buffers()


def _audit_step67_stream(data_dir: Path, stage: str, suffix: str, cap: int) -> dict:
    """Stream one mined/filtered stage into score/rank, leakage, and dup audits."""
    acc: dict = {
        "pairs": 0,
        "contaminated": 0,
        "query_exact_dups": 0,
        "query_hash_dups": 0,
        "code_exact_dups": 0,
        "code_hash_dups": 0,
        "pos_scores": _c_array("f"),
        "pos_ranks": _c_array("f"),
        "band_ranks": _c_array("i"),
        "band_scores": _c_array("f"),
        "band_counts": _c_array("i"),
        "gaps": _c_array("f"),
        "sep_strongest": _c_array("f"),
        "sep_weakest": _c_array("f"),
    }
    shards = _stage_shard_paths(data_dir / f"{stage}_output", suffix)
    for shard_index, shard in enumerate(shards):
        try:
            pf = pq.ParquetFile(str(shard))
        except Exception as exc:
            warnings.warn(f"Skipping unreadable shard {shard.name}: {exc}")
            continue
        _audit_step67_shard(pf, shard, acc, cap, stage)
        del pf
        release_buffers()
        _stream_budget_checkpoint(shard_index + 1, cap, f"stage 5 audit ({stage})")

    score_values = np.frombuffer(acc["pos_scores"], dtype=np.float32)
    rank_values = np.frombuffer(acc["pos_ranks"], dtype=np.float32)
    finite_ranks = rank_values[np.isfinite(rank_values)]
    rank_le10_pct = None
    rank_gt10_pct = None
    if finite_ranks.size:
        rank_le10_pct = float(
            100.0 * (finite_ranks <= _STAGE5_RANK_CUTOFF).mean()
        )
        rank_gt10_pct = float(100.0 * (finite_ranks > _STAGE5_RANK_CUTOFF).mean())
    hard_negative_band = (
        _hard_negative_band_stats(
            acc["band_ranks"], acc["band_scores"], acc["band_counts"], acc["gaps"]
        )
        if len(acc["band_ranks"])
        else None
    )
    separation = None
    if len(acc["sep_strongest"]):
        separation = {
            "positive_minus_strongest": summarize_distribution(
                np.frombuffer(acc["sep_strongest"], dtype=np.float32),
                name="positive_minus_strongest",
            ),
            "positive_minus_weakest": summarize_distribution(
                np.frombuffer(acc["sep_weakest"], dtype=np.float32),
                name="positive_minus_weakest",
            ),
        }
    return {
        "score_rank": {
            "positive_code_score": summarize_distribution(
                score_values, name="positive_code_score"
            ),
            "positive_code_rank": summarize_distribution(
                rank_values, name="positive_code_rank"
            ),
            "rank_le10_pct": rank_le10_pct,
            "rank_gt10_pct": rank_gt10_pct,
            "hard_negative_band": hard_negative_band,
        },
        "contamination": {
            "pairs_audited": acc["pairs"],
            "contaminated_pairs": acc["contaminated"],
            "contamination_pct": (
                100.0 * acc["contaminated"] / acc["pairs"] if acc["pairs"] else 0.0
            ),
            "score_separation": separation,
        },
        "near_duplicates": {
            "query_exact_dups": acc["query_exact_dups"],
            "positive_code_exact_dups": acc["code_exact_dups"],
            "query_hash_dups": acc["query_hash_dups"],
            "positive_code_hash_dups": acc["code_hash_dups"],
        },
    }


def _compute_stage5_audits(data_dir: Path, max_ram_mb: int | None = None, cache_dir: Path | None = None) -> dict:
    """Stream Steps 5-7 into the three-part leakage audit and split feasibility."""
    data_dir = Path(data_dir)
    cap = configure_memory_cap(max_ram_mb)
    result: dict = {
        "step5": _audit_step5_stream(data_dir, cap),
        "step6": _audit_step67_stream(data_dir, "step6", "-mined", cap),
        "step7": _audit_step67_stream(data_dir, "step7", "-filtered", cap),
    }
    split: dict = {
        "tier_balance": {},
        "overlap_violations": 0,
        "overlap_repos_multi_tier": 0,
        "overlap_instances_multi_repo": 0,
        "large_repo_dominance": None,
    }
    try:
        funnel_df, _summary = build_stage1_repo_funnel(
            data_dir, cache_dir=cache_dir, force=False, max_ram_mb=cap
        )
        split = audit_split_feasibility(funnel_df)
    except FileNotFoundError:
        pass
    result["split_feasibility"] = split
    return _jsonable(result)


def load_or_compute_stage5_audits(
    data_dir: Path,
    cache_dir: Path | None = None,
    force: bool = False,
    max_ram_mb: int | None = None,
) -> dict:
    """Stage 5 mining/leakage audits, cached as ``stage5_audits.json``.

    Streams Step 5 (contamination & near-duplicates), Step 6 (mined: scores,
    ranks, hard-negative band), and Step 7 (filtered: post-cutoff validation)
    one shard at a time in bounded batches, and adds repository-split
    feasibility from the cached funnel. Missing stage directories or minimal
    shards degrade to empty-safe results instead of raising.
    """
    data_dir = Path(data_dir)

    def _compute() -> dict:
        return _compute_stage5_audits(data_dir, max_ram_mb=max_ram_mb, cache_dir=cache_dir)

    if cache_dir is None:
        return _compute()
    return load_or_compute_json_stage(
        Path(cache_dir) / "stage5_audits.json", force=force, compute_fn=_compute
    )
