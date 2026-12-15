"""Data discovery and stage loaders for the issue-to-code retrieval corpus.

Pure loading utilities for the 7-stage pipeline outputs (``data/step*_output``):
per-repository shard scanning, per-repository shard loading, corpus summaries,
and the Stage 1 repository funnel. Every Stage 1 statistic is computed directly
from the Parquet shards on disk — no gdrive manifests are read anywhere in this
package. Importing this module is side-effect free apart from ``Path.exists()``
probes performed by :func:`resolve_data_dir`.
"""

from __future__ import annotations

import json
import os
import re
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

try:
    from src.process.helpers import step5_codec
except ImportError:
    step5_codec = None

from .memory import check_ram_budget, configure_memory_cap, get_active_ram_cap_mb, trim_memory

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
    data_dir: Path, repos_norm: set[str] | None, max_rows: int | None, max_ram_mb: int | None = None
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
                frame = _read_parquet_columns_scalar_first(shard)
            else:
                records = _read_jsonl_records(shard)
                frame = pd.DataFrame(records) if records else pd.DataFrame()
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
        payload = None
        if isinstance(payload_raw, str) and payload_raw.strip():
            try:
                payload = json.loads(payload_raw)
            except json.JSONDecodeError:
                payload = None
        elif isinstance(payload_raw, dict):
            payload = payload_raw
        if isinstance(payload, dict):
            for key, value in payload.items():
                row.setdefault(key, value)
        row["test_patch"] = row.get("test_patch")
        rows.append(row)
    return rows


def _load_step4_frame(
    data_dir: Path, repos_norm: set[str] | None, max_rows: int | None, max_ram_mb: int | None = None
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
        return _load_step3_frame(data_dir, repos_norm, max_rows_per_repo, max_ram_mb)
    if stage == "step4":
        return _load_step4_frame(data_dir, repos_norm, max_rows_per_repo, max_ram_mb)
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
