"""Data discovery and stage loaders for the issue-to-code retrieval corpus.

Pure loading utilities for the 7-stage pipeline outputs (``data/step*_output``):
manifest reading, per-repository shard loading, corpus summaries, and the
Stage 1 repository funnel. Importing this module is side-effect free apart
from ``Path.exists()`` probes performed by :func:`resolve_data_dir`.
"""

from __future__ import annotations

import json
import os
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

try:
    from src.process.helpers import step5_codec
except ImportError:
    step5_codec = None

TINY_EXCLUDE_MAX_BYTES = 1_048_576
MEGA_EXCLUDE_MIN_BYTES = 1_073_741_824

_COLAB_DRIVE_DATA_DIRS = (
    "/content/drive/MyDrive/Data Science/data",
    "/content/MyDrive/MyDrive/Data Science/data",
)

_REPO_SHARD_SUFFIXES = ("-pairs", "-mined", "-filtered", "-task-instances")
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
_MANIFEST_STEPS = ("step5", "step6", "step7")
_STEP1_COLUMNS = ["rank", "name", "url", "github", "stars", "pulls"]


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


def load_manifests(data_dir: Path) -> dict[str, dict]:
    """Load the step5/6/7 gdrive manifest JSONs; raise FileNotFoundError if any is missing."""
    data_dir = Path(data_dir)
    manifests: dict[str, dict] = {}
    missing: list[str] = []
    for step in _MANIFEST_STEPS:
        manifest_path = data_dir / f"{step}_gdrive_manifest.json"
        if not manifest_path.exists():
            missing.append(str(manifest_path))
            continue
        with open(manifest_path, encoding="utf-8") as handle:
            manifests[step] = json.load(handle)
    if missing:
        raise FileNotFoundError(
            f"Missing gdrive manifest(s) under {data_dir}: {', '.join(missing)}"
        )
    return manifests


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


def _load_step3_frame(data_dir: Path, repos_norm: set[str] | None, max_rows: int | None) -> pd.DataFrame:
    stage_dir = data_dir / "step3_output"
    frames: list[pd.DataFrame] = []
    for sub_dir_name in ("tasks", "prs"):
        sub_dir = stage_dir / sub_dir_name
        if not sub_dir.exists():
            continue
        for shard in sorted(sub_dir.glob("*.jsonl")):
            stem = normalize_repo_stem(shard.name)
            if repos_norm and stem not in repos_norm:
                continue
            records = _read_jsonl_records(shard)
            if not records:
                continue
            frame = pd.DataFrame(records)
            frame["repo_stem"] = stem
            if max_rows:
                frame = frame.head(max_rows)
            frames.append(frame)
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


def _load_step4_frame(data_dir: Path, repos_norm: set[str] | None, max_rows: int | None) -> pd.DataFrame:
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
    for shard, stem in shards:
        if repos_norm and stem not in repos_norm:
            continue
        if shard.suffix == ".parquet":
            records: list[dict] = _read_parquet_columns_scalar_first(shard).to_dict("records")
        else:
            records = _read_jsonl_records(shard)
        rows = _decode_step4_records(records)
        if not rows:
            continue
        frame = pd.DataFrame(rows)
        frame["repo_stem"] = stem
        if max_rows:
            frame = frame.head(max_rows)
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
) -> pd.DataFrame:
    stage_dir = data_dir / "step5_output"
    frames: list[pd.DataFrame] = []
    for shard in sorted(stage_dir.glob("*-pairs.parquet")):
        stem = normalize_repo_stem(shard.name)
        if repos_norm and stem not in repos_norm:
            continue
        if not decode_step5:
            frame = _read_parquet_columns_scalar_first(shard, include_nested=include_nested)
        elif step5_codec is not None:
            table = step5_codec.decode_compact_table(str(shard))
            frame = (
                _empty_stage_frame("step5")
                if table.num_rows == 0
                else table.combine_chunks().to_pandas()
            )
        else:
            frame = decode_step5_compact_fallback(shard)
        if max_rows:
            frame = frame.head(max_rows)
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
) -> pd.DataFrame:
    stage_dir = data_dir / f"{stage}_output"
    frames: list[pd.DataFrame] = []
    for shard in sorted(stage_dir.glob("*.parquet")):
        stem = normalize_repo_stem(shard.name)
        if repos_norm and stem not in repos_norm:
            continue
        frame = _read_parquet_columns_scalar_first(
            shard, columns=columns, include_nested=include_nested
        )
        if max_rows:
            frame = frame.head(max_rows)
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
) -> pd.DataFrame:
    """Load one pipeline stage as a DataFrame, optionally subset to ``repos``.

    Step 1 stays unfiltered (whole-corpus ranking); step 2 filters rows by repo
    stem; steps 3-7 filter per-repository shard files. Absent stage directories
    warn and return an empty frame so any stage can be analyzed over a partial
    ``data/`` checkout.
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
        return _load_step3_frame(data_dir, repos_norm, max_rows_per_repo)
    if stage == "step4":
        return _load_step4_frame(data_dir, repos_norm, max_rows_per_repo)
    if stage == "step5":
        return _load_step5_frame(
            data_dir, repos_norm, max_rows_per_repo, decode_step5, include_nested
        )
    return _load_step6_7_frame(
        data_dir, stage, repos_norm, columns, max_rows_per_repo, include_nested
    )


def _manifest_repo_items(manifest: dict) -> list[tuple[str, dict]]:
    if not isinstance(manifest, dict):
        return []
    repos = manifest.get("repos")
    if isinstance(repos, dict):
        return list(repos.items())
    if isinstance(repos, list):
        items: list[tuple[str, dict]] = []
        for entry in repos:
            if isinstance(entry, dict):
                name = entry.get("repo") or entry.get("repo_stem") or ""
                items.append((str(name), entry))
        return items
    return []


def _entry_count(entry: dict | None, keys: tuple[str, ...], default: int = 0) -> int:
    if not isinstance(entry, dict):
        return default
    for key in keys:
        value = entry.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return int(value)
    return default


def _stale_header_total(manifest: dict) -> object:
    if not isinstance(manifest, dict):
        return None
    for key in ("total_instances_mined", "total_instances_filtered", "total_instances"):
        if key in manifest:
            return manifest[key]
    return None


def summarize_manifests(m5: dict, m6: dict, m7: dict) -> dict:
    """Aggregate the step5/6/7 manifests per repository.

    Top-level manifest totals can be stale after interrupted uploads, so every
    count here is recomputed from the per-repository entries. Returns step-level
    counts, the tiny/mega repositories excluded from step6, and attrition
    metrics between consecutive stages.
    """
    items5 = _manifest_repo_items(m5)
    items6 = _manifest_repo_items(m6)
    items7 = _manifest_repo_items(m7)
    tasks5 = {name: _entry_count(entry, ("task_count", "num_tasks")) for name, entry in items5}
    instance_keys = ("instances_count", "num_instances", "instances")
    instances6 = {name: _entry_count(entry, instance_keys) for name, entry in items6}
    instances7 = {name: _entry_count(entry, instance_keys) for name, entry in items7}

    step5_summary = {
        "repo_count": len(items5),
        "total_tasks": sum(tasks5.values()),
        "repos_with_tasks": sum(1 for count in tasks5.values() if count > 0),
        "repos_zero_tasks": sum(1 for count in tasks5.values() if count == 0),
    }
    step6_summary = {
        "repo_count": len(items6),
        "total_instances": sum(instances6.values()),
        "repos_with_instances": sum(1 for count in instances6.values() if count > 0),
        "repos_zero_instances": sum(1 for count in instances6.values() if count == 0),
        "stale_top_level_total_instances": _stale_header_total(m6),
    }
    step7_summary = {
        "repo_count": len(items7),
        "total_instances": sum(instances7.values()),
        "repos_with_instances": sum(1 for count in instances7.values() if count > 0),
        "repos_zero_instances": sum(1 for count in instances7.values() if count == 0),
        "stale_top_level_total_instances": _stale_header_total(m7),
    }

    names5, names6, names7 = set(tasks5), set(instances6), set(instances7)
    sizes5 = {name: _entry_count(entry, ("size_bytes",)) for name, entry in items5}
    tiny, mega, other = [], [], []
    for name in sorted(names5 - names6):
        size = sizes5.get(name, 0)
        if size < TINY_EXCLUDE_MAX_BYTES:
            tiny.append(name)
        elif size >= MEGA_EXCLUDE_MIN_BYTES:
            mega.append(name)
        else:
            other.append(name)
    excluded = {
        "count": len(tiny) + len(mega) + len(other),
        "tiny": sorted(tiny),
        "mega": sorted(mega),
        "other": sorted(other),
    }

    total6 = step6_summary["total_instances"]
    total7 = step7_summary["total_instances"]
    attrition = {
        "step5_to_step6_repo_loss": len(names5 - names6),
        "step6_to_step7_repo_loss": len(names6 - names7),
        "step6_to_step7_instance_retention_pct": (100.0 * total7 / total6) if total6 else 0.0,
    }
    return {
        "step5": step5_summary,
        "step6": step6_summary,
        "step7": step7_summary,
        "excluded_from_step6": excluded,
        "attrition": attrition,
    }


def format_corpus_summary_table(summary: dict) -> pd.DataFrame:
    """Render a :func:`summarize_manifests` summary as a readable long-format table."""
    step5, step6, step7 = summary.get("step5", {}), summary.get("step6", {}), summary.get("step7", {})
    excluded = summary.get("excluded_from_step6", {})
    attrition = summary.get("attrition", {})
    rows: list[tuple[str, str, object]] = [
        ("step5 — task mining", "repositories in manifest", step5.get("repo_count", 0)),
        ("step5 — task mining", "repos with >= 1 task", step5.get("repos_with_tasks", 0)),
        ("step5 — task mining", "repos with 0 tasks", step5.get("repos_zero_tasks", 0)),
        ("step5 — task mining", "total tasks mined", step5.get("total_tasks", 0)),
        ("step6 — mined instances", "repositories in manifest", step6.get("repo_count", 0)),
        ("step6 — mined instances", "repos with >= 1 instance", step6.get("repos_with_instances", 0)),
        ("step6 — mined instances", "repos with 0 instances", step6.get("repos_zero_instances", 0)),
        ("step6 — mined instances", "total instances", step6.get("total_instances", 0)),
        ("step7 — filtered instances", "repositories in manifest", step7.get("repo_count", 0)),
        ("step7 — filtered instances", "repos with >= 1 instance", step7.get("repos_with_instances", 0)),
        ("step7 — filtered instances", "repos with 0 instances", step7.get("repos_zero_instances", 0)),
        ("step7 — filtered instances", "total instances", step7.get("total_instances", 0)),
        ("step6 exclusions", "repos excluded from step6", excluded.get("count", 0)),
        ("step6 exclusions", "tiny (< 1 MiB)", len(excluded.get("tiny", []))),
        ("step6 exclusions", "mega (>= 1 GiB)", len(excluded.get("mega", []))),
        ("step6 exclusions", "other", len(excluded.get("other", []))),
        ("attrition", "repos lost step5 -> step6", attrition.get("step5_to_step6_repo_loss", 0)),
        ("attrition", "repos lost step6 -> step7", attrition.get("step6_to_step7_repo_loss", 0)),
        (
            "attrition",
            "instance retention step6 -> step7 (%)",
            round(float(attrition.get("step6_to_step7_instance_retention_pct", 0.0)), 1),
        ),
    ]
    return pd.DataFrame(rows, columns=["stage", "metric", "value"])


def assign_repo_tier(task_count: int) -> str:
    """Bucket a per-repository instance count into zero/small/medium/large/heavy."""
    if task_count <= 0:
        return "zero"
    if task_count <= 5:
        return "small"
    if task_count <= 30:
        return "medium"
    if task_count <= 100:
        return "large"
    return "heavy"


_FUNNEL_COLUMNS = [
    "repo_stem",
    "step5_task_count",
    "step5_size_bytes",
    "step6_instances",
    "step7_instances",
    "in_step5",
    "in_step6",
    "in_step7",
    "excluded_from_step6",
    "excluded_reason",
    "repo_tier",
]


def build_stage1_repo_funnel(data_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Build the per-repository step5 -> step6 -> step7 funnel from the gdrive manifests.

    Returns one row per repository in the manifest union (with stage membership
    flags, exclusion reasons, and a size tier) plus the aggregate
    :func:`summarize_manifests` summary.
    """
    manifests = load_manifests(data_dir)
    items5 = dict(_manifest_repo_items(manifests["step5"]))
    items6 = dict(_manifest_repo_items(manifests["step6"]))
    items7 = dict(_manifest_repo_items(manifests["step7"]))

    repo_names = list(items5)
    repo_names += [name for name in items6 if name not in items5]
    repo_names += [name for name in items7 if name not in items5 and name not in items6]

    rows: list[dict] = []
    for name in repo_names:
        entry5 = items5.get(name)
        entry6 = items6.get(name)
        entry7 = items7.get(name)
        in_step5 = entry5 is not None
        in_step6 = entry6 is not None
        in_step7 = entry7 is not None
        size5 = _entry_count(entry5, ("size_bytes",))
        instances6 = _entry_count(entry6, ("instances_count", "num_instances", "instances"))
        excluded_from_step6 = in_step5 and not in_step6
        if excluded_from_step6:
            if size5 < TINY_EXCLUDE_MAX_BYTES:
                excluded_reason = "tiny_or_non_python"
            elif size5 >= MEGA_EXCLUDE_MIN_BYTES:
                excluded_reason = "mega_repo"
            else:
                excluded_reason = "other"
        else:
            excluded_reason = None
        rows.append(
            {
                "repo_stem": name,
                "step5_task_count": _entry_count(entry5, ("task_count", "num_tasks")),
                "step5_size_bytes": size5,
                "step6_instances": instances6,
                "step7_instances": _entry_count(entry7, ("instances_count", "num_instances", "instances")),
                "in_step5": in_step5,
                "in_step6": in_step6,
                "in_step7": in_step7,
                "excluded_from_step6": excluded_from_step6,
                "excluded_reason": excluded_reason,
                "repo_tier": assign_repo_tier(instances6),
            }
        )

    funnel_df = pd.DataFrame(rows, columns=_FUNNEL_COLUMNS)
    summary = summarize_manifests(manifests["step5"], manifests["step6"], manifests["step7"])
    return funnel_df, summary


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
