"""
Self-contained lossless Parquet codec for Step 5 contrastive pair files.

Each repository's ``*-pairs.parquet`` (``PAIRS_SCHEMA``) is normalized into a
single self-contained ``COMPACT_SCHEMA`` Parquet file with three record kinds:
- ``kind = 0``: interned unique UTF-8 strings (``str_val``), flushed in bounded
  row groups (default 64 MiB uncompressed).
- ``kind = 1``: interned negative candidate pools (``neg_id_idxs``,
  ``neg_code_idxs``) referencing ``kind = 0`` indices, preserving exact list
  order and intra-list duplicates.
- ``kind = 2``: pair rows referencing ``kind = 0`` and ``kind = 1`` indices.
"""

from __future__ import annotations

import array
import contextlib
import hashlib
import os
from collections.abc import Iterator

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

try:
    from src.process.step5_get_train_by_repo import PAIRS_SCHEMA
except ImportError:
    from step5_get_train_by_repo import PAIRS_SCHEMA

_KIND_STRING = 0
_KIND_NEG_POOL = 1
_KIND_PAIR = 2
_DEFAULT_POOL_RG_ELEMS = 4_000_000

_PAIR_INDEX_COLS = [
    "query_idx",
    "pos_id_idx",
    "pos_code_idx",
    "neg_pool_idx",
    "repo_idx",
    "commit_idx",
    "inst_idx",
]

COMPACT_SCHEMA = pa.schema([
    ("kind", pa.uint8()),
    ("str_val", pa.large_string()),
    ("neg_id_idxs", pa.large_list(pa.int32())),
    ("neg_code_idxs", pa.large_list(pa.int32())),
    ("query_idx", pa.int32()),
    ("pos_id_idx", pa.int32()),
    ("pos_code_idx", pa.int32()),
    ("neg_pool_idx", pa.int32()),
    ("repo_idx", pa.int32()),
    ("commit_idx", pa.int32()),
    ("inst_idx", pa.int32()),
])


def is_compact_schema(schema: pa.Schema) -> bool:
    """Return True if *schema* matches ``COMPACT_SCHEMA``."""
    return isinstance(schema, pa.Schema) and schema.equals(COMPACT_SCHEMA)


def _pool_key(
    neg_id_idxs: list[int | None] | None,
    neg_code_idxs: list[int | None] | None,
) -> tuple[int | None, int | None, bytes]:
    """Compute a compact collision-resistant digest key for a negative pool."""
    hasher = hashlib.blake2b(digest_size=16)
    for part in (neg_id_idxs, neg_code_idxs):
        if part is None:
            hasher.update(b"\x00")
        else:
            hasher.update(b"\x01")
            buf = array.array("i", (-1 if x is None else x for x in part))
            hasher.update(buf.tobytes())
    return (
        None if neg_id_idxs is None else len(neg_id_idxs),
        None if neg_code_idxs is None else len(neg_code_idxs),
        hasher.digest(),
    )


class _CompactStreamEncoder:
    """Incremental bounded-memory encoder from ``PAIRS_SCHEMA`` rows to ``COMPACT_SCHEMA``."""

    def __init__(
        self,
        writer: pq.ParquetWriter,
        string_rg_bytes: int,
        pair_rg_rows: int,
    ) -> None:
        self._writer = writer
        self._string_rg_bytes = string_rg_bytes
        self._pair_rg_rows = pair_rg_rows

        self._str_to_idx: dict[tuple[int, bytes], int] = {}
        self._pending_strings: list[str] = []
        self._pending_str_bytes = 0

        self._pool_to_idx: dict[tuple[int | None, int | None, bytes], int] = {}
        self._pending_neg_id_pools: list[list[int | None] | None] = []
        self._pending_neg_code_pools: list[list[int | None] | None] = []
        self._pending_pool_elems = 0

        self._pending_pairs: dict[str, list[int | None]] = {col: [] for col in _PAIR_INDEX_COLS}
        self.total_rows = 0

    @property
    def unique_strings(self) -> int:
        return len(self._str_to_idx)

    @property
    def unique_neg_pools(self) -> int:
        return len(self._pool_to_idx)

    def _intern_string(self, value: str | None) -> int | None:
        if value is None:
            return None
        raw = value.encode("utf-8")
        key = (len(raw), hashlib.blake2b(raw, digest_size=16).digest())
        idx = self._str_to_idx.get(key)
        if idx is None:
            idx = len(self._str_to_idx)
            self._str_to_idx[key] = idx
            self._pending_strings.append(value)
            self._pending_str_bytes += len(raw)
            if self._pending_str_bytes >= self._string_rg_bytes:
                self._flush_strings()
        return idx

    def _intern_string_list(self, values: list[str | None] | None) -> list[int | None] | None:
        if values is None:
            return None
        return [self._intern_string(item) for item in values]

    def _intern_neg_pool(
        self,
        neg_id_idxs: list[int | None] | None,
        neg_code_idxs: list[int | None] | None,
    ) -> int:
        key = _pool_key(neg_id_idxs, neg_code_idxs)
        idx = self._pool_to_idx.get(key)
        if idx is None:
            idx = len(self._pool_to_idx)
            self._pool_to_idx[key] = idx
            self._pending_neg_id_pools.append(neg_id_idxs)
            self._pending_neg_code_pools.append(neg_code_idxs)
            self._pending_pool_elems += (
                (len(neg_id_idxs) if neg_id_idxs is not None else 0)
                + (len(neg_code_idxs) if neg_code_idxs is not None else 0)
            )
            if (
                self._pending_pool_elems >= _DEFAULT_POOL_RG_ELEMS
                or len(self._pending_neg_id_pools) >= self._pair_rg_rows
            ):
                self._flush_neg_pools()
        return idx

    def add_row(self, row: dict) -> None:
        """Encode one ``PAIRS_SCHEMA`` row dictionary into buffered compact chunks."""
        query_idx = self._intern_string(row["query"])
        pos_id_idx = self._intern_string(row["positive_id"])
        pos_code_idx = self._intern_string(row["positive_code"])
        neg_id_idxs = self._intern_string_list(row["negative_ids"])
        neg_code_idxs = self._intern_string_list(row["negative_codes"])
        neg_pool_idx = self._intern_neg_pool(neg_id_idxs, neg_code_idxs)
        repo_idx = self._intern_string(row["repo"])
        commit_idx = self._intern_string(row["base_commit"])
        inst_idx = self._intern_string(row["instance_id"])

        self._pending_pairs["query_idx"].append(query_idx)
        self._pending_pairs["pos_id_idx"].append(pos_id_idx)
        self._pending_pairs["pos_code_idx"].append(pos_code_idx)
        self._pending_pairs["neg_pool_idx"].append(neg_pool_idx)
        self._pending_pairs["repo_idx"].append(repo_idx)
        self._pending_pairs["commit_idx"].append(commit_idx)
        self._pending_pairs["inst_idx"].append(inst_idx)
        self.total_rows += 1

        if len(self._pending_pairs["query_idx"]) >= self._pair_rg_rows:
            self._flush_pairs()

    def _write_batch(
        self,
        kind: int,
        num_rows: int,
        str_val: pa.Array | None = None,
        neg_id_idxs: pa.Array | None = None,
        neg_code_idxs: pa.Array | None = None,
        pair_cols: list[pa.Array] | None = None,
    ) -> None:
        arrays = [
            pa.repeat(pa.scalar(kind, type=pa.uint8()), num_rows),
            str_val if str_val is not None else pa.nulls(num_rows, type=pa.large_string()),
            neg_id_idxs if neg_id_idxs is not None else pa.nulls(num_rows, type=pa.large_list(pa.int32())),
            neg_code_idxs if neg_code_idxs is not None else pa.nulls(num_rows, type=pa.large_list(pa.int32())),
            *(pair_cols if pair_cols is not None else (pa.nulls(num_rows, type=pa.int32()) for _ in _PAIR_INDEX_COLS)),
        ]
        self._writer.write_batch(pa.RecordBatch.from_arrays(arrays, schema=COMPACT_SCHEMA))

    def _flush_strings(self) -> None:
        n = len(self._pending_strings)
        if n == 0:
            return
        self._write_batch(
            _KIND_STRING,
            n,
            str_val=pa.array(self._pending_strings, type=pa.large_string()),
        )
        self._pending_strings.clear()
        self._pending_str_bytes = 0

    def _flush_neg_pools(self) -> None:
        n = len(self._pending_neg_id_pools)
        if n == 0:
            return
        self._write_batch(
            _KIND_NEG_POOL,
            n,
            neg_id_idxs=pa.array(self._pending_neg_id_pools, type=pa.large_list(pa.int32())),
            neg_code_idxs=pa.array(self._pending_neg_code_pools, type=pa.large_list(pa.int32())),
        )
        self._pending_neg_id_pools.clear()
        self._pending_neg_code_pools.clear()
        self._pending_pool_elems = 0

    def _flush_pairs(self) -> None:
        n = len(self._pending_pairs["query_idx"])
        if n == 0:
            return
        self._write_batch(
            _KIND_PAIR,
            n,
            pair_cols=[pa.array(self._pending_pairs[col], type=pa.int32()) for col in _PAIR_INDEX_COLS],
        )
        for col in _PAIR_INDEX_COLS:
            self._pending_pairs[col].clear()

    def finalize(self) -> None:
        """Flush any remaining buffered string, pool, and pair row groups."""
        self._flush_strings()
        self._flush_neg_pools()
        self._flush_pairs()


def encode_pairs_file(
    in_path: str,
    out_path: str,
    compression_level: int = 9,
    string_rg_bytes: int = 64 * 1024 * 1024,
    pair_rg_rows: int = 1024,
) -> dict:
    """
    Losslessly compact a Step 5 ``*-pairs.parquet`` file into ``COMPACT_SCHEMA``.

    Writes to a temporary file beside *out_path* and atomically replaces
    *out_path* only after the full stream succeeds.
    """
    if string_rg_bytes <= 0:
        raise ValueError(f"string_rg_bytes must be positive, got {string_rg_bytes}")
    if pair_rg_rows <= 0:
        raise ValueError(f"pair_rg_rows must be positive, got {pair_rg_rows}")

    pf = pq.ParquetFile(in_path)
    in_schema = pf.schema_arrow
    if is_compact_schema(in_schema):
        batch_iter = iter_pairs_batches(in_path, batch_size=1)
    elif in_schema.equals(PAIRS_SCHEMA):
        batch_iter = pf.iter_batches(batch_size=1)
    else:
        raise ValueError(f"Unsupported input schema in {in_path}: expected PAIRS_SCHEMA or COMPACT_SCHEMA")

    out_abs = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    tmp_path = f"{out_path}.tmp_{os.getpid()}"

    writer: pq.ParquetWriter | None = None
    try:
        writer = pq.ParquetWriter(
            tmp_path,
            COMPACT_SCHEMA,
            compression="zstd",
            compression_level=compression_level,
            use_dictionary=False,
            write_statistics=["kind"],
        )
        encoder = _CompactStreamEncoder(
            writer=writer,
            string_rg_bytes=string_rg_bytes,
            pair_rg_rows=pair_rg_rows,
        )
        for batch in batch_iter:
            for row in batch.to_pylist():
                encoder.add_row(row)
        encoder.finalize()
        writer.close()
        writer = None
        os.replace(tmp_path, out_path)
    except Exception:
        if writer is not None:
            with contextlib.suppress(OSError, pa.ArrowException):
                writer.close()
        if os.path.exists(tmp_path):
            with contextlib.suppress(OSError):
                os.remove(tmp_path)
        raise

    return {
        "rows": encoder.total_rows,
        "unique_strings": encoder.unique_strings,
        "unique_neg_pools": encoder.unique_neg_pools,
        "in_bytes": os.path.getsize(in_path),
        "out_bytes": os.path.getsize(out_path),
    }


def _append_neg_pool_chunks(chunked_col: pa.ChunkedArray, out: list[pa.Int32Array | None]) -> None:
    """Append zero-copy per-row ``int32`` slices (or ``None``) from a list column."""
    for chunk in chunked_col.chunks:
        offsets = chunk.offsets.to_pylist()
        values = chunk.values
        if chunk.null_count > 0:
            valid_flags = chunk.is_valid().to_pylist()
            for i in range(len(chunk)):
                if not valid_flags[i]:
                    out.append(None)
                else:
                    start, end = offsets[i], offsets[i + 1]
                    out.append(values.slice(start, end - start))
        else:
            for i in range(len(chunk)):
                start, end = offsets[i], offsets[i + 1]
                out.append(values.slice(start, end - start))


def _load_compact_state(
    pf: pq.ParquetFile,
) -> tuple[pa.ChunkedArray, list[pa.Int32Array | None], list[pa.Int32Array | None], list[tuple[int, bool]]]:
    """Load string and negative-pool tables plus locate ``kind = 2`` row groups."""
    str_chunks: list[pa.Array] = []
    neg_id_pools: list[pa.Int32Array | None] = []
    neg_code_pools: list[pa.Int32Array | None] = []
    pair_rgs: list[tuple[int, bool]] = []

    for rg_idx in range(pf.metadata.num_row_groups):
        kind_meta = pf.metadata.row_group(rg_idx).column(0)
        stats = kind_meta.statistics if kind_meta.is_stats_set else None
        has_stats = stats is not None and stats.has_min_max
        rg_min = -1
        rg_max = -1
        if has_stats:
            rg_min = stats.min
            rg_max = stats.max
            if rg_min == _KIND_STRING and rg_max == _KIND_STRING:
                rg_table = pf.read_row_group(rg_idx, columns=["str_val"])
                str_chunks.extend(rg_table["str_val"].chunks)
                continue
            if rg_min == _KIND_NEG_POOL and rg_max == _KIND_NEG_POOL:
                rg_table = pf.read_row_group(rg_idx, columns=["neg_id_idxs", "neg_code_idxs"])
                _append_neg_pool_chunks(rg_table["neg_id_idxs"], neg_id_pools)
                _append_neg_pool_chunks(rg_table["neg_code_idxs"], neg_code_pools)
                continue
            if rg_min == _KIND_PAIR and rg_max == _KIND_PAIR:
                pair_rgs.append((rg_idx, True))
                continue

        # Fallback for mixed-kind row groups or files written without column statistics.
        need_strings = not has_stats or (rg_min <= _KIND_STRING <= rg_max)
        need_pools = not has_stats or (rg_min <= _KIND_NEG_POOL <= rg_max)
        need_pairs = not has_stats or (rg_min <= _KIND_PAIR <= rg_max)

        cols_to_read = ["kind"]
        if need_strings:
            cols_to_read.append("str_val")
        if need_pools:
            cols_to_read.extend(["neg_id_idxs", "neg_code_idxs"])

        if need_strings or need_pools:
            rg_table = pf.read_row_group(rg_idx, columns=cols_to_read)
            kind_col = rg_table["kind"]
            if need_strings:
                str_rows = rg_table.filter(pc.equal(kind_col, _KIND_STRING))
                if str_rows.num_rows > 0:
                    str_chunks.extend(str_rows["str_val"].chunks)
            if need_pools:
                pool_rows = rg_table.filter(pc.equal(kind_col, _KIND_NEG_POOL))
                if pool_rows.num_rows > 0:
                    _append_neg_pool_chunks(pool_rows["neg_id_idxs"], neg_id_pools)
                    _append_neg_pool_chunks(pool_rows["neg_code_idxs"], neg_code_pools)
        if need_pairs:
            pair_rgs.append((rg_idx, False))

    strings = pa.chunked_array(str_chunks, type=pa.large_string())
    return strings, neg_id_pools, neg_code_pools, pair_rgs


def _take_strings(strings: pa.ChunkedArray, idx_col: pa.Array | pa.ChunkedArray) -> pa.LargeStringArray:
    """Materialize a ``large_string`` array from ``strings`` and nullable ``int32`` indices."""
    if isinstance(idx_col, pa.ChunkedArray):
        idx_col = idx_col.combine_chunks()
    return pc.take(strings, idx_col).combine_chunks()


def _take_string_lists(
    strings: pa.ChunkedArray,
    pool_slices: list[pa.Int32Array | None],
) -> pa.LargeListArray:
    """Materialize a ``large_list<large_string>`` array from pool index slices."""
    offsets = [0]
    parts: list[pa.Array] = []
    null_mask: list[bool] = []
    has_nulls = False
    for slc in pool_slices:
        if slc is None:
            has_nulls = True
            null_mask.append(True)
            offsets.append(offsets[-1])
        else:
            null_mask.append(False)
            offsets.append(offsets[-1] + len(slc))
            if len(slc) > 0:
                parts.append(slc)

    flat_idxs = pa.concat_arrays(parts) if parts else pa.array([], type=pa.int32())
    flat_vals = pc.take(strings, flat_idxs).combine_chunks()
    mask = pa.array(null_mask, type=pa.bool_()) if has_nulls else None
    return pa.LargeListArray.from_arrays(
        pa.array(offsets, type=pa.int64()),
        flat_vals,
        mask=mask,
    )


def _decode_pair_batch(
    idx_batch: pa.RecordBatch | pa.Table,
    strings: pa.ChunkedArray,
    neg_id_pools: list[pa.Int32Array | None],
    neg_code_pools: list[pa.Int32Array | None],
) -> pa.RecordBatch:
    """Reconstruct a ``PAIRS_SCHEMA`` ``RecordBatch`` from one ``kind = 2`` batch."""
    pool_idxs = idx_batch["neg_pool_idx"].to_pylist()
    arrays = [
        _take_strings(strings, idx_batch["query_idx"]),
        _take_strings(strings, idx_batch["pos_id_idx"]),
        _take_strings(strings, idx_batch["pos_code_idx"]),
        _take_string_lists(strings, [neg_id_pools[p] for p in pool_idxs]),
        _take_string_lists(strings, [neg_code_pools[p] for p in pool_idxs]),
        _take_strings(strings, idx_batch["repo_idx"]),
        _take_strings(strings, idx_batch["commit_idx"]),
        _take_strings(strings, idx_batch["inst_idx"]),
    ]
    return pa.RecordBatch.from_arrays(arrays, schema=PAIRS_SCHEMA)


def _iter_pair_index_batches(
    pf: pq.ParquetFile,
    pair_rgs: list[tuple[int, bool]],
    batch_size: int,
) -> Iterator[pa.RecordBatch]:
    """Stream raw ``kind = 2`` index batches from pure or mixed row groups."""
    for rg_idx, is_pure in pair_rgs:
        if is_pure:
            yield from pf.iter_batches(batch_size=batch_size, row_groups=[rg_idx], columns=_PAIR_INDEX_COLS)
        else:
            rg_table = pf.read_row_group(rg_idx, columns=["kind", *_PAIR_INDEX_COLS])
            pair_table = rg_table.filter(pc.equal(rg_table["kind"], _KIND_PAIR)).select(_PAIR_INDEX_COLS)
            if pair_table.num_rows > 0:
                yield from pair_table.to_batches(max_chunksize=batch_size)


def iter_pairs_batches(path: str, batch_size: int = 16) -> Iterator[pa.RecordBatch]:
    """
    Stream ``PAIRS_SCHEMA`` ``RecordBatch`` objects from either legacy or compact Parquet files.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    pf = pq.ParquetFile(path)
    if not is_compact_schema(pf.schema_arrow):
        yield from pf.iter_batches(batch_size=batch_size)
        return

    strings, neg_id_pools, neg_code_pools, pair_rgs = _load_compact_state(pf)
    if not pair_rgs:
        return

    buffered: list[pa.RecordBatch] = []
    buffered_rows = 0

    for idx_batch in _iter_pair_index_batches(pf, pair_rgs, batch_size):
        if idx_batch.num_rows == 0:
            continue
        if buffered_rows == 0 and idx_batch.num_rows == batch_size:
            yield _decode_pair_batch(idx_batch, strings, neg_id_pools, neg_code_pools)
            continue

        buffered.append(idx_batch)
        buffered_rows += idx_batch.num_rows
        if buffered_rows >= batch_size:
            combined = pa.Table.from_batches(buffered)
            offset = 0
            while offset + batch_size <= combined.num_rows:
                yield _decode_pair_batch(combined.slice(offset, batch_size), strings, neg_id_pools, neg_code_pools)
                offset += batch_size
            remainder = combined.slice(offset)
            buffered = remainder.to_batches() if remainder.num_rows > 0 else []
            buffered_rows = remainder.num_rows

    if buffered_rows > 0:
        combined = pa.Table.from_batches(buffered)
        yield _decode_pair_batch(combined, strings, neg_id_pools, neg_code_pools)


def decode_compact_table(path: str) -> pa.Table:
    """Decode an entire compact (or legacy) Step 5 Parquet file into a ``PAIRS_SCHEMA`` table."""
    return pa.Table.from_batches(iter_pairs_batches(path), schema=PAIRS_SCHEMA)


def _next_non_empty_batch(batch_iter: Iterator[pa.RecordBatch]) -> pa.RecordBatch | None:
    """Advance *batch_iter* until a non-empty batch or EOF is reached."""
    for batch in batch_iter:
        if batch.num_rows > 0:
            return batch
    return None


def verify_lossless_match(orig_path: str, compact_path: str, batch_size: int = 16) -> tuple[bool, str]:
    """
    Streamingly verify that *compact_path* decodes byte-for-byte identically to *orig_path*.
    """
    if batch_size <= 0:
        return False, f"batch_size must be positive, got {batch_size}"

    try:
        orig_pf = pq.ParquetFile(orig_path)
        compact_pf = pq.ParquetFile(compact_path)
    except (OSError, pa.ArrowException, ValueError) as exc:
        return False, f"Failed to open Parquet file(s): {exc}"

    if not orig_pf.schema_arrow.equals(PAIRS_SCHEMA):
        return False, f"Original file {orig_path} does not match PAIRS_SCHEMA"
    if not is_compact_schema(compact_pf.schema_arrow):
        return False, f"Compact file {compact_path} does not match COMPACT_SCHEMA"

    try:
        orig_iter = orig_pf.iter_batches(batch_size=batch_size)
        dec_iter = iter_pairs_batches(compact_path, batch_size=batch_size)

        orig_batch = _next_non_empty_batch(orig_iter)
        dec_batch = _next_non_empty_batch(dec_iter)
        orig_off = 0
        dec_off = 0
        compared_rows = 0

        while orig_batch is not None and dec_batch is not None:
            step = min(orig_batch.num_rows - orig_off, dec_batch.num_rows - dec_off)
            orig_slice = orig_batch.slice(orig_off, step)
            dec_slice = dec_batch.slice(dec_off, step)
            if not orig_slice.equals(dec_slice):
                for row_delta in range(step):
                    if not orig_slice.slice(row_delta, 1).equals(dec_slice.slice(row_delta, 1)):
                        return False, f"Content mismatch at row {compared_rows + row_delta}"
                return False, f"Batch mismatch near row {compared_rows}"

            compared_rows += step
            orig_off += step
            dec_off += step

            if orig_off >= orig_batch.num_rows:
                orig_batch = _next_non_empty_batch(orig_iter)
                orig_off = 0
            if dec_off >= dec_batch.num_rows:
                dec_batch = _next_non_empty_batch(dec_iter)
                dec_off = 0

        if orig_batch is not None or dec_batch is not None:
            return False, f"Row count mismatch after {compared_rows} rows"

        expected_rows = orig_pf.metadata.num_rows
        if compared_rows != expected_rows:
            return False, f"Verified {compared_rows} rows, expected {expected_rows}"
    except (OSError, pa.ArrowException, ValueError, IndexError) as exc:
        return False, f"Verification failed with exception: {exc}"

    return True, f"Verified {compared_rows} rows byte-for-byte"
