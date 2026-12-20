"""Convert Step 5 Parquet files on Google Drive to lossless compact format in parallel.

Designed for Colab runtimes (12.7 GB Standard or 51 GB High-RAM / 200+ GB Disk):
- Imports PyArrow lazily inside worker processes (never before fork()).
- Scales worker concurrency, Arrow thread count, and memory guards from /proc/meminfo & CPU count.
- Streams encoding in bounded RecordBatches (iter_batches) to cap per-row-group memory spikes.
- Stages source files to local SSD once (when disk permits) so encode + verify avoid double Drive reads.
- Verifies byte-by-byte lossless recovery using disk-backed mmap column-by-column comparison
  before atomically replacing any file on Drive.
"""

import array
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import contextlib
import gc
import hashlib
import mmap
import multiprocessing
from multiprocessing.connection import wait as _mp_wait
import os
import queue as _queue
import shutil
import signal
import struct
import sys
import time
import traceback

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

WORK_DIR = globals().get("WORK_DIR", "/content")
LOCAL_DATA_LINK = globals().get("LOCAL_DATA_LINK", os.path.join(WORK_DIR, "remote-data"))
STEP5_GDRIVE_DIR = os.path.join(LOCAL_DATA_LINK, "step5_output")
STEP5_STAGE_DIR = os.path.join(WORK_DIR, "_step5_compact_stage")

SMALL_THRESHOLD = 50 * 1024 * 1024        # < 50 MiB
MEDIUM_THRESHOLD = 250 * 1024 * 1024      # 50 MiB .. 250 MiB
XLARGE_THRESHOLD = 10 * 1024 * 1024 * 1024  # >= 10 GiB
SMALL_RECYCLE = 100
MEDIUM_RECYCLE = 2
PRECHECK_WORKERS = 32
PRECHECK_TAIL_BYTES = 64 * 1024
STAGE_DISK_RESERVE_BYTES = 15 * 1024 * 1024 * 1024  # keep 15 GiB free when staging locally
ENCODE_BATCH_ROWS = 128
ENCODE_GC_EVERY_BATCHES = 32

COMPRESSION_LEVEL = 9
STRING_RG_BYTES = 16 * 1024 * 1024
PAIR_RG_ROWS = 512
POOL_RG_ELEMS = 250_000
VERIFY_BATCH_ROWS = 64
LOG_INTERVAL_SEC = 10.0
FLUSH_AFTER_CONVERT = False  # Set True to wait for Drive sync flush (unmounts /content/drive)

_KIND_STRING = 0
_KIND_NEG_POOL = 1
_KIND_PAIR = 2
_SCALAR_COLS = ["query", "positive_id", "positive_code", "repo", "base_commit", "instance_id"]
_ALL_INPUT_COLS = _SCALAR_COLS + ["negative_ids", "negative_codes"]
_STRING_FIELDS = set(_SCALAR_COLS)
_LIST_FIELDS = {"negative_ids", "negative_codes"}
_PAIR_INDEX_COLS = [
    "query_idx",
    "pos_id_idx",
    "pos_code_idx",
    "neg_pool_idx",
    "repo_idx",
    "commit_idx",
    "inst_idx",
]
_SCALAR_COL_POS = {
    "query": 0,
    "positive_id": 1,
    "positive_code": 2,
    "repo": 4,
    "base_commit": 5,
    "instance_id": 6,
}
_ORIG_SCHEMA_META_KEY = b"step5_orig_schema"
_STR_KEY_STRUCT = struct.Struct("<Q")       # string byte length prefix for compact hash key
_POOL_KEY_STRUCT = struct.Struct("<qq")     # neg_id_len, neg_code_len (-1 = null list)
_STR_IDX_STRUCT = struct.Struct("<qq")      # offset, length (-1 = null)
_POOL_IDX_STRUCT = struct.Struct("<qqqq")   # id_off, id_len, code_off, code_len (-1 = null list)
_PAIR_ROW_STRUCT = struct.Struct("<7i")     # 7 int32 indices (-1 = null)

_PA_MODS = None


def _get_mem_total_bytes() -> int | None:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def _get_self_rss_bytes() -> int | None:
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as f:
            parts = f.read().split()
            if len(parts) >= 2:
                return int(parts[1]) * os.sysconf("SC_PAGE_SIZE")
    except OSError:
        return None
    return None


def _compute_runtime_config(
    mem_total_bytes: int | None = None,
    cpu_count: int | None = None,
) -> dict[str, int]:
    """Choose worker counts and memory guards from host RAM and CPU count."""
    cpus = max(1, cpu_count if cpu_count is not None else (os.cpu_count() or 2))
    mem_bytes = mem_total_bytes if mem_total_bytes is not None else _get_mem_total_bytes()
    mem_gib = (mem_bytes / (1024 ** 3)) if mem_bytes is not None else 12.7

    if mem_gib >= 40.0:
        return {
            "small_workers": max(4, min(8, cpus)),
            "medium_workers": max(2, min(4, cpus)),
            "large_workers": max(2, min(3, cpus // 2 if cpus >= 4 else cpus)),
            "xlarge_workers": 2 if cpus >= 4 else 1,
            "min_mem_available_bytes": 6 * 1024 * 1024 * 1024,
            "worker_rss_limit_bytes": 16 * 1024 * 1024 * 1024,
            "cpu_count": cpus,
        }
    if mem_gib >= 20.0:
        return {
            "small_workers": max(4, min(8, cpus * 2)),
            "medium_workers": max(2, min(3, cpus)),
            "large_workers": 2 if cpus >= 2 else 1,
            "xlarge_workers": 1,
            "min_mem_available_bytes": 4 * 1024 * 1024 * 1024,
            "worker_rss_limit_bytes": 12 * 1024 * 1024 * 1024,
            "cpu_count": cpus,
        }
    return {
        "small_workers": max(4, min(8, cpus * 2)),
        "medium_workers": 2,
        "large_workers": 1,
        "xlarge_workers": 1,
        "min_mem_available_bytes": 3 * 1024 * 1024 * 1024,
        "worker_rss_limit_bytes": 9 * 1024 * 1024 * 1024,
        "cpu_count": cpus,
    }


_RUNTIME_CFG = _compute_runtime_config()
SMALL_WORKERS = _RUNTIME_CFG["small_workers"]
MEDIUM_WORKERS = _RUNTIME_CFG["medium_workers"]
LARGE_WORKERS = _RUNTIME_CFG["large_workers"]
XLARGE_WORKERS = _RUNTIME_CFG["xlarge_workers"]
MIN_MEM_AVAILABLE_BYTES = _RUNTIME_CFG["min_mem_available_bytes"]
WORKER_RSS_LIMIT_BYTES = _RUNTIME_CFG["worker_rss_limit_bytes"]


def _ensure_pyarrow(cpu_count: int = 1, io_threads: int = 1):
    """Import PyArrow lazily inside worker processes to keep fork() clean."""
    global _PA_MODS
    if _PA_MODS is None:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        pa.set_cpu_count(max(1, cpu_count))
        pa.set_io_thread_count(max(1, io_threads))
        _PA_MODS = (pa, pc, pq)
    return _PA_MODS


def _pairs_schema():
    pa, _, _ = _ensure_pyarrow()
    return pa.schema([
        ("query", pa.large_string()),
        ("positive_id", pa.large_string()),
        ("positive_code", pa.large_string()),
        ("negative_ids", pa.large_list(pa.large_string())),
        ("negative_codes", pa.large_list(pa.large_string())),
        ("repo", pa.large_string()),
        ("base_commit", pa.large_string()),
        ("instance_id", pa.large_string()),
    ])


def _compact_schema():
    pa, _, _ = _ensure_pyarrow()
    return pa.schema([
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


def _read_varint(buf: bytes | memoryview, pos: int) -> tuple[int, int]:
    res = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, pos
        shift += 7


def _zigzag(n: int) -> int:
    return (n >> 1) ^ -(n & 1)


def _skip_thrift_value(buf: bytes | memoryview, pos: int, ftype: int) -> int:
    if ftype in (1, 2):
        return pos
    if ftype == 3:
        return pos + 1
    if ftype in (4, 5, 6):
        _, pos = _read_varint(buf, pos)
        return pos
    if ftype == 7:
        return pos + 8
    if ftype == 8:
        ln, pos = _read_varint(buf, pos)
        return pos + ln
    if ftype in (9, 10):
        hdr = buf[pos]
        pos += 1
        sz = (hdr >> 4) & 0x0F
        etype = hdr & 0x0F
        if sz == 15:
            sz, pos = _read_varint(buf, pos)
        for _ in range(sz):
            pos = _skip_thrift_value(buf, pos, etype)
        return pos
    if ftype == 11:
        sz, pos = _read_varint(buf, pos)
        if sz > 0:
            kv = buf[pos]
            pos += 1
            kt, vt = (kv >> 4) & 0x0F, kv & 0x0F
            for _ in range(sz):
                pos = _skip_thrift_value(buf, pos, kt)
                pos = _skip_thrift_value(buf, pos, vt)
        return pos
    if ftype == 12:
        fid = 0
        while True:
            b = buf[pos]
            pos += 1
            if b == 0:
                return pos
            delta = (b >> 4) & 0x0F
            ft = b & 0x0F
            if delta == 0:
                zz, pos = _read_varint(buf, pos)
                fid = _zigzag(zz)
            else:
                fid += delta
            pos = _skip_thrift_value(buf, pos, ft)
    raise ValueError(f"Unknown Thrift wire type: {ftype}")


def _parse_schema_element(buf: bytes | memoryview, pos: int) -> tuple[dict, int]:
    elem: dict[int, int | str] = {}
    fid = 0
    while True:
        b = buf[pos]
        pos += 1
        if b == 0:
            return elem, pos
        delta = (b >> 4) & 0x0F
        ft = b & 0x0F
        if delta == 0:
            zz, pos = _read_varint(buf, pos)
            fid = _zigzag(zz)
        else:
            fid += delta
        if fid in (1, 3, 5, 6) and ft == 5:
            zz, pos = _read_varint(buf, pos)
            elem[fid] = _zigzag(zz)
        elif fid == 4 and ft == 8:
            ln, pos = _read_varint(buf, pos)
            elem[4] = bytes(buf[pos : pos + ln]).decode("utf-8")
            pos += ln
        else:
            pos = _skip_thrift_value(buf, pos, ft)


_EXPECTED_COMPACT_ELEMENTS = (
    (1, "kind", 1, 1, 11),
    (2, "str_val", 6, 1, 0),
    (3, "neg_id_idxs", None, 1, 3),
    (4, "list", None, 2, None),
    (5, "element", 1, 1, None),
    (6, "neg_code_idxs", None, 1, 3),
    (7, "list", None, 2, None),
    (8, "element", 1, 1, None),
    (9, "query_idx", 1, 1, None),
    (10, "pos_id_idx", 1, 1, None),
    (11, "pos_code_idx", 1, 1, None),
    (12, "neg_pool_idx", 1, 1, None),
    (13, "repo_idx", 1, 1, None),
    (14, "commit_idx", 1, 1, None),
    (15, "inst_idx", 1, 1, None),
)


def _is_compact_parquet_fast(path: str, file_size: int) -> bool:
    """Fast pure-Python Parquet footer check for COMPACT_SCHEMA without importing PyArrow."""
    if file_size < 12:
        return False
    try:
        tail_len = min(file_size, PRECHECK_TAIL_BYTES)
        with open(path, "rb") as f:
            f.seek(file_size - tail_len)
            buf = f.read(tail_len)
            if len(buf) < 12 or buf[-4:] != b"PAR1":
                return False
            flen = struct.unpack_from("<I", buf, len(buf) - 8)[0]
            if flen < 4 or flen + 8 > file_size:
                return False
            if flen + 8 <= len(buf):
                fbuf = memoryview(buf)[len(buf) - 8 - flen : len(buf) - 8]
            else:
                f.seek(file_size - 8 - flen)
                fbuf = f.read(min(flen, 16384))
        pos = 0
        fid = 0
        elems = None
        while pos < len(fbuf):
            b = fbuf[pos]
            pos += 1
            if b == 0:
                break
            delta = (b >> 4) & 0x0F
            ft = b & 0x0F
            if delta == 0:
                zz, pos = _read_varint(fbuf, pos)
                fid = _zigzag(zz)
            else:
                fid += delta
            if fid == 2 and ft == 9:
                hdr = fbuf[pos]
                pos += 1
                sz = (hdr >> 4) & 0x0F
                etype = hdr & 0x0F
                if etype != 12 or (sz != 15 and sz != 16):
                    return False
                if sz == 15:
                    sz, pos = _read_varint(fbuf, pos)
                if sz != 16:
                    return False
                elems = []
                for _ in range(sz):
                    el, pos = _parse_schema_element(fbuf, pos)
                    elems.append(el)
                break
            pos = _skip_thrift_value(fbuf, pos, ft)
        if not elems or len(elems) != 16 or elems[0].get(5) != 11:
            return False
        for idx, name, ptype, rep, conv in _EXPECTED_COMPACT_ELEMENTS:
            el = elems[idx]
            if el.get(4) != name or el.get(1) != ptype or el.get(3) != rep:
                return False
            if conv is not None and el.get(6) != conv:
                return False
        return True
    except Exception:
        return False


def _is_compact_schema(schema) -> bool:
    pa, _, _ = _ensure_pyarrow()
    return isinstance(schema, pa.Schema) and schema.equals(_compact_schema(), check_metadata=False)


def _is_supported_input_schema(schema) -> bool:
    pa, _, _ = _ensure_pyarrow()
    if not isinstance(schema, pa.Schema) or len(schema) != len(_STRING_FIELDS) + len(_LIST_FIELDS):
        return False
    if set(schema.names) != (_STRING_FIELDS | _LIST_FIELDS):
        return False
    for field in schema:
        if field.name in _STRING_FIELDS:
            if not (pa.types.is_string(field.type) or pa.types.is_large_string(field.type)):
                return False
        elif field.name in _LIST_FIELDS:
            if not (pa.types.is_list(field.type) or pa.types.is_large_list(field.type)):
                return False
            vt = field.type.value_type
            if not (pa.types.is_string(vt) or pa.types.is_large_string(vt)):
                return False
    return True


def _resolve_orig_schema(compact_schema):
    pa, _, _ = _ensure_pyarrow()
    meta = compact_schema.metadata or {}
    raw = meta.get(_ORIG_SCHEMA_META_KEY)
    if raw:
        return pa.ipc.read_schema(pa.py_buffer(base64.b64decode(raw)))
    return _pairs_schema()


def _get_mem_available_bytes() -> int | None:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def _wait_for_mem(min_bytes: int = MIN_MEM_AVAILABLE_BYTES, max_wait_sec: float = 30.0) -> None:
    t_start = time.time()
    while time.time() - t_start < max_wait_sec:
        avail = _get_mem_available_bytes()
        if avail is None or avail >= min_bytes:
            return
        gc.collect()
        if _PA_MODS is not None:
            _release_arrow_mem()
        time.sleep(0.5)


def _enforce_worker_mem_guard(worker_rss_limit: int | None = None) -> None:
    """Release unused Arrow memory and enforce a soft per-worker RSS limit if configured."""
    gc.collect()
    _release_arrow_mem()
    avail = _get_mem_available_bytes()
    if avail is not None and avail < MIN_MEM_AVAILABLE_BYTES:
        _wait_for_mem(MIN_MEM_AVAILABLE_BYTES, max_wait_sec=30.0)
    if worker_rss_limit is not None:
        rss = _get_self_rss_bytes()
        if rss is not None and rss > worker_rss_limit:
            raise MemoryError(
                f"Worker RSS {rss / (1024 ** 3):.2f} GiB exceeded guard {worker_rss_limit / (1024 ** 3):.2f} GiB"
            )


def _sha256_file(path: str, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while buf := f.read(chunk_size):
            h.update(buf)
    return h.hexdigest()


def _pool_key(neg_id_idxs, neg_code_idxs) -> bytes:
    hasher = hashlib.blake2b(digest_size=16)
    for part in (neg_id_idxs, neg_code_idxs):
        if part is None:
            hasher.update(b"\x00")
        else:
            hasher.update(b"\x01")
            if isinstance(part, array.array):
                hasher.update(part.tobytes())
            else:
                hasher.update(array.array("i", (-1 if x is None else x for x in part)).tobytes())
    return _POOL_KEY_STRUCT.pack(
        -1 if neg_id_idxs is None else len(neg_id_idxs),
        -1 if neg_code_idxs is None else len(neg_code_idxs),
    ) + hasher.digest()


class _CompactStreamEncoder:
    def __init__(self, writer, out_schema, string_rg_bytes: int, pair_rg_rows: int) -> None:
        self._writer = writer
        self._out_schema = out_schema
        self._string_rg_bytes = string_rg_bytes
        self._pair_rg_rows = pair_rg_rows
        self._str_to_idx: dict[bytes, int] = {}
        self._pending_strings: list[str] = []
        self._pending_str_bytes = 0
        self._pool_to_idx: dict[bytes, int] = {}
        self._pending_neg_id_pools: list[array.array | list[int | None] | None] = []
        self._pending_neg_code_pools: list[array.array | list[int | None] | None] = []
        self._pending_pool_elems = 0
        self._pending_pairs: dict[str, list[int | None]] = {col: [] for col in _PAIR_INDEX_COLS}
        self.total_rows = 0

    def intern_utf8_mv(self, raw_mv: memoryview) -> int:
        nbytes = len(raw_mv)
        key = _STR_KEY_STRUCT.pack(nbytes) + hashlib.blake2b(raw_mv, digest_size=16).digest()
        idx = self._str_to_idx.get(key)
        if idx is None:
            idx = len(self._str_to_idx)
            self._str_to_idx[key] = idx
            self._pending_strings.append(bytes(raw_mv).decode("utf-8"))
            self._pending_str_bytes += nbytes
            if self._pending_str_bytes >= self._string_rg_bytes:
                self._flush_strings()
        return idx

    def intern_neg_pool(self, neg_id_idxs, neg_code_idxs) -> int:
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
                self._pending_pool_elems >= POOL_RG_ELEMS
                or len(self._pending_neg_id_pools) >= self._pair_rg_rows
            ):
                self._flush_neg_pools()
        return idx

    def add_encoded_row(
        self,
        query_idx: int | None,
        pos_id_idx: int | None,
        pos_code_idx: int | None,
        neg_pool_idx: int,
        repo_idx: int | None,
        commit_idx: int | None,
        inst_idx: int | None,
    ) -> None:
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

    def _write_batch(self, kind: int, num_rows: int, str_val=None, neg_id_idxs=None, neg_code_idxs=None, pair_cols=None):
        pa, _, _ = _ensure_pyarrow()
        arrays = [
            pa.repeat(pa.scalar(kind, type=pa.uint8()), num_rows),
            str_val if str_val is not None else pa.nulls(num_rows, type=pa.large_string()),
            neg_id_idxs if neg_id_idxs is not None else pa.nulls(num_rows, type=pa.large_list(pa.int32())),
            neg_code_idxs if neg_code_idxs is not None else pa.nulls(num_rows, type=pa.large_list(pa.int32())),
            *(pair_cols if pair_cols is not None else (pa.nulls(num_rows, type=pa.int32()) for _ in _PAIR_INDEX_COLS)),
        ]
        self._writer.write_batch(pa.RecordBatch.from_arrays(arrays, schema=self._out_schema))

    def _flush_strings(self) -> None:
        pa, _, _ = _ensure_pyarrow()
        n = len(self._pending_strings)
        if n == 0:
            return
        self._write_batch(_KIND_STRING, n, str_val=pa.array(self._pending_strings, type=pa.large_string()))
        self._pending_strings.clear()
        self._pending_str_bytes = 0

    def _build_pool_array(self, pools):
        pa, _, _ = _ensure_pyarrow()
        offsets = array.array("q", [0])
        parts = []
        null_mask = []
        has_nulls = False
        cur = 0
        for p in pools:
            if p is None:
                has_nulls = True
                null_mask.append(True)
                offsets.append(cur)
            else:
                null_mask.append(False)
                cur += len(p)
                offsets.append(cur)
                if len(p) > 0:
                    parts.append(pa.array(p, type=pa.int32()))
        flat_vals = pa.concat_arrays(parts) if parts else pa.array([], type=pa.int32())
        mask = pa.array(null_mask, type=pa.bool_()) if has_nulls else None
        return pa.LargeListArray.from_arrays(pa.array(offsets, type=pa.int64()), flat_vals, mask=mask)

    def _flush_neg_pools(self) -> None:
        n = len(self._pending_neg_id_pools)
        if n == 0:
            return
        self._write_batch(
            _KIND_NEG_POOL,
            n,
            neg_id_idxs=self._build_pool_array(self._pending_neg_id_pools),
            neg_code_idxs=self._build_pool_array(self._pending_neg_code_pools),
        )
        self._pending_neg_id_pools.clear()
        self._pending_neg_code_pools.clear()
        self._pending_pool_elems = 0

    def _flush_pairs(self) -> None:
        pa, _, _ = _ensure_pyarrow()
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
        self._flush_strings()
        self._flush_neg_pools()
        self._flush_pairs()


def _bitmap_mv(arr):
    if arr.null_count == 0:
        return None
    buf = arr.buffers()[0]
    return memoryview(buf).cast("B") if buf is not None else None


def _intern_arrow_string_col(encoder: _CompactStreamEncoder, col) -> list[int | None]:
    pa, _, _ = _ensure_pyarrow()
    out: list[int | None] = []
    chunks = col.chunks if hasattr(col, "chunks") else (col,)
    for arr in chunks:
        n = len(arr)
        if n == 0:
            continue
        bm = _bitmap_mv(arr)
        off_fmt = "q" if pa.types.is_large_string(arr.type) else "i"
        off_mv = memoryview(arr.buffers()[1]).cast(off_fmt)[arr.offset : arr.offset + n + 1]
        data_buf = arr.buffers()[2]
        data_mv = memoryview(data_buf) if data_buf is not None else memoryview(b"")
        arr_off = arr.offset
        for i in range(n):
            if bm is not None and not ((bm[(arr_off + i) >> 3] >> ((arr_off + i) & 7)) & 1):
                out.append(None)
            else:
                out.append(encoder.intern_utf8_mv(data_mv[off_mv[i] : off_mv[i + 1]]))
    return out


def _intern_arrow_list_col(encoder: _CompactStreamEncoder, col) -> list[array.array | list[int | None] | None]:
    pa, _, _ = _ensure_pyarrow()
    out: list[array.array | list[int | None] | None] = []
    chunks = col.chunks if hasattr(col, "chunks") else (col,)
    for arr in chunks:
        n = len(arr)
        if n == 0:
            continue
        bm = _bitmap_mv(arr)
        l_fmt = "q" if pa.types.is_large_list(arr.type) else "i"
        l_off_mv = memoryview(arr.buffers()[1]).cast(l_fmt)[arr.offset : arr.offset + n + 1]
        vals = arr.values
        v_len = len(vals)
        if v_len > 0:
            v_bm = _bitmap_mv(vals)
            v_fmt = "q" if pa.types.is_large_string(vals.type) else "i"
            v_off_mv = memoryview(vals.buffers()[1]).cast(v_fmt)[vals.offset : vals.offset + v_len + 1]
            v_data_buf = vals.buffers()[2]
            v_data_mv = memoryview(v_data_buf) if v_data_buf is not None else memoryview(b"")
            v_off = vals.offset
        else:
            v_bm = None
            v_off_mv = None
            v_data_mv = memoryview(b"")
            v_off = 0

        arr_off = arr.offset
        for i in range(n):
            if bm is not None and not ((bm[(arr_off + i) >> 3] >> ((arr_off + i) & 7)) & 1):
                out.append(None)
                continue
            s, e = l_off_mv[i], l_off_mv[i + 1]
            if v_bm is None:
                buf = array.array("i")
                for j in range(s, e):
                    buf.append(encoder.intern_utf8_mv(v_data_mv[v_off_mv[j] : v_off_mv[j + 1]]))
                out.append(buf)
            else:
                items: list[int | None] = []
                for j in range(s, e):
                    if not ((v_bm[(v_off + j) >> 3] >> ((v_off + j) & 7)) & 1):
                        items.append(None)
                    else:
                        items.append(encoder.intern_utf8_mv(v_data_mv[v_off_mv[j] : v_off_mv[j + 1]]))
                out.append(items)
    return out


def _release_arrow_mem() -> None:
    pa, _, _ = _ensure_pyarrow()
    pa.default_memory_pool().release_unused()


def _adaptive_batch_rows(
    pf,
    in_path: str,
    default_batch_rows: int,
    target_compressed_bytes: int = 64 * 1024 * 1024,
) -> int:
    """Scale batch_rows down for ultra-dense files (large compressed bytes per row)."""
    num_rows = pf.metadata.num_rows
    if num_rows <= 0:
        return max(1, default_batch_rows)
    try:
        file_size = os.path.getsize(in_path)
    except OSError:
        return max(1, default_batch_rows)
    if file_size <= 0:
        return max(1, default_batch_rows)
    bytes_per_row = file_size / num_rows
    est_rows = int(target_compressed_bytes / max(bytes_per_row, 1.0))
    return max(1, min(default_batch_rows, est_rows))


def _encode_pairs_file(
    in_path: str,
    out_path: str,
    batch_rows: int | None = None,
    worker_rss_limit: int | None = None,
) -> int:
    pa, _, pq = _ensure_pyarrow()
    pf = pq.ParquetFile(in_path)
    orig_schema = pf.schema_arrow
    if not _is_supported_input_schema(orig_schema):
        raise ValueError(f"Unsupported schema in {in_path}: {orig_schema}")
    effective_batch_rows = (
        max(1, batch_rows)
        if batch_rows is not None
        else _adaptive_batch_rows(pf, in_path, ENCODE_BATCH_ROWS)
    )
    gc_every = max(4, min(ENCODE_GC_EVERY_BATCHES, effective_batch_rows))
    out_schema = _compact_schema().with_metadata({
        _ORIG_SCHEMA_META_KEY: base64.b64encode(orig_schema.serialize().to_pybytes()),
    })
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_path = f"{out_path}.tmp_{os.getpid()}"
    writer = None
    try:
        writer = pq.ParquetWriter(
            tmp_path,
            out_schema,
            compression="zstd",
            compression_level=COMPRESSION_LEVEL,
            use_dictionary=False,
            write_statistics=["kind"],
        )
        encoder = _CompactStreamEncoder(writer, out_schema, STRING_RG_BYTES, PAIR_RG_ROWS)
        batch_idx = 0
        for batch in pf.iter_batches(batch_size=effective_batch_rows, columns=_ALL_INPUT_COLS):
            b_rows = batch.num_rows
            if b_rows == 0:
                continue

            q_idxs = _intern_arrow_string_col(encoder, batch.column("query"))
            pi_idxs = _intern_arrow_string_col(encoder, batch.column("positive_id"))
            pc_idxs = _intern_arrow_string_col(encoder, batch.column("positive_code"))
            repo_idxs = _intern_arrow_string_col(encoder, batch.column("repo"))
            comm_idxs = _intern_arrow_string_col(encoder, batch.column("base_commit"))
            inst_idxs = _intern_arrow_string_col(encoder, batch.column("instance_id"))
            nid_lists = _intern_arrow_list_col(encoder, batch.column("negative_ids"))
            ncode_lists = _intern_arrow_list_col(encoder, batch.column("negative_codes"))
            del batch

            for i in range(b_rows):
                pool_idx = encoder.intern_neg_pool(nid_lists[i], ncode_lists[i])
                encoder.add_encoded_row(
                    q_idxs[i], pi_idxs[i], pc_idxs[i], pool_idx,
                    repo_idxs[i], comm_idxs[i], inst_idxs[i],
                )
            del q_idxs, pi_idxs, pc_idxs, repo_idxs, comm_idxs, inst_idxs, nid_lists, ncode_lists
            _release_arrow_mem()

            batch_idx += 1
            if batch_idx % gc_every == 0:
                _enforce_worker_mem_guard(worker_rss_limit)

        encoder.finalize()
        writer.close()
        writer = None
        os.replace(tmp_path, out_path)
        return encoder.total_rows
    except Exception:
        if writer is not None:
            with contextlib.suppress(OSError, pa.ArrowException):
                writer.close()
        if os.path.exists(tmp_path):
            with contextlib.suppress(OSError):
                os.remove(tmp_path)
        raise


def _spill_strings_chunk(col, f_bin, f_idx, cur_off: int) -> int:
    chunks = col.chunks if hasattr(col, "chunks") else (col,)
    idx_buf = bytearray()
    for arr in chunks:
        n = len(arr)
        if n == 0:
            continue
        bm = _bitmap_mv(arr)
        off_mv = memoryview(arr.buffers()[1]).cast("q")[arr.offset : arr.offset + n + 1]
        data_buf = arr.buffers()[2]
        data_mv = memoryview(data_buf) if data_buf is not None else memoryview(b"")
        arr_off = arr.offset
        for i in range(n):
            if bm is not None and not ((bm[(arr_off + i) >> 3] >> ((arr_off + i) & 7)) & 1):
                idx_buf.extend(_STR_IDX_STRUCT.pack(cur_off, -1))
            else:
                b0, b1 = off_mv[i], off_mv[i + 1]
                ln = b1 - b0
                if ln > 0:
                    f_bin.write(data_mv[b0:b1])
                idx_buf.extend(_STR_IDX_STRUCT.pack(cur_off, ln))
                cur_off += ln
    if idx_buf:
        f_idx.write(idx_buf)
    return cur_off


def _write_pool_elems(f_bin, v_mv, v_bm, v_off: int, s: int, e: int) -> None:
    if v_bm is None:
        f_bin.write(v_mv[s:e])
    else:
        f_bin.write(
            array.array(
                "i",
                (
                    v_mv[j] if ((v_bm[(v_off + j) >> 3] >> ((v_off + j) & 7)) & 1) else -1
                    for j in range(s, e)
                ),
            ).tobytes()
        )


def _spill_pools_chunk(id_col, code_col, f_bin, f_idx, cur_elem_off: int) -> int:
    id_arr = id_col.combine_chunks()
    code_arr = code_col.combine_chunks()
    n = len(id_arr)
    if n == 0:
        return cur_elem_off

    id_bm = _bitmap_mv(id_arr)
    code_bm = _bitmap_mv(code_arr)
    id_off = memoryview(id_arr.buffers()[1]).cast("q")[id_arr.offset : id_arr.offset + n + 1]
    code_off = memoryview(code_arr.buffers()[1]).cast("q")[code_arr.offset : code_arr.offset + n + 1]

    id_vals = id_arr.values
    id_v_len = len(id_vals)
    id_v_mv = memoryview(id_vals.buffers()[1]).cast("i")[id_vals.offset : id_vals.offset + id_v_len] if id_v_len > 0 else None
    id_v_bm = _bitmap_mv(id_vals) if id_v_len > 0 else None
    id_v_off = id_vals.offset

    code_vals = code_arr.values
    code_v_len = len(code_vals)
    code_v_mv = memoryview(code_vals.buffers()[1]).cast("i")[code_vals.offset : code_vals.offset + code_v_len] if code_v_len > 0 else None
    code_v_bm = _bitmap_mv(code_vals) if code_v_len > 0 else None
    code_v_off = code_vals.offset

    id_arr_off = id_arr.offset
    code_arr_off = code_arr.offset
    idx_buf = bytearray()
    for i in range(n):
        if id_bm is not None and not ((id_bm[(id_arr_off + i) >> 3] >> ((id_arr_off + i) & 7)) & 1):
            id_o, id_l = cur_elem_off, -1
        else:
            s, e = id_off[i], id_off[i + 1]
            id_l = e - s
            id_o = cur_elem_off
            if id_l > 0:
                _write_pool_elems(f_bin, id_v_mv, id_v_bm, id_v_off, s, e)
                cur_elem_off += id_l

        if code_bm is not None and not ((code_bm[(code_arr_off + i) >> 3] >> ((code_arr_off + i) & 7)) & 1):
            c_o, c_l = cur_elem_off, -1
        else:
            s, e = code_off[i], code_off[i + 1]
            c_l = e - s
            c_o = cur_elem_off
            if c_l > 0:
                _write_pool_elems(f_bin, code_v_mv, code_v_bm, code_v_off, s, e)
                cur_elem_off += c_l

        idx_buf.extend(_POOL_IDX_STRUCT.pack(id_o, id_l, c_o, c_l))
    f_idx.write(idx_buf)
    return cur_elem_off


def _spill_pairs_chunk(tbl, f_pairs) -> int:
    n = tbl.num_rows
    if n == 0:
        return 0
    cols = [[-1 if v is None else v for v in tbl[c].to_pylist()] for c in _PAIR_INDEX_COLS]
    buf = bytearray()
    for row in zip(*cols):
        buf.extend(_PAIR_ROW_STRUCT.pack(*row))
    f_pairs.write(buf)
    return n


def _mmap_readonly(path: str):
    sz = os.path.getsize(path)
    if sz == 0:
        return None, None
    f = open(path, "rb")
    return f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)


def _verify_col_against_mmap(
    field,
    arr,
    row_start: int,
    str_mm_mv: memoryview,
    str_idx_mm,
    str_idx_count: int,
    pool_mm_i32: memoryview,
    pool_idx_mm,
    pool_idx_count: int,
    pair_mm,
    pair_count: int,
) -> bool:
    pa, _, _ = _ensure_pyarrow()
    n = len(arr)
    if n == 0:
        return True
    if row_start + n > pair_count:
        return False
    if not arr.type.equals(field.type):
        return False

    name = field.name
    bm = _bitmap_mv(arr)
    arr_off = arr.offset

    str_idx_unpack = _STR_IDX_STRUCT.unpack_from
    str_idx_stride = _STR_IDX_STRUCT.size
    pair_unpack = _PAIR_ROW_STRUCT.unpack_from
    pair_stride = _PAIR_ROW_STRUCT.size
    str_mm_len = len(str_mm_mv)

    if name in _STRING_FIELDS:
        col_pos = _SCALAR_COL_POS[name]
        off_fmt = "q" if pa.types.is_large_string(arr.type) else "i"
        off_mv = memoryview(arr.buffers()[1]).cast(off_fmt)[arr_off : arr_off + n + 1]
        data_buf = arr.buffers()[2]
        data_mv = memoryview(data_buf).cast("B") if data_buf is not None else memoryview(b"")
        for i in range(n):
            s_idx = pair_unpack(pair_mm, (row_start + i) * pair_stride)[col_pos]
            is_valid = bm is None or bool((bm[(arr_off + i) >> 3] >> ((arr_off + i) & 7)) & 1)
            if not is_valid:
                if s_idx >= 0:
                    if s_idx >= str_idx_count or str_idx_unpack(str_idx_mm, s_idx * str_idx_stride)[1] >= 0:
                        return False
            else:
                if s_idx < 0 or s_idx >= str_idx_count:
                    return False
                off, ln = str_idx_unpack(str_idx_mm, s_idx * str_idx_stride)
                b0, b1 = off_mv[i], off_mv[i + 1]
                if ln < 0 or (b1 - b0) != ln:
                    return False
                if ln > 0 and (off < 0 or off + ln > str_mm_len or data_mv[b0:b1] != str_mm_mv[off : off + ln]):
                    return False
        return True

    is_id = (name == "negative_ids")
    l_fmt = "q" if pa.types.is_large_list(arr.type) else "i"
    l_off_mv = memoryview(arr.buffers()[1]).cast(l_fmt)[arr_off : arr_off + n + 1]
    vals = arr.values
    v_len = len(vals)
    if v_len > 0:
        v_bm = _bitmap_mv(vals)
        v_fmt = "q" if pa.types.is_large_string(vals.type) else "i"
        v_off_mv = memoryview(vals.buffers()[1]).cast(v_fmt)[vals.offset : vals.offset + v_len + 1]
        v_data_buf = vals.buffers()[2]
        v_data_mv = memoryview(v_data_buf).cast("B") if v_data_buf is not None else memoryview(b"")
        v_off = vals.offset
    else:
        v_bm = None
        v_off_mv = None
        v_data_mv = memoryview(b"")
        v_off = 0

    pool_idx_unpack = _POOL_IDX_STRUCT.unpack_from
    pool_idx_stride = _POOL_IDX_STRUCT.size
    pool_elems_total = len(pool_mm_i32)
    for i in range(n):
        pool_idx = pair_unpack(pair_mm, (row_start + i) * pair_stride)[3]
        if pool_idx < 0 or pool_idx >= pool_idx_count:
            return False
        id_off, id_len, code_off, code_len = pool_idx_unpack(pool_idx_mm, pool_idx * pool_idx_stride)
        elem_off = id_off if is_id else code_off
        elem_len = id_len if is_id else code_len
        list_valid = bm is None or bool((bm[(arr_off + i) >> 3] >> ((arr_off + i) & 7)) & 1)
        if not list_valid:
            if elem_len >= 0:
                return False
            continue
        if elem_len < 0:
            return False
        s, e = l_off_mv[i], l_off_mv[i + 1]
        if (e - s) != elem_len:
            return False
        if elem_len > 0:
            if elem_off < 0 or elem_off + elem_len > pool_elems_total:
                return False
            for k in range(elem_len):
                j = s + k
                s_idx = pool_mm_i32[elem_off + k]
                elem_valid = v_bm is None or bool((v_bm[(v_off + j) >> 3] >> ((v_off + j) & 7)) & 1)
                if not elem_valid:
                    if s_idx >= 0:
                        if s_idx >= str_idx_count or str_idx_unpack(str_idx_mm, s_idx * str_idx_stride)[1] >= 0:
                            return False
                else:
                    if s_idx < 0 or s_idx >= str_idx_count:
                        return False
                    off, ln = str_idx_unpack(str_idx_mm, s_idx * str_idx_stride)
                    b0, b1 = v_off_mv[j], v_off_mv[j + 1]
                    if ln < 0 or (b1 - b0) != ln:
                        return False
                    if ln > 0 and (off < 0 or off + ln > str_mm_len or v_data_mv[b0:b1] != str_mm_mv[off : off + ln]):
                        return False
    return True


def _verify_lossless_match_disk(orig_path: str, compact_path: str, stage_dir: str) -> tuple[bool, str]:
    pa, pc, pq = _ensure_pyarrow()
    vdir = os.path.join(stage_dir, f"verify_{os.getpid()}")
    os.makedirs(vdir, exist_ok=True)
    handles = []
    mvs = []
    try:
        orig_pf = pq.ParquetFile(orig_path)
        compact_pf = pq.ParquetFile(compact_path)
        if not _is_supported_input_schema(orig_pf.schema_arrow):
            return False, f"Unsupported original schema: {orig_pf.schema_arrow}"
        if not _is_compact_schema(compact_pf.schema_arrow):
            return False, "Compact does not match COMPACT_SCHEMA"
        target_schema = _resolve_orig_schema(compact_pf.schema_arrow)
        if not orig_pf.schema_arrow.equals(target_schema, check_metadata=True):
            return False, "Decoded schema/metadata mismatch against original"

        str_bin_p = os.path.join(vdir, "strings.bin")
        str_idx_p = os.path.join(vdir, "strings.idx")
        pool_bin_p = os.path.join(vdir, "pools.bin")
        pool_idx_p = os.path.join(vdir, "pools.idx")
        pair_bin_p = os.path.join(vdir, "pairs.bin")

        pair_count = 0
        with (
            open(str_bin_p, "wb") as f_sbin,
            open(str_idx_p, "wb") as f_sidx,
            open(pool_bin_p, "wb") as f_pbin,
            open(pool_idx_p, "wb") as f_pidx,
            open(pair_bin_p, "wb") as f_pairs,
        ):
            s_off = 0
            p_off = 0
            for rg_idx in range(compact_pf.metadata.num_row_groups):
                kind_meta = compact_pf.metadata.row_group(rg_idx).column(0)
                stats = kind_meta.statistics if kind_meta.is_stats_set else None
                has_stats = stats is not None and stats.has_min_max
                rg_min = stats.min if has_stats else -1
                rg_max = stats.max if has_stats else -1

                if has_stats and rg_min == _KIND_STRING and rg_max == _KIND_STRING:
                    tbl = compact_pf.read_row_group(rg_idx, columns=["str_val"])
                    s_off = _spill_strings_chunk(tbl["str_val"], f_sbin, f_sidx, s_off)
                    del tbl
                elif has_stats and rg_min == _KIND_NEG_POOL and rg_max == _KIND_NEG_POOL:
                    tbl = compact_pf.read_row_group(rg_idx, columns=["neg_id_idxs", "neg_code_idxs"])
                    p_off = _spill_pools_chunk(tbl["neg_id_idxs"], tbl["neg_code_idxs"], f_pbin, f_pidx, p_off)
                    del tbl
                elif has_stats and rg_min == _KIND_PAIR and rg_max == _KIND_PAIR:
                    tbl = compact_pf.read_row_group(rg_idx, columns=_PAIR_INDEX_COLS)
                    pair_count += _spill_pairs_chunk(tbl, f_pairs)
                    del tbl
                else:
                    tbl = compact_pf.read_row_group(rg_idx)
                    kcol = tbl["kind"]
                    s_tbl = tbl.filter(pc.equal(kcol, _KIND_STRING))
                    if s_tbl.num_rows > 0:
                        s_off = _spill_strings_chunk(s_tbl["str_val"], f_sbin, f_sidx, s_off)
                    p_tbl = tbl.filter(pc.equal(kcol, _KIND_NEG_POOL))
                    if p_tbl.num_rows > 0:
                        p_off = _spill_pools_chunk(p_tbl["neg_id_idxs"], p_tbl["neg_code_idxs"], f_pbin, f_pidx, p_off)
                    r_tbl = tbl.filter(pc.equal(kcol, _KIND_PAIR))
                    if r_tbl.num_rows > 0:
                        pair_count += _spill_pairs_chunk(r_tbl, f_pairs)
                    del tbl, s_tbl, p_tbl, r_tbl
                _release_arrow_mem()

        if pair_count != orig_pf.metadata.num_rows:
            return False, f"Row count mismatch ({pair_count} vs {orig_pf.metadata.num_rows})"
        if pair_count == 0:
            return True, "Verified 0 rows byte-for-byte"

        f_sbin_r, str_mm = _mmap_readonly(str_bin_p)
        f_sidx_r, str_idx_mm = _mmap_readonly(str_idx_p)
        f_pbin_r, pool_mm = _mmap_readonly(pool_bin_p)
        f_pidx_r, pool_idx_mm = _mmap_readonly(pool_idx_p)
        f_pair_r, pair_mm = _mmap_readonly(pair_bin_p)
        for h in (str_mm, str_idx_mm, pool_mm, pool_idx_mm, pair_mm, f_sbin_r, f_sidx_r, f_pbin_r, f_pidx_r, f_pair_r):
            if h is not None:
                handles.append(h)

        str_mm_mv = memoryview(str_mm).cast("B") if str_mm is not None else memoryview(b"")
        pool_mm_i32 = memoryview(pool_mm).cast("i") if pool_mm is not None else memoryview(b"").cast("i")
        mvs.extend((str_mm_mv, pool_mm_i32))
        str_idx_count = (len(str_idx_mm) // _STR_IDX_STRUCT.size) if str_idx_mm is not None else 0
        pool_idx_count = (len(pool_idx_mm) // _POOL_IDX_STRUCT.size) if pool_idx_mm is not None else 0

        verify_batch_rows = _adaptive_batch_rows(orig_pf, orig_path, VERIFY_BATCH_ROWS)
        row_cursor = 0
        for rg_idx in range(orig_pf.metadata.num_row_groups):
            rg_rows = orig_pf.metadata.row_group(rg_idx).num_rows
            if rg_rows == 0:
                continue
            for field in orig_pf.schema_arrow:
                col_cursor = row_cursor
                for batch in orig_pf.iter_batches(batch_size=verify_batch_rows, row_groups=[rg_idx], columns=[field.name]):
                    arr = batch.column(0)
                    if not _verify_col_against_mmap(
                        field,
                        arr,
                        col_cursor,
                        str_mm_mv,
                        str_idx_mm,
                        str_idx_count,
                        pool_mm_i32,
                        pool_idx_mm,
                        pool_idx_count,
                        pair_mm,
                        pair_count,
                    ):
                        return False, f"Content mismatch in row_group={rg_idx}, column={field.name}"
                    col_cursor += len(arr)
                    del batch, arr
                if col_cursor != row_cursor + rg_rows:
                    return False, f"Batch row count mismatch in row_group={rg_idx}, column={field.name}"
                _release_arrow_mem()
            row_cursor += rg_rows

        return True, f"Verified {row_cursor} rows byte-for-byte"
    except Exception as exc:
        return False, f"Verification exception: {exc}"
    finally:
        for mv in mvs:
            with contextlib.suppress(Exception):
                mv.release()
        for h in handles:
            with contextlib.suppress(Exception):
                h.close()
        shutil.rmtree(vdir, ignore_errors=True)
        gc.collect()
        _release_arrow_mem()


def _copy_file_chunked(src: str, dst: str, chunk_size: int = 8 * 1024 * 1024) -> None:
    tmp_dst = f"{dst}.part_{os.getpid()}"
    try:
        with open(src, "rb") as fsrc, open(tmp_dst, "wb") as fdst:
            while buf := fsrc.read(chunk_size):
                fdst.write(buf)
        os.replace(tmp_dst, dst)
    except Exception:
        with contextlib.suppress(OSError):
            if os.path.exists(tmp_dst):
                os.remove(tmp_dst)
        raise


def _stage_source_if_fits(drive_path: str, orig_size: int, stage_dir: str) -> tuple[str, bool]:
    """Copy *drive_path* to local SSD once if free space allows avoiding double Drive FUSE reads."""
    if orig_size <= 0:
        return drive_path, False
    try:
        free_bytes = shutil.disk_usage(stage_dir).free
    except OSError:
        return drive_path, False
    required = orig_size * 2 + STAGE_DISK_RESERVE_BYTES
    if free_bytes < required:
        return drive_path, False
    fname = os.path.basename(drive_path)
    local_src = os.path.join(stage_dir, f"{fname}.{os.getpid()}.src.parquet")
    _copy_file_chunked(drive_path, local_src)
    return local_src, True


def _convert_one_step5_file(
    task: tuple[str, int],
    stage_dir: str = STEP5_STAGE_DIR,
    arrow_threads: int = 1,
    worker_rss_limit: int | None = WORKER_RSS_LIMIT_BYTES,
) -> dict:
    drive_path, orig_size = task
    fname = os.path.basename(drive_path)
    local_compact = os.path.join(stage_dir, f"{fname}.{os.getpid()}.compact.parquet")
    drive_tmp = f"{drive_path}.compact.tmp_{os.getpid()}"
    local_src: str | None = None
    did_work = False
    t_file = time.time()
    try:
        _, _, pq = _ensure_pyarrow(cpu_count=arrow_threads, io_threads=arrow_threads)
        pf = pq.ParquetFile(drive_path)
        if _is_compact_schema(pf.schema_arrow):
            return {"file": fname, "status": "skipped", "in_bytes": orig_size, "out_bytes": orig_size, "error": None}
        if not _is_supported_input_schema(pf.schema_arrow):
            return {"file": fname, "status": "error", "in_bytes": orig_size, "out_bytes": orig_size, "error": f"Unsupported schema: {pf.schema_arrow.names}"}
        del pf

        did_work = True
        _wait_for_mem()
        work_src, staged = _stage_source_if_fits(drive_path, orig_size, stage_dir)
        if staged:
            local_src = work_src

        _encode_pairs_file(work_src, local_compact, worker_rss_limit=worker_rss_limit)
        ok, msg = _verify_lossless_match_disk(work_src, local_compact, stage_dir)
        if local_src is not None and os.path.exists(local_src):
            with contextlib.suppress(OSError):
                os.remove(local_src)
            local_src = None
        if not ok:
            return {"file": fname, "status": "error", "in_bytes": orig_size, "out_bytes": orig_size, "error": msg}

        local_hash = _sha256_file(local_compact)
        local_size = os.path.getsize(local_compact)
        _copy_file_chunked(local_compact, drive_tmp)
        if os.path.getsize(drive_tmp) != local_size or _sha256_file(drive_tmp) != local_hash:
            return {"file": fname, "status": "error", "in_bytes": orig_size, "out_bytes": orig_size, "error": "Drive staged copy checksum mismatch"}

        os.replace(drive_tmp, drive_path)
        return {
            "file": fname,
            "status": "converted",
            "in_bytes": orig_size,
            "out_bytes": local_size,
            "error": None,
            "elapsed_s": time.time() - t_file,
            "staged": staged,
        }
    except Exception as exc:
        return {"file": fname, "status": "error", "in_bytes": orig_size, "out_bytes": orig_size, "error": str(exc)}
    finally:
        if did_work:
            for p in (local_src, local_compact, drive_tmp):
                if p and os.path.exists(p):
                    with contextlib.suppress(OSError):
                        os.remove(p)
            gc.collect()
            _release_arrow_mem()


def _format_exitcode(exitcode: int | None) -> str:
    if exitcode is None:
        return "exitcode=unknown"
    if exitcode < 0:
        sig_num = -exitcode
        try:
            sig_name = signal.Signals(sig_num).name
        except ValueError:
            sig_name = f"SIG{sig_num}"
        if sig_num == signal.SIGKILL:
            return f"exitcode={exitcode} ({sig_name}: killed by OS, likely OOM)"
        return f"exitcode={exitcode} ({sig_name})"
    return f"exitcode={exitcode}"


def _cleanup_dead_worker_temps(pid: int, drive_path: str | None = None, stage_dir: str = STEP5_STAGE_DIR) -> None:
    if os.path.isdir(stage_dir):
        pid_tag = f".{pid}."
        verify_dir = f"verify_{pid}"
        for name in os.listdir(stage_dir):
            if pid_tag in name or name == verify_dir:
                p = os.path.join(stage_dir, name)
                if os.path.isdir(p):
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    with contextlib.suppress(OSError):
                        os.remove(p)
    if drive_path is not None:
        drive_tmp = f"{drive_path}.compact.tmp_{pid}"
        if os.path.exists(drive_tmp):
            with contextlib.suppress(OSError):
                os.remove(drive_tmp)


def _cleanup_stale_drive_temps(step5_dir: str) -> int:
    removed = 0
    for entry in os.scandir(step5_dir):
        if ".compact.tmp_" in entry.name and entry.is_file():
            with contextlib.suppress(OSError):
                os.remove(entry.path)
                removed += 1
    return removed


def _worker_loop(
    task_q,
    child_conn,
    stage_dir: str,
    arrow_threads: int,
    worker_rss_limit: int | None,
) -> None:
    pid = os.getpid()
    try:
        while True:
            task = task_q.get()
            if task is None:
                break
            drive_path, orig_size = task
            fname = os.path.basename(drive_path)
            child_conn.send(("start", pid, task))
            try:
                res = _convert_one_step5_file(
                    task,
                    stage_dir=stage_dir,
                    arrow_threads=arrow_threads,
                    worker_rss_limit=worker_rss_limit,
                )
            except BaseException as exc:
                if isinstance(exc, KeyboardInterrupt):
                    raise
                tb = traceback.format_exc(limit=3).strip().splitlines()
                detail = tb[-1] if tb else repr(exc)
                res = {
                    "file": fname,
                    "status": "error",
                    "in_bytes": orig_size,
                    "out_bytes": orig_size,
                    "error": f"Worker {type(exc).__name__}: {detail}",
                }
            child_conn.send(("done", pid, drive_path, res))
    finally:
        with contextlib.suppress(Exception):
            child_conn.close()


def main() -> None:
    if not os.path.isdir(STEP5_GDRIVE_DIR):
        raise FileNotFoundError(f"Step 5 folder not found: {STEP5_GDRIVE_DIR}")

    shutil.rmtree(STEP5_STAGE_DIR, ignore_errors=True)
    os.makedirs(STEP5_STAGE_DIR, exist_ok=True)
    if "pyarrow" in sys.modules:
        print("[WARN] pyarrow is already imported in parent process before fork(); restart runtime if workers hang or segfault.", flush=True)

    stale_removed = _cleanup_stale_drive_temps(STEP5_GDRIVE_DIR)
    if stale_removed:
        print(f"Cleaned up {stale_removed} stale .compact.tmp_* file(s) on Drive.", flush=True)

    all_files = sorted(
        (
            (entry.path, entry.stat().st_size)
            for entry in os.scandir(STEP5_GDRIVE_DIR)
            if entry.name.endswith(".parquet") and ".tmp_" not in entry.name
        ),
        key=lambda x: x[1],
    )

    total_files = len(all_files)
    total_in_bytes = sum(sz for _, sz in all_files)
    done_files = converted = skipped = 0
    proc_in_bytes = conv_in_bytes = conv_out_bytes = skip_bytes = 0
    errors: list[str] = []
    t0 = time.time()
    last_log = t0
    last_pbar_bytes = 0
    use_pbar = tqdm is not None and sys.stderr.isatty()
    pbar = tqdm(total=total_in_bytes, unit="B", unit_scale=True, unit_divisor=1024, desc="Step5 Compact") if use_pbar else None

    def _refresh_progress(force_log: bool = False) -> None:
        nonlocal last_log, last_pbar_bytes
        now = time.time()
        elapsed = max(now - t0, 1e-6)
        active_in_bytes = proc_in_bytes - skip_bytes
        mb_s = active_in_bytes / (1024 * 1024) / elapsed
        files_s = converted / elapsed
        saved_gb = (conv_in_bytes - conv_out_bytes) / (1024 ** 3)
        ratio_pct = (conv_out_bytes / conv_in_bytes * 100.0) if conv_in_bytes else 100.0

        if pbar is not None:
            delta = proc_in_bytes - last_pbar_bytes
            if delta > 0:
                pbar.update(delta)
                last_pbar_bytes = proc_in_bytes
            pbar.set_postfix_str(
                f"{mb_s:.2f} MB/s | {files_s:.1f} f/s | {done_files}/{total_files} | "
                f"conv={converted} skip={skipped} err={len(errors)} | saved={saved_gb:.2f}GiB ({ratio_pct:.1f}%)",
                refresh=done_files == total_files,
            )
        elif force_log or now - last_log >= LOG_INTERVAL_SEC or done_files == total_files:
            pct = (proc_in_bytes / total_in_bytes * 100.0) if total_in_bytes else 100.0
            rem_bytes = max(total_in_bytes - proc_in_bytes, 0)
            eta_s = (rem_bytes / (active_in_bytes / elapsed)) if active_in_bytes > 0 else 0.0
            print(
                f"[{pct:5.1f}%] {done_files}/{total_files} | {mb_s:.2f} MB/s | {files_s:.1f} f/s | "
                f"conv={converted} skip={skipped} err={len(errors)} | saved={saved_gb:.2f} GiB ({ratio_pct:.1f}%) | eta={eta_s:.0f}s",
                flush=True,
            )
            last_log = now

    def _record_result(res: dict, log_large: bool = False) -> None:
        nonlocal done_files, converted, skipped, proc_in_bytes, conv_in_bytes, conv_out_bytes, skip_bytes
        done_files += 1
        in_b = res["in_bytes"]
        out_b = res["out_bytes"]
        status = res["status"]
        if status == "converted":
            converted += 1
            conv_in_bytes += in_b
            conv_out_bytes += out_b
            if log_large:
                dt = res.get("elapsed_s", 0.0)
                staged_tag = "staged" if res.get("staged") else "direct"
                print(
                    f"[DONE] {res['file']}: {in_b / (1024 ** 3):.2f} GiB -> "
                    f"{out_b / (1024 ** 2):.1f} MiB in {dt:.1f}s ({staged_tag})",
                    flush=True,
                )
        elif status == "skipped":
            skipped += 1
            skip_bytes += in_b
        else:
            err_msg = f"{res['file']}: {res['error']}"
            if len(errors) < 5 or log_large:
                print(f"\n[ERROR] {err_msg}", flush=True)
            errors.append(err_msg)
        proc_in_bytes += in_b
        _refresh_progress(force_log=log_large)

    print(
        f"Scanning {total_files} Step 5 files ({total_in_bytes / (1024 ** 3):.2f} GiB) "
        f"with {PRECHECK_WORKERS} threads...",
        flush=True,
    )

    pending_files: list[tuple[str, int]] = []
    if all_files:
        with ThreadPoolExecutor(max_workers=min(PRECHECK_WORKERS, len(all_files))) as pool:
            fut_to_task = {pool.submit(_is_compact_parquet_fast, path, sz): (path, sz) for path, sz in all_files}
            for fut in as_completed(fut_to_task):
                path, sz = fut_to_task[fut]
                if fut.result():
                    done_files += 1
                    skipped += 1
                    skip_bytes += sz
                    proc_in_bytes += sz
                    _refresh_progress()
                else:
                    pending_files.append((path, sz))
    pending_files.sort(key=lambda x: x[1])

    small_tasks = [t for t in pending_files if t[1] < SMALL_THRESHOLD]
    medium_tasks = [t for t in pending_files if SMALL_THRESHOLD <= t[1] < MEDIUM_THRESHOLD]
    large_tasks = [t for t in pending_files if MEDIUM_THRESHOLD <= t[1] < XLARGE_THRESHOLD]
    xlarge_tasks = [t for t in pending_files if t[1] >= XLARGE_THRESHOLD]

    mem_total = _get_mem_total_bytes()
    mem_desc = f"{mem_total / (1024 ** 3):.1f} GiB" if mem_total else "unknown RAM"
    print(
        f"Host: {mem_desc}, {_RUNTIME_CFG['cpu_count']} CPUs | "
        f"Skipped {skipped} already-compact ({skip_bytes / (1024 ** 3):.2f} GiB) in {time.time() - t0:.1f}s | "
        f"remaining={len(pending_files)}: small(<50MiB)={len(small_tasks)} ({SMALL_WORKERS}w), "
        f"med(50-250MiB)={len(medium_tasks)} ({MEDIUM_WORKERS}w), "
        f"large(250MiB-10GiB)={len(large_tasks)} ({LARGE_WORKERS}w), "
        f"xlarge(>=10GiB)={len(xlarge_tasks)} ({XLARGE_WORKERS}w)",
        flush=True,
    )
    mp_ctx = multiprocessing.get_context("fork")

    def _run_wave(tasks: list[tuple[str, int]], n_workers: int, allow_solo_retry: bool = True, log_large: bool = False) -> None:
        if not tasks:
            return
        actual_workers = min(n_workers, len(tasks))
        arrow_threads = max(1, _RUNTIME_CFG["cpu_count"] // actual_workers)
        wave_rss_limit = WORKER_RSS_LIMIT_BYTES
        if actual_workers == 1 and mem_total is not None:
            wave_rss_limit = max(WORKER_RSS_LIMIT_BYTES, int(mem_total * 0.78))
        task_q = mp_ctx.Queue()
        for task in tasks:
            task_q.put(task)
        for _ in range(actual_workers):
            task_q.put(None)

        procs = []
        parent_conns = {}
        child_conns = []
        for _ in range(actual_workers):
            parent_c, child_c = mp_ctx.Pipe(duplex=False)
            p = mp_ctx.Process(
                target=_worker_loop,
                args=(task_q, child_c, STEP5_STAGE_DIR, arrow_threads, wave_rss_limit),
            )
            p.start()
            child_c.close()
            procs.append(p)
            parent_conns[p.pid] = parent_c
            child_conns.append(child_c)

        remaining = len(tasks)
        in_flight: dict[int, tuple[str, int]] = {}
        finished_paths: set[str] = set()
        retired_pids: set[int] = set()
        lost_items: list[tuple[tuple[str, int], str]] = []
        proc_by_pid = {p.pid: p for p in procs}

        def _handle_msg(msg) -> None:
            nonlocal remaining
            if msg[0] == "start":
                _, pid, task = msg
                in_flight[pid] = task
                if log_large:
                    print(
                        f"[START] pid={pid} {os.path.basename(task[0])} "
                        f"({task[1] / (1024 ** 3):.2f} GiB, arrow_threads={arrow_threads})",
                        flush=True,
                    )
            elif msg[0] == "done":
                _, pid, drive_path, res = msg
                in_flight.pop(pid, None)
                if drive_path not in finished_paths:
                    finished_paths.add(drive_path)
                    _record_result(res, log_large=log_large)
                    remaining -= 1

        def _drain_conn(conn) -> bool:
            while True:
                try:
                    if not conn.poll(0):
                        return False
                    _handle_msg(conn.recv())
                except EOFError:
                    return True

        try:
            while remaining > 0:
                active_conns = [c for pid, c in parent_conns.items() if pid not in retired_pids]
                if active_conns:
                    for conn in _mp_wait(active_conns, timeout=0.5):
                        _drain_conn(conn)

                for pid, p in proc_by_pid.items():
                    if pid in retired_pids or p.is_alive():
                        continue
                    p.join(timeout=1)
                    conn = parent_conns.get(pid)
                    if conn is not None:
                        _drain_conn(conn)
                    retired_pids.add(pid)
                    lost_task = in_flight.pop(pid, None)
                    exit_desc = _format_exitcode(p.exitcode)
                    if lost_task is not None or (p.exitcode not in (0, None)):
                        _cleanup_dead_worker_temps(pid, lost_task[0] if lost_task is not None else None)
                    if lost_task is not None and lost_task[0] not in finished_paths:
                        finished_paths.add(lost_task[0])
                        remaining -= 1
                        lost_items.append((lost_task, exit_desc))
                        print(
                            f"\n[WARN] Worker pid={pid} exited unexpectedly ({exit_desc}) "
                            f"while processing {os.path.basename(lost_task[0])}",
                            flush=True,
                        )

                if len(retired_pids) == len(procs) and remaining > 0:
                    while True:
                        try:
                            q_item = task_q.get_nowait()
                        except _queue.Empty:
                            break
                        if q_item is not None and q_item[0] not in finished_paths:
                            finished_paths.add(q_item[0])
                            remaining -= 1
                            lost_items.append((q_item, "no live workers remaining"))
                    for t in tasks:
                        if t[0] not in finished_paths:
                            finished_paths.add(t[0])
                            remaining -= 1
                            lost_items.append((t, "worker exited before reporting task start"))
                    break
        finally:
            for p in procs:
                p.join(timeout=5)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=2)
            for conn in parent_conns.values():
                with contextlib.suppress(Exception):
                    conn.close()
            for conn in child_conns:
                with contextlib.suppress(Exception):
                    conn.close()
            with contextlib.suppress(Exception):
                task_q.close()
                task_q.cancel_join_thread()

        for lost_task, exit_desc in lost_items:
            fname = os.path.basename(lost_task[0])
            if allow_solo_retry and actual_workers > 1:
                print(f"[INFO] Retrying {fname} solo (1 worker) after worker crash ({exit_desc})...", flush=True)
                _wait_for_mem()
                _run_wave([lost_task], n_workers=1, allow_solo_retry=False, log_large=log_large)
            else:
                _record_result({
                    "file": fname,
                    "status": "error",
                    "in_bytes": lost_task[1],
                    "out_bytes": lost_task[1],
                    "error": f"Worker exited unexpectedly ({exit_desc})",
                }, log_large=log_large)

    def _run_phase(
        phase_name: str,
        tasks: list[tuple[str, int]],
        n_workers: int,
        recycle_every: int,
        log_large: bool = False,
    ) -> None:
        if not tasks:
            return
        print(
            f"Starting {phase_name} phase ({len(tasks)} files, {n_workers} workers, recycle={recycle_every})...",
            flush=True,
        )
        wave_size = max(1, n_workers * recycle_every)
        for start in range(0, len(tasks), wave_size):
            _run_wave(tasks[start : start + wave_size], n_workers, log_large=log_large)

    try:
        _run_phase("small", small_tasks, SMALL_WORKERS, SMALL_RECYCLE)
        _run_phase("medium", medium_tasks, MEDIUM_WORKERS, MEDIUM_RECYCLE)
        _run_phase("large", large_tasks, LARGE_WORKERS, 1, log_large=True)
        _run_phase("xlarge", xlarge_tasks, XLARGE_WORKERS, 1, log_large=True)
    finally:
        if pbar is not None:
            pbar.close()
        shutil.rmtree(STEP5_STAGE_DIR, ignore_errors=True)

    elapsed = max(time.time() - t0, 1e-6)
    print(
        f"Done in {elapsed:.1f}s | converted={converted}, skipped={skipped}, errors={len(errors)} | "
        f"{conv_in_bytes / (1024 ** 3):.2f} GiB -> {conv_out_bytes / (1024 ** 3):.2f} GiB "
        f"({(conv_in_bytes - conv_out_bytes) / (1024 ** 3):.2f} GiB saved)",
        flush=True,
    )

    if errors:
        print("Sample errors:", errors[:10], flush=True)
        raise RuntimeError(f"{len(errors)} files failed verification/conversion; originals preserved, re-run cell to resume.")

    if FLUSH_AFTER_CONVERT:
        from google.colab import drive

        drive.flush_and_unmount()
        print("Drive flushed and unmounted.", flush=True)


if __name__ == "__main__":
    main()
