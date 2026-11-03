#!/usr/bin/env python3
"""Verify-and-convert bridge for dataset producers.

Producers write JSONL exactly as they always have. This module then
verifies every line against a conversion spec (byte-identical
``row_to_jsonl(json_to_row(line)) == line`` round trip) and only converts
the file to Parquet if every line passes. On any failure the JSONL is
left untouched so the legacy workflow keeps working.

Public API
----------
verify_jsonl(spec, jsonl_path) -> list[int]
    1-based line numbers failing the round trip (encoding errors or
    byte-inequality).
jsonl_to_parquet(spec, jsonl_path, parquet_path)
    Batched JSONL -> Parquet conversion (call only after verify_jsonl
    returned an empty list).
verify_and_convert(spec, jsonl_path, parquet_path) -> list[int]
    Convenience: verify, convert on success, return failed lines.
"""

from __future__ import annotations

import sys

import pyarrow as pa
import pyarrow.parquet as pq

from log_conversion_base import ROW_GROUP_SIZE, clean_line

__all__ = ["verify_jsonl", "jsonl_to_parquet", "verify_and_convert"]


def _lines(jsonl_path):
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for raw in f:
            if not raw.strip():
                continue
            yield clean_line(raw)


def verify_jsonl(spec, jsonl_path):
    """Return the 1-based line numbers that fail the byte-identical round trip."""
    failed = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for i, raw in enumerate(f, 1):
            if not raw.strip():
                continue
            line = clean_line(raw)
            try:
                if spec.row_to_jsonl(spec.json_to_row(line)) != line:
                    failed.append(i)
            except Exception:
                failed.append(i)
    return failed


def jsonl_to_parquet(spec, jsonl_path, parquet_path):
    """Batched JSONL -> Parquet conversion with the spec's schema."""
    batch = []
    with pq.ParquetWriter(
            parquet_path, spec.SCHEMA,
            compression="zstd", compression_level=3,
        ) as writer:
        for line in _lines(jsonl_path):
            batch.append(spec.json_to_row(line))
            if len(batch) >= ROW_GROUP_SIZE:
                writer.write_table(
                    pa.Table.from_pylist(batch, schema=spec.SCHEMA))
                batch.clear()
        if batch:
            writer.write_table(
                pa.Table.from_pylist(batch, schema=spec.SCHEMA))


def verify_and_convert(spec, jsonl_path, parquet_path):
    """Verify the JSONL, convert to Parquet on success, return failed lines."""
    failed = verify_jsonl(spec, jsonl_path)
    if failed:
        return failed
    jsonl_to_parquet(spec, jsonl_path, parquet_path)
    return []


if __name__ == "__main__":  # pragma: no cover
    sys.exit("producer_bridge is a library module, import it instead")
