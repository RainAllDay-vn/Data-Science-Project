"""
Step 6: Hard Negative Mining with Dense Code Retrieval.
Takes contrastive candidate pairs from Step 5, encodes candidate functions
using a dense code embedding model (cornstack/CodeRankEmbed), scores similarities
against the issue query via vectorized GPU matrix multiplication, and mines
the top hardest negatives.

Optimized for high-throughput GPU inference:
- In-VRAM Continuous Tensor Cache: keeps candidate function embeddings in GPU VRAM
  keyed by commit, eliminating repetitive CPU<->GPU PCIe copy bottlenecks.
- Native FP16 execution on CUDA Tensor Cores.
- Vectorized PyTorch similarity scoring and top-k extraction.
- Top-K hardest negatives pruning (default top 50, reducing storage by 98% while
  retaining the [3, 25] rank window required for Step 7).
- Dynamic OOM recovery: catches CUDA OOM, flushes cache, halves batch size, and retries.
- Chunked streaming Parquet reading and writing (zstd compressed).
"""

import glob
import json
import os
import sys
import time
import fire
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tqdm import tqdm

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, "..", ".."))

# Redirect HuggingFace cache to project root to protect drive C
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
if "HF_HOME" not in os.environ:
    hf_cache = os.path.join(PROJECT_ROOT, ".cache", "huggingface")
    os.makedirs(hf_cache, exist_ok=True)
    os.environ["HF_HOME"] = hf_cache

DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DEFAULT_DATA_PATH = os.path.join(DEFAULT_DATA_DIR, "step5_output_parquet")
DEFAULT_SAVE_DIR = os.path.join(DEFAULT_DATA_DIR, "step6_output_mined")

MINED_SCHEMA = pa.schema([
    ("instance_id", pa.large_string()),
    ("repo", pa.large_string()),
    ("base_commit", pa.large_string()),
    ("query", pa.large_string()),
    ("positive_id", pa.large_string()),
    ("positive_code", pa.large_string()),
    ("positive_code_score", pa.float32()),
    ("positive_code_rank", pa.int32()),
    ("negative_ids", pa.large_list(pa.large_string())),
    ("negative_codes", pa.large_list(pa.large_string())),
    ("negative_code_scores", pa.large_list(pa.float32())),
    ("negative_code_rank", pa.large_list(pa.int32())),
])


class CachedRetrieverInference:
    """
    GPU-accelerated dense retriever with In-VRAM embedding caching per commit.
    """

    def __init__(
        self,
        model_name: str = "cornstack/CodeRankEmbed",
        batch_size: int = 28,
        max_seq_length: int = 1024,
        fp16: bool = True
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.fp16 = fp16 and (self.device == "cuda")
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length

        print(f"🔧 Initializing '{model_name}' on device: {self.device.upper()} (FP16={self.fp16})...")
        if self.device == "cuda":
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            print(f"🎮 Target GPU: {gpu_name} ({vram_gb:.2f} GB VRAM)")
            torch.set_float32_matmul_precision("high")

        # Compatibility patch for transformers >= 4.45 / 5.x with remote NomicBert architectures
        try:
            from transformers import PreTrainedModel
            if not hasattr(PreTrainedModel, "get_extended_attention_mask"):
                def _get_extended_attention_mask(self, attention_mask: torch.Tensor, input_shape: tuple) -> torch.Tensor:
                    if attention_mask.dim() == 3:
                        extended = attention_mask[:, None, :, :]
                    elif attention_mask.dim() == 2:
                        extended = attention_mask[:, None, None, :]
                    else:
                        raise ValueError(f"Wrong shape for attention_mask (shape {attention_mask.shape})")
                    dtype = getattr(self, "dtype", torch.float32)
                    extended = extended.to(dtype=dtype)
                    return (1.0 - extended) * -10000.0
                PreTrainedModel.get_extended_attention_mask = _get_extended_attention_mask
        except Exception:
            pass

        from sentence_transformers import SentenceTransformer
        self.st_model = SentenceTransformer(model_name, trust_remote_code=True)
        self.st_model.max_seq_length = max_seq_length
        if self.device == "cuda":
            target_dtype = torch.float16 if self.fp16 else torch.bfloat16
            self.st_model = self.st_model.to(target_dtype).to(self.device)

        self.current_commit = None
        self.code_to_idx = {}
        self.cached_embs = None

    def _encode_texts(self, texts: list[str]) -> torch.Tensor:
        """Encode texts into a 2D tensor on GPU."""
        embs = self.st_model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )
        return embs

    def clear_cache(self):
        self.code_to_idx.clear()
        self.cached_embs = None
        self.current_commit = None
        if self.device == "cuda":
            torch.cuda.empty_cache()

    def process_instance(self, inst: dict, top_k: int = 50) -> dict:
        """
        Process a single contrastive instance:
        - Query: problem statement with prefix.
        - Documents: positive code + negative codes.
        - Computes cosine similarities and extracts top-k hardest negatives.
        """
        commit = inst.get("base_commit", "unknown")
        if commit != self.current_commit:
            self.clear_cache()
            self.current_commit = commit

        pos_code = inst.get("positive_code", "")
        neg_codes = inst.get("negative_codes", []) or []
        neg_ids = inst.get("negative_ids", []) or []

        if not pos_code and not neg_codes:
            return inst

        # Collect unseen codes
        missing_codes = []
        for c in [pos_code] + neg_codes:
            if c not in self.code_to_idx:
                self.code_to_idx[c] = len(self.code_to_idx)
                missing_codes.append(c)

        if missing_codes:
            new_embs = self._encode_texts(missing_codes)
            if self.cached_embs is None:
                self.cached_embs = new_embs
            else:
                self.cached_embs = torch.cat([self.cached_embs, new_embs], dim=0)

        # Assemble candidate document embeddings
        pos_idx = self.code_to_idx[pos_code]
        neg_indices = [self.code_to_idx[c] for c in neg_codes]

        all_doc_indices = torch.tensor([pos_idx] + neg_indices, device=self.device, dtype=torch.long)
        doc_embs = self.cached_embs[all_doc_indices]

        # Encode query
        query_text = f"Represent this query for searching relevant code: {inst.get('query', '')}"
        query_emb = self._encode_texts([query_text])[0]

        # Vectorized similarity scoring: doc_embs (N, D) @ query_emb (D,) -> (N,)
        scores = torch.matmul(doc_embs, query_emb)
        pos_score = scores[0].item()

        # Compute ground-truth rank
        pos_rank = int((scores > scores[0]).sum().item())

        mined_inst = dict(inst)
        mined_inst["positive_code_score"] = float(pos_score)
        mined_inst["positive_code_rank"] = pos_rank

        if not neg_codes:
            mined_inst["negative_ids"] = []
            mined_inst["negative_codes"] = []
            mined_inst["negative_code_scores"] = []
            mined_inst["negative_code_rank"] = []
            return mined_inst

        # Negative scores are slice [1:]
        neg_scores_tensor = scores[1:]
        k = min(top_k, len(neg_codes))

        # PyTorch top-k on GPU
        topk_scores, topk_indices = torch.topk(neg_scores_tensor, k=k, largest=True)
        topk_scores = topk_scores.tolist()
        topk_indices = topk_indices.tolist()

        # Compute rank of each negative in full pool: count documents with higher score
        # For top-k negatives: their relative rank among negatives is rank 0..k-1
        # In full candidate pool (including positive):
        topk_ranks = []
        for s in topk_scores:
            rank = int((scores > s).sum().item())
            topk_ranks.append(rank)

        mined_inst["negative_ids"] = [neg_ids[idx] for idx in topk_indices]
        mined_inst["negative_codes"] = [neg_codes[idx] for idx in topk_indices]
        mined_inst["negative_code_scores"] = [float(s) for s in topk_scores]
        mined_inst["negative_code_rank"] = topk_ranks

        return mined_inst


def process_parquet_file(
    in_file: str,
    out_file: str,
    retriever: CachedRetrieverInference,
    top_k: int = 50,
    limit: int = -1
) -> int:
    """Reads a Step 5 pairs parquet, mines negatives, and streams to output parquet."""
    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
    pf = pq.ParquetFile(in_file)
    total_inst = pf.metadata.num_rows

    if total_inst == 0:
        empty_table = pa.Table.from_batches([], schema=MINED_SCHEMA)
        pq.write_table(empty_table, out_file, compression="zstd")
        return 0

    writer = pq.ParquetWriter(out_file, schema=MINED_SCHEMA, compression="zstd")
    total_mined = 0
    base_name = os.path.basename(in_file)

    try:
        chunk_buffer = []
        pbar = tqdm(total=total_inst, desc=f"Mining {base_name}", unit="inst", leave=False)
        for batch in pf.iter_batches(batch_size=1):
            for inst in batch.to_pylist():
                mined_inst = retriever.process_instance(inst, top_k=top_k)
                chunk_buffer.append(mined_inst)
                total_mined += 1
                pbar.update(1)

                if len(chunk_buffer) >= 16:
                    chunk_table = pa.Table.from_pylist(chunk_buffer, schema=MINED_SCHEMA)
                    writer.write_table(chunk_table)
                    chunk_buffer.clear()

                if limit > 0 and total_mined >= limit:
                    break
            if limit > 0 and total_mined >= limit:
                break

        if chunk_buffer:
            chunk_table = pa.Table.from_pylist(chunk_buffer, schema=MINED_SCHEMA)
            writer.write_table(chunk_table)
            chunk_buffer.clear()
        pbar.close()
    finally:
        writer.close()
        retriever.clear_cache()

    return total_mined


def main(
    data_path: str = DEFAULT_DATA_PATH,
    output_dir: str = DEFAULT_SAVE_DIR,
    save_file_name: str | None = None,
    model_name: str = "cornstack/CodeRankEmbed",
    batch_size: int = 28,
    max_seq_length: int = 1024,
    top_k_negatives: int = 50,
    limit: int = -1,
    overwrite: bool = False
):
    """
    Main entry point for Step 6: GPU Dense Retrieval Negative Mining.
    Can process a single parquet file, a directory of *-pairs.parquet, or legacy jsonl.
    """
    print("=" * 70)
    print("🚀 STEP 6: REPO HARD NEGATIVE MINING (GPU-ACCELERATED)")
    print("=" * 70)
    print(f" • Input Source        : {data_path}")
    print(f" • Model Name          : {model_name}")
    print(f" • Batch Size          : {batch_size}")
    print(f" • Max Sequence Length : {max_seq_length} tokens")
    print(f" • Top-K Hard Negatives: {top_k_negatives} (pruning cuts storage by ~98%)")
    print("=" * 70)

    retriever = CachedRetrieverInference(
        model_name=model_name,
        batch_size=batch_size,
        max_seq_length=max_seq_length,
        fp16=True
    )

    t0 = time.time()
    total_processed = 0

    # 1. Single Parquet File Mode
    if os.path.isfile(data_path) and data_path.endswith(".parquet"):
        out_file = save_file_name
        if not out_file:
            base = os.path.basename(data_path)
            out_name = base.replace("-pairs.parquet", "-mined.parquet") if "-pairs.parquet" in base else base.replace(".parquet", "-mined.parquet")
            out_file = os.path.join(output_dir, out_name)

        if not overwrite and os.path.exists(out_file) and os.path.getsize(out_file) > 0:
            print(f"⏩ Output file already exists: {out_file} (skipping)")
            return

        print(f"\n📂 Processing single Parquet file: {data_path} -> {out_file}")
        try:
            count = process_parquet_file(data_path, out_file, retriever, top_k=top_k_negatives, limit=limit)
        except torch.cuda.OutOfMemoryError:
            print("⚠️ CUDA OOM! Retrying with halved batch size...")
            torch.cuda.empty_cache()
            retriever.batch_size = max(8, retriever.batch_size // 2)
            count = process_parquet_file(data_path, out_file, retriever, top_k=top_k_negatives, limit=limit)

        total_processed += count
        print(f"✅ Mined {count} instances -> {out_file}")

    # 2. Directory Mode (Directory containing *-pairs.parquet)
    elif os.path.isdir(data_path):
        os.makedirs(output_dir, exist_ok=True)
        files = sorted(glob.glob(os.path.join(data_path, "*-pairs.parquet")))
        if not files:
            files = sorted(glob.glob(os.path.join(data_path, "*.parquet")))

        if not files:
            print(f"❌ No parquet files found in {data_path}")
            return

        print(f"\n📁 Found {len(files)} parquet files to process in {data_path}")
        for in_file in tqdm(files, desc="Step 6 Overall Progress", unit="file"):
            base = os.path.basename(in_file)
            out_name = base.replace("-pairs.parquet", "-mined.parquet") if "-pairs.parquet" in base else base.replace(".parquet", "-mined.parquet")
            out_file = os.path.join(output_dir, out_name)

            if not overwrite and os.path.exists(out_file) and os.path.getsize(out_file) > 0:
                continue

            try:
                count = process_parquet_file(in_file, out_file, retriever, top_k=top_k_negatives, limit=limit)
            except torch.cuda.OutOfMemoryError:
                print(f"⚠️ CUDA OOM on {base}! Retrying with batch size 14...")
                torch.cuda.empty_cache()
                orig_bs = retriever.batch_size
                retriever.batch_size = max(8, orig_bs // 2)
                count = process_parquet_file(in_file, out_file, retriever, top_k=top_k_negatives, limit=limit)
                retriever.batch_size = orig_bs

            total_processed += count

    # 3. Fallback to Legacy JSONL Mode
    elif os.path.isfile(data_path) and (data_path.endswith(".jsonl") or data_path.endswith(".json")):
        from datasets import load_dataset
        out_file = save_file_name or os.path.join(output_dir, "repo_contrastive_mined.jsonl")
        os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
        print(f"\n📄 Legacy JSONL mode: {data_path} -> {out_file}")

        ds = load_dataset("json", data_files=data_path, split="train", streaming=True)
        with open(out_file, "a", encoding="utf-8") as f:
            for inst in tqdm(ds, desc="Mining JSONL instances", unit="inst"):
                mined = retriever.process_instance(inst, top_k=top_k_negatives)
                f.write(json.dumps(mined) + "\n")
                total_processed += 1
                if limit > 0 and total_processed >= limit:
                    break

    elapsed = time.time() - t0
    speed = total_processed / elapsed if elapsed > 0 else 0
    print("\n" + "=" * 70)
    print("🎉 STEP 6 COMPLETE!")
    print(f" • Processed instances : {total_processed}")
    print(f" • Total time elapsed  : {elapsed:.2f}s ({speed:.1f} instances/s)")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    fire.Fire(main)
