import os
import sys
import json
import fire
import torch
from tqdm import tqdm
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_CURRENT_DIR, "..", ".."))
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DEFAULT_DATA_PATH = os.path.join(DEFAULT_DATA_DIR, "repo_contrastive_premined.jsonl")
DEFAULT_SAVE_PATH = os.path.join(DEFAULT_DATA_DIR, "repo_contrastive_mined.jsonl")

def count_lines(file_name, chunk_size=1024*1024):
    count = 0
    with open(file_name, 'rb') as f:
        while chunk := f.read(chunk_size):
            count += chunk.count(b'\n')
    return count

class CachedRetrieverInference:
    def __init__(self, file_name, batch_size=16, max_seq_length=1024):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.st_model = SentenceTransformer("cornstack/CodeRankEmbed", trust_remote_code=True)
        self.st_model.max_seq_length = max_seq_length
        if self.device == "cuda":
            self.st_model = self.st_model.to(torch.bfloat16).to(self.device)
        self.batch_size = batch_size
        self.file_name = file_name
        self.current_repo = None
        self.cache = {}  # {code_text: embedding_tensor}
        
    def _encode_texts(self, texts: list[str]) -> torch.Tensor:
        """Batch encode texts into 2D tensor."""
        embs = self.st_model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_tensor=True,
            normalize_embeddings=False
        )
        return embs

    def __call__(self, inst):
        repo = inst.get('repo', 'unknown')
        
        # When moving to a new repo, flush the dictionary
        if repo != self.current_repo:
            self.cache.clear()
            self.current_repo = repo
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        neg_codes = inst.get('negative_codes', [])
        pos_code = inst.get('positive_code', '')
        all_codes = [pos_code] + neg_codes

        # Find only codes not yet in the dictionary
        missing_codes = [c for c in all_codes if c not in self.cache]
        if missing_codes:
            new_embs = self._encode_texts(missing_codes)
            for c, emb in zip(missing_codes, new_embs):
                self.cache[c] = emb.detach().cpu()

        # Build document tensors and calculate similarity
        doc_embs = torch.stack([self.cache[c] for c in all_codes]).to(self.device)
        query_text = f"Represent this query for searching relevant code: {inst['query']}"
        query_emb = self._encode_texts([query_text])[0]

        scores = torch.matmul(doc_embs, query_emb).float().cpu().tolist()

        # Rank and assign scores (pos_code is index 0)
        scored_candidates = [(pos_code, "doc_gt", scores[0], True)]
        for i, neg_code in enumerate(neg_codes):
            scored_candidates.append((neg_code, f"doc_{i}", scores[i + 1], False))

        scored_candidates.sort(key=lambda x: x[2], reverse=True)

        inst['negative_codes'] = []
        inst['negative_ids'] = []
        inst['negative_code_scores'] = []
        inst['negative_code_rank'] = []

        for rank, (code, doc_id, score, is_pos) in enumerate(scored_candidates):
            if is_pos:
                inst['positive_code_score'] = score
                inst['positive_code_rank'] = rank
            else:
                inst['negative_codes'].append(code)
                inst['negative_ids'].append(doc_id)
                inst['negative_code_scores'].append(score)
                inst['negative_code_rank'].append(rank)

        with open(self.file_name, 'a', encoding='utf-8') as f:
            f.write(json.dumps(inst) + '\n')

def main(
    data_path=DEFAULT_DATA_PATH,
    batch_size=16,
    max_seq_length=1024,
    overwrite=False,
    save_file_name=DEFAULT_SAVE_PATH
):
    save_dir = os.path.dirname(os.path.abspath(save_file_name))
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    
    if overwrite and os.path.exists(save_file_name):
        os.remove(save_file_name)
    
    already_processed = 0
    if os.path.exists(save_file_name):
        already_processed = count_lines(save_file_name)

    print(f'Already processed instances: {already_processed}')
    
    inference = CachedRetrieverInference(
        save_file_name,
        batch_size=batch_size,
        max_seq_length=max_seq_length
    )
    ds = load_dataset('json', data_files=data_path, split='train', streaming=True)

    num_processed = 0
    pbar = tqdm(desc="Mining repo negatives", unit="inst")

    try:
        for inst in ds:
            num_processed += 1
            if num_processed <= already_processed:
                continue
            
            inference(inst)
            pbar.update(1)
            
    except KeyboardInterrupt:
        print("\nInterrupted by user. Safely exiting...")
        sys.exit(0)
    finally:
        pbar.close()

if __name__ == "__main__":
    fire.Fire(main)