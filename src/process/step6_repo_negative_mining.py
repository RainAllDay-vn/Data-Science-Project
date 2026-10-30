import os
import sys
import json
import fire
import torch
from tqdm import tqdm
from datasets import load_dataset
from beir.retrieval.search.dense import DenseRetrievalExactSearch as DRES
from beir.retrieval.evaluation import EvaluateRetrieval
from beir.retrieval import models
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

class RetrieverInference:
    def __init__(self, file_name, batch_size=16):
        contrast_encoder = models.SentenceBERT()
        st_model = SentenceTransformer("cornstack/CodeRankEmbed", trust_remote_code=True).to(torch.bfloat16)
        st_model.max_seq_length = 1024
        contrast_encoder.q_model = st_model
        contrast_encoder.doc_model = st_model
        model = DRES(contrast_encoder, batch_size=batch_size, corpus_chunk_size=512*9999)
        self.retriever = EvaluateRetrieval(model, score_function="dot", k_values=[100])
        self.file_name = file_name
        
    def __call__(self, inst):
        queries = {'query_0': f'Represent this query for searching relevant code: {inst["query"]}', 'dummy': 'dummy'}
        corpus = {}
        
        for i, doc in enumerate(inst['negative_codes']):
            corpus[f'doc_{i}'] = {
                "title": "",
                "text": doc
            }
        
        corpus['doc_gt'] = {"title": "", "text": inst['positive_code']}

        results = self.retriever.retrieve(corpus, queries)
        
        if 'doc_gt' not in results['query_0']:
            inst['positive_code_score'] = 0
            inst['positive_code_rank'] = 99999
            sorted_res = []
        else:
            sorted_res = [(inst['positive_code'], 'doc_gt', results['query_0']['doc_gt'])]
        
        for doc_id in results['query_0'].keys():
            if doc_id != 'doc_gt':
                idx = doc_id.split('_')[-1]
                sorted_res.append((inst['negative_codes'][int(idx)], doc_id, results['query_0'][doc_id]))
                
        sorted_res = sorted(sorted_res, key=lambda x: x[2], reverse=True)       
        inst['negative_codes'] = []
        inst['negative_ids'] = []
        inst['negative_code_scores'] = []
        inst['negative_code_rank'] = []
        for i, x in enumerate(sorted_res):
            if x[1] != 'doc_gt':
                inst['negative_codes'].append(x[0])
                inst['negative_ids'].append(x[1])
                inst['negative_code_scores'].append(x[2])
                inst['negative_code_rank'].append(i)
            else:
                inst['positive_code_score'] = x[2]
                inst['positive_code_rank'] = i
        
        with open(self.file_name, 'a', encoding='utf-8') as f:
            f.write(json.dumps(inst) + '\n')
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

def main(
    data_path=DEFAULT_DATA_PATH,
    batch_size=16,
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
    
    inference = RetrieverInference(save_file_name, batch_size=batch_size)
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