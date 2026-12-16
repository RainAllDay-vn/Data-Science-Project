# End-to-End Pipeline Sample Dataset (10 Repositories)

This directory contains 10 concrete, non-empty repositories traced through the complete **Step 5 &rarr; Step 6 &rarr; Step 7** Data Science pipeline.

Every repository is converted into formatted, readable JSON files with indentation, allowing you to directly inspect how tasks transform from raw issues into fine-tuning triples.

---

## 1. Funnel Summary Table

| Repository | Step 5 Input (Tasks) | Step 5 Output (Pairs) | Step 6 Output (Mined) | Step 7 Output (Filtered) | Retention (S6 &rarr; S7) | Key Characteristics |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`nodejs-wheel`** | 9 | 15 | 15 | **5** | 33.3% | Pruned 10 false negatives |
| **`defusedcsv`** | 2 | 6 | 6 | **5** | 83.3% | Security sanitization fixes |
| **`broadcaster`** | 8 | 7 | 7 | **7** | 100.0% | ASGI event broadcasting |
| **`universal-startfile`**| 2 | 4 | 4 | **4** | 100.0% | File opener utility |
| **`asciitree`** | 2 | 4 | 4 | **4** | 100.0% | Tree rendering library |
| **`sphinx-prompt`** | 6 | 4 | 4 | **4** | 100.0% | Sphinx doc extension |
| **`base58`** | 7 | 5 | 5 | **5** | 100.0% | Bitcoin base58 encoding |
| **`easydict`** | 3 | 3 | 3 | **3** | 100.0% | Dictionary attribute access |
| **`pytest-httpserver`** | 17 | 2 | 2 | **2** | 100.0% | Pytest test HTTP server |
| **`python-readchar`** | 8 | 2 | 2 | **2** | 100.0% | Keyboard character reader |

---

## 2. Directory Layout

You can browse the data in two convenient ways:

### Option A: Browse by Pipeline Stage Folders
* **Step 5 Input (Raw Issue & Patch tasks):** `step5_input/<repo>-task-instances.json`
* **Step 5 Output (AST Candidate pairs):** `step5_output/<repo>-pairs.json`
* **Step 6 Output (CodeBERT Mined hard negatives):** `step6_output/<repo>-mined.json`
* **Step 7 Output (Filtered clean triples):** `step7_output/<repo>-filtered.json`

### Option B: Browse by Repository Folders
Inside each repo folder (`asciitree/`, `broadcaster/`, etc.):
* `step5_input_task_instances.json`
* `step5_output_candidate_pairs.json`
* `step6_output_mined_triples.json`
* `step7_output_filtered_dataset.json`
* `repo_summary.json`

---

## 3. Schema Evolution Across Steps

```
[Step 5 Input: Task Instances]
  ├── repo: "defusedcsv"
  ├── problem_statement: "BOM causing issues in csv export..."
  └── patch: "diff --git a/defusedcsv.py ...\n+ if bom: ..."
       │
       ▼ (AST Mapping & Candidate Extraction)
[Step 5 Output: Candidate Pairs]
  ├── query: Problem statement
  ├── positive_code: Exact modified function AST block
  ├── positive_id: Function name / path
  └── negative_codes: All other untouched functions in repo
       │
       ▼ (CodeBERT Dense Retrieval & Hard Negative Mining)
[Step 6 Output: Mined Triples]
  ├── positive_code_score & positive_code_rank
  ├── negative_codes: Top hard-negative functions ranked by cosine similarity
  └── negative_code_scores & negative_code_rank
       │
       ▼ (Quality & False-Negative Filtering)
[Step 7 Output: Filtered Training Dataset]
  └── High-confidence (Query, Positive, Hard Negatives) triples ready for fine-tuning
```
