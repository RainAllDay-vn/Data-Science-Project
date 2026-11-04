## 1. `get_train_by_repo.py`

Clones each repository at its pull request `base_commit`, traverses the codebase using Python Abstract Syntax Trees (AST) to index all functions and classes, and maps the PR's unified diff patch against function boundaries. Functions modified by the patch become **positive targets**, while all other functions in the codebase form the **candidate negative pool**.

### Input
* **Sample Input Entry** (from `SWE_PRS_FT_DATASET.jsonl`):
```json
{
  "instance_id": "boto__boto3-4863",
  "repo": "boto/boto3",
  "pull_number": 4863,
  "base_commit": "c0c0756bdd5154d1261479348fa06831189f1858",
  "issue_numbers": [
    "4860"
  ],
  "patch": "diff --git a/boto3/session.py b/boto3/session.py\n--- a/boto3/session.py\n+++ b/boto3/session.py\n@@ -382,6 +382,8 @@ def get_credentials(self):\n+        if creds.is_expired():\n+            creds.refresh()\n         return creds\n",
  "problem_statement": "Credential refresh failure on expiration\nWhen client sessions retain credentials past expiration, API calls fail instead of refreshing credentials automatically.",
  "hints_text": "We should check `creds.is_expired()` before returning credentials from `get_credentials()`.",
  "created_at": "2026-10-24T23:00:33Z"
}
```

### Output
* **File Path**: `repo_contrastive_premined.jsonl` *(or custom `--save_file_name`)*
```json
{
  "instance_id": "boto__boto3-4863",
  "repo": "boto/boto3",
  "base_commit": "c0c0756bdd5154d1261479348fa06831189f1858",
  "query": "Credential refresh failure on expiration\nWhen client sessions retain credentials past expiration, API calls fail instead of refreshing credentials automatically.",
  "positive_id": "boto3/session.py/Session/get_credentials",
  "positive_code": "boto3/session.py/Session/get_credentials\nclass Session:\n    def get_credentials(self):\n        \"\"\"Return the botocore credentials object.\"\"\"\n        if self._credentials is None:\n            self._credentials = self._session.get_credentials()\n        return self._credentials",
  "negative_ids": [
    "boto3/compat.py/wraps",
    "boto3/resources/factory.py/ResourceFactory/create_resource",
    "boto3/utils.py/import_module"
  ],
  "negative_codes": [
    "boto3/compat.py/wraps\ndef wraps(f):\n    return functools.wraps(f)",
    "boto3/resources/factory.py/ResourceFactory/create_resource\nclass ResourceFactory:\n    def create_resource(self, resource_name, ...):\n        ...",
    "boto3/utils.py/import_module\ndef import_module(name):\n    return importlib.import_module(name)"
  ]
}
```

### Process

* **General**:
```mermaid
flowchart TD
    A["SWE_PRS_FT_DATASET.jsonl"] --> B["Clone Repo at PR commit"]
    B --> C["Parse with AST"]
    C --> D["Parse patch diff"]
    D --> E["Split Functions into Positive vs. Negative Functions"]
    E --> F["Save as epo_contrastive_premined.jsonl"]
```

## 2. `repo_negative_mining.py`

Scores and ranks all candidate negative functions against the issue query using a dense code embedding model (`cornstack/CodeRankEmbed`) with BEIR. Extracts the top-100 hardest negative functions (functions semantically similar to the issue query but not part of the ground-truth fix) and records the similarity score and rank of the ground-truth positive function.

### Input
* **Sample Input Entry** (from `repo_contrastive_premined.jsonl`):
```json
{
  "instance_id": "boto__boto3-4863",
  "repo": "boto/boto3",
  "base_commit": "c0c0756bdd5154d1261479348fa06831189f1858",
  "query": "Credential refresh failure on expiration\nWhen client sessions retain credentials past expiration, API calls fail instead of refreshing credentials automatically.",
  "positive_id": "boto3/session.py/Session/get_credentials",
  "positive_code": "boto3/session.py/Session/get_credentials\nclass Session:\n    def get_credentials(self):\n        \"\"\"Return the botocore credentials object.\"\"\"\n        if self._credentials is None:\n            self._credentials = self._session.get_credentials()\n        return self._credentials",
  "negative_ids": [
    "boto3/compat.py/wraps",
    "boto3/resources/factory.py/ResourceFactory/create_resource",
    "boto3/utils.py/import_module"
  ],
  "negative_codes": [
    "boto3/compat.py/wraps\ndef wraps(f):\n    return functools.wraps(f)",
    "boto3/resources/factory.py/ResourceFactory/create_resource\nclass ResourceFactory:\n    def create_resource(self, resource_name, ...):\n        ...",
    "boto3/utils.py/import_module\ndef import_module(name):\n    return importlib.import_module(name)"
  ]
}
```

### Output
* **File Path**: `repo_contrastive_mined.jsonl`
```json
{
  "instance_id": "boto__boto3-4863",
  "repo": "boto/boto3",
  "base_commit": "c0c0756bdd5154d1261479348fa06831189f1858",
  "query": "Credential refresh failure on expiration\nWhen client sessions retain credentials past expiration, API calls fail instead of refreshing credentials automatically.",
  "positive_id": "boto3/session.py/Session/get_credentials",
  "positive_code": "boto3/session.py/Session/get_credentials\nclass Session:\n    def get_credentials(self):\n        ...",
  "positive_code_score": 142.85,
  "positive_code_rank": 3,
  "negative_ids": [
    "doc_42",
    "doc_15",
    "doc_88"
  ],
  "negative_codes": [
    "boto3/session.py/Session/get_available_subresources\n...",
    "boto3/resources/base.py/ServiceResource/meta\n...",
    "boto3/credentials.py/get_credentials_file\n..."
  ],
  "negative_code_scores": [
    148.12,
    145.30,
    141.05
  ],
  "negative_code_rank": [
    0,
    1,
    2
  ]
}
```

### Process

* **General**:
```mermaid
flowchart TD
    A["line in repo_contrastive_premined.jsonl"] --> C["Embed qery, positive_code and all negative_code"]
    C --> D["Get top 100 embeddings most similar to query embedding"]
    D --> E{"positive_code in top 100"}
    E -- yes --> E1["records positive_code_rank"]
    E -- no --> E2["set positive_code_rank = 99999"]
    E1 --> G["Append to repo_contrastive_mined.jsonl"]
    E2 --> G
```

## 3. `filter_dataset.py`

Applies quality filtering to the dense-retrieved dataset. Discards ambiguous instances where the ground-truth positive function failed to rank in the top 10. Trims the candidate negative pool to select confirmed **hard negatives** ranked between positions 3 and 25.

### Input
* **Source Files**: All shard files matching `<file_path>/<file_prefix>*.jsonl` (e.g., `repo_contrastive_mined.jsonl`).
```json
{
  "instance_id": "boto__boto3-4863",
  "repo": "boto/boto3",
  "base_commit": "c0c0756bdd5154d1261479348fa06831189f1858",
  "query": "Credential refresh failure on expiration\nWhen client sessions retain credentials past expiration, API calls fail instead of refreshing credentials automatically.",
  "positive_id": "boto3/session.py/Session/get_credentials",
  "positive_code": "boto3/session.py/Session/get_credentials\nclass Session:\n    def get_credentials(self):\n        ...",
  "positive_code_score": 142.85,
  "positive_code_rank": 2,
  "negative_ids": [
    "doc_42",
    "doc_15",
    "doc_88",
    "doc_7",
    "doc_91"
  ],
  "negative_codes": [
    "boto3/session.py/Session/get_available_subresources\n...",
    "boto3/resources/base.py/ServiceResource/meta\n...",
    "boto3/credentials.py/get_credentials_file\n...",
    "boto3/session.py/Session/client\n...",
    "boto3/utils.py/import_module\n..."
  ],
  "negative_code_scores": [
    148.12,
    145.30,
    141.05,
    139.40,
    138.10
  ],
  "negative_code_rank": [
    0,
    1,
    3,
    4,
    5
  ]
}
```

### Output
* **File Path**: `<file_path>/repo_contrastive_mined_filtered.jsonl`
```json
{
  "instance_id": "boto__boto3-4863",
  "repo": "boto/boto3",
  "base_commit": "c0c0756bdd5154d1261479348fa06831189f1858",
  "query": "Credential refresh failure on expiration\nWhen client sessions retain credentials past expiration, API calls fail instead of refreshing credentials automatically.",
  "positive_id": "boto3/session.py/Session/get_credentials",
  "positive_code": "boto3/session.py/Session/get_credentials\nclass Session:\n    def get_credentials(self):\n        ...",
  "positive_code_score": 142.85,
  "positive_code_rank": 2,
  "negative_ids": [
    "doc_88",
    "doc_7",
    "doc_91"
  ],
  "negative_codes": [
    "boto3/credentials.py/get_credentials_file\n...",
    "boto3/session.py/Session/client\n...",
    "boto3/utils.py/import_module\n..."
  ],
  "negative_code_scores": [
    141.05,
    139.40,
    138.10
  ],
  "negative_code_rank": [
    3,
    4,
    5
  ]
}
```

### Process

* **General**:
```mermaid
flowchart TD
    A["repo_contrastive_mined_*.jsonl"] --> B{"positive_code_rank in Top 10?<br/>(0 <= rank <= 10)"}
    B -- No --> Skip["Discard Instance"]
    B -- Yes --> C["Extract Negatives with rank in range(3, 26)"]
    C --> E["Save to repo_contrastive_mined_filtered.jsonl"]
```

Note:
- In the paper, the author say they use top 15 so ranks in [3,17]