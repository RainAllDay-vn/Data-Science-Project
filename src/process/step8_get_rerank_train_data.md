## 1. `get_rerank_train_data()`

Loads hard-negative filtered instances (`repo_contrastive_mined_filtered.jsonl`), filters out instances with insufficient negative candidates, coordinates windowed conversation construction across static or varying window sizes, generates negative label permutations for contrastive learning/DPO, partitions instances into training and evaluation sets, serializes the resulting JSONL datasets, and plots positive rank and token length distributions.

### Input
* **File Path**: `data/repo_contrastive_mined_filtered.jsonl` *(or custom `--data_path`)*

```json
{
  "instance_id": "boto__boto3-4863",
  "repo": "boto/boto3",
  "base_commit": "c0c0756bdd5154d1261479348fa06831189f1858",
  "query": "Credential refresh failure on expiration\nWhen client sessions retain credentials past expiration, API calls fail instead of refreshing credentials automatically.",
  "positive_id": "boto3/session.py/Session/get_credentials",
  "positive_code": "boto3/session.py/Session/get_credentials\nclass Session:\n    def get_credentials(self):\n        \"\"\"Return the botocore credentials object.\"\"\"\n        if self._credentials is None:\n            self._credentials = self._session.get_credentials()\n        return self._credentials",
  "positive_code_score": 142.85,
  "positive_code_rank": 2,
  "negative_ids": [
    "doc_88",
    "doc_7",
    "doc_91",
    "doc_15",
    "doc_42"
  ],
  "negative_codes": [
    "boto3/credentials.py/get_credentials_file\ndef get_credentials_file():\n    return os.path.expanduser('~/.aws/credentials')",
    "boto3/session.py/Session/client\nclass Session:\n    def client(self, service_name, ...):\n        return self._session.create_client(...)",
    "boto3/utils.py/import_module\ndef import_module(name):\n    return importlib.import_module(name)",
    "boto3/resources/base.py/ServiceResource/meta\nclass ServiceResource:\n    @property\n    def meta(self):\n        return self._meta",
    "boto3/session.py/Session/get_available_subresources\nclass Session:\n    def get_available_subresources(self):\n        return list(self._subresources.keys())"
  ],
  "negative_code_scores": [
    141.05,
    139.40,
    138.10,
    137.65,
    136.90
  ],
  "negative_code_rank": [
    3,
    4,
    5,
    6,
    7
  ]
}
```

### Output
* **File Path**: `data/reranking_function_localization_train.jsonl` *(or `reranking_function_localization-varying_window_size_train.jsonl`)*
* **File Path**: `data/reranking_function_localization_eval.jsonl` *(or `reranking_function_localization-varying_window_size_eval.jsonl`)*
* **File Path**: `data/reranking_function_localization_positive_window_rank.png`
* **File Path**: `data/reranking_function_localization_token_cnts.png`

```json
{
  "id": "boto__boto3-4863",
  "repo": "boto/boto3",
  "conversations": [
    {
      "from": "system",
      "value": "You are CodeRanker, an intelligent code reviewer that can analyze GitHub issues and rank code functions based on their relevance to contain the faults causing the GitHub issue."
    },
    {
      "from": "user",
      "value": "I will provide you with 6 code functions, each indicated by a alphabetical identifier []. Rank the code functions based on their relevance to contain the faults causing the GitHub issue: Credential refresh failure on expiration\nWhen client sessions retain credentials past expiration, API calls fail instead of refreshing credentials automatically.\n[A] boto3/utils.py/import_module\ndef import_module(name):\n    return importlib.import_module(name)\n[B] boto3/credentials.py/get_credentials_file\ndef get_credentials_file():\n    return os.path.expanduser('~/.aws/credentials')\n[C] boto3/session.py/Session/get_credentials\nclass Session:\n    def get_credentials(self):\n        \"\"\"Return the botocore credentials object.\"\"\"\n        if self._credentials is None:\n            self._credentials = self._session.get_credentials()\n        return self._credentials\n[D] boto3/session.py/Session/client\nclass Session:\n    def client(self, service_name, ...):\n        return self._session.create_client(...)\n[E] boto3/resources/base.py/ServiceResource/meta\nclass ServiceResource:\n    @property\n    def meta(self):\n        return self._meta\n[F] boto3/session.py/Session/get_available_subresources\nclass Session:\n    def get_available_subresources(self):\n        return list(self._subresources.keys())\nGitHub Issue: Credential refresh failure on expiration\nWhen client sessions retain credentials past expiration, API calls fail instead of refreshing credentials automatically.\nRank the 6 code functions above based on their relevance to contain the faults causing the GitHub issue. All the code functions should be included and listed using identifiers, in descending order of relevance. The output format should be [] > [], e.g., [D] > [B]. Only respond with the ranking results, do not say any word or explain."
    },
    {
      "from": "gpt",
      "value": "[C] > [B] > [D] > [A] > [F] > [E]"
    }
  ],
  "neagtive_labels": [
    "[A] > [B] > [D] > [F] > [E] > [C]",
    "[B] > [F] > [A] > [D] > [E] > [C]",
    "[D] > [E] > [B] > [A] > [F] > [C]",
    "[E] > [D] > [B] > [A] > [F] > [C]",
    "[F] > [A] > [D] > [E] > [B] > [C]"
  ]
}
```

### Process

* **General**:
```mermaid
flowchart TD
    A["A. Load Dataset<br/>(repo_contrastive_mined_filtered.jsonl)"] --> B{"B. Filter Min Negatives<br/>(len(negative_codes) >= 5)"}
    B -- No --> Skip["Skip Instance"]
    B -- Yes --> C["C. Determine Window Sizes<br/>(static [window_size] or varying [ws-5, ws-3, ws])"]
    C --> D["D. construct_conversations()<br/>(Format multi-turn conversation)"]
    D --> E["E. Generate neagtive_labels<br/>(get_model_response for each negative rank)"]
    E --> F{"F. Index < eval_size?<br/>(len * eval_ratio)"}
    F -- Yes --> Eval["Append to eval_ret"]
    F -- No --> Train["Append to train_ret"]
    Eval --> G{"G. More window sizes / instances?"}
    Train --> G
    G -- Yes --> C
    G -- No --> H["H. Save JSONL Files & Plot Histograms"]
    H --> Done(["Done"])
```

* **Step B: Data Filtering and Window Configuration**:
  1. **Minimum Candidates Filter**: Skips any instance where `len(item['negative_codes']) < 5`. This ensures adequate difficulty and candidate diversity for ranking window synthesis.
  2. **Sliding Window Sizing**:
     * **Static Window (`--varying_window_size` not set)**: Evaluates a single window size: `[window_size]` (default: 10 functions).
     * **Varying Window (`--varying_window_size`)**: Generates instances across three window configurations: `[window_size - 5, window_size - 3, window_size]` (e.g., 5, 7, and 10 functions) to expose the reranker to varying context lengths and candidate counts.

* **Step C: Negative Permutation Labels (`neagtive_labels`)**:
  1. **Label Generation**: For every negative candidate within the selected window, generates an alternative response permutation where that negative candidate is ranked first using `get_model_response()`.
  2. **Downstream Training Purpose**: Provides negative target responses used for Direct Preference Optimization (DPO), unlikelihood loss, or ranking evaluation metrics (MRR/NDCG) without needing human annotations.

* **Step D: Artifact Generation and Visualization**:
  1. **Split Datasets**: Shuffles the dataset and reserves the first `eval_size = int(len(dataset) * eval_ratio)` (default: 1%) for evaluation, persisting remaining instances to the training split.
  2. **File Serialization**: Serializes outputs to `reranking_function_localization_train.jsonl` and `reranking_function_localization_eval.jsonl`.
  3. **Distribution Diagnostics**:
     * **`positive_window_rank.png`**: Plots a histogram of the ground-truth function's index within the input window (verifies uniform distribution across positions [0, window_size - 1] after shuffling).
     * **`token_cnts.png`**: Plots a histogram of total sequence lengths across all generated conversations (validating token budget adherence).

---

## 2. `construct_conversations()`

Transforms a single candidate instance into a multi-turn conversation format. It sub-samples hard negatives to match the target window size, normalizes and shuffles candidate positions to prevent positional bias, sanitizes bracketed tokens in source code, formats system/user prompts with alphabetic or numeric identifiers, constructs the listwise ranking target, and enforces maximum token budgets by truncating overly long issue queries.

### Input
* **Function Arguments**:
  * `item`: Filtered contrastive candidate dictionary
  * `tokenizer`: Pre-trained HuggingFace tokenizer (default: `cornstack/CodeRankLLM`)
  * `max_content_len`: Maximum total token context limit (default: `16384`)
  * `max_len_per_code`: Maximum token limit per function snippet (default: `1024`)
  * `use_alpha`: Use alphabetical (`[A]`, `[B]`) vs numeric (`[1]`, `[2]`) identifiers (default: `True`)
  * `window_size`: Number of candidate functions per ranking task (default: `10`)
  * `first_identifier_only`: Return only the top identifier vs full ranking sequence (default: `False`)
  * `shuffle_context`: Randomize context presentation order (default: `True`)

```json
{
  "query": "Credential refresh failure on expiration\nWhen client sessions retain credentials past expiration, API calls fail instead of refreshing credentials automatically.",
  "positive_code": "boto3/session.py/Session/get_credentials\nclass Session:\n    def get_credentials(self):\n        \"\"\"Return the botocore credentials object.\"\"\"\n        if self._credentials is None:\n            self._credentials = self._session.get_credentials()\n        return self._credentials",
  "positive_code_rank": 2,
  "negative_codes": [
    "boto3/credentials.py/get_credentials_file\ndef get_credentials_file():\n    return os.path.expanduser('~/.aws/credentials')",
    "boto3/session.py/Session/client\nclass Session:\n    def client(self, service_name, ...):\n        return self._session.create_client(...)",
    "boto3/utils.py/import_module\ndef import_module(name):\n    return importlib.import_module(name)",
    "boto3/resources/base.py/ServiceResource/meta\nclass ServiceResource:\n    @property\n    def meta(self):\n        return self._meta",
    "boto3/session.py/Session/get_available_subresources\nclass Session:\n    def get_available_subresources(self):\n        return list(self._subresources.keys())"
  ],
  "negative_code_rank": [
    3,
    4,
    5,
    6,
    7
  ]
}
```

### Output
* **Return Values**: `(ret, positive_code_rank, negative_code_rank, total_token_cnt)`
  * `ret`: List containing 3 conversation turns (`system`, `user`, `gpt`):
```json
[
  {
    "from": "system",
    "value": "You are CodeRanker, an intelligent code reviewer that can analyze GitHub issues and rank code functions based on their relevance to contain the faults causing the GitHub issue."
  },
  {
    "from": "user",
    "value": "I will provide you with 6 code functions, each indicated by a alphabetical identifier []. Rank the code functions based on their relevance to contain the faults causing the GitHub issue: Credential refresh failure on expiration\nWhen client sessions retain credentials past expiration, API calls fail instead of refreshing credentials automatically.\n[A] boto3/utils.py/import_module\ndef import_module(name):\n    return importlib.import_module(name)\n[B] boto3/credentials.py/get_credentials_file\ndef get_credentials_file():\n    return os.path.expanduser('~/.aws/credentials')\n[C] boto3/session.py/Session/get_credentials\nclass Session:\n    def get_credentials(self):\n        \"\"\"Return the botocore credentials object.\"\"\"\n        if self._credentials is None:\n            self._credentials = self._session.get_credentials()\n        return self._credentials\n[D] boto3/session.py/Session/client\nclass Session:\n    def client(self, service_name, ...):\n        return self._session.create_client(...)\n[E] boto3/resources/base.py/ServiceResource/meta\nclass ServiceResource:\n    @property\n    def meta(self):\n        return self._meta\n[F] boto3/session.py/Session/get_available_subresources\nclass Session:\n    def get_available_subresources(self):\n        return list(self._subresources.keys())\nGitHub Issue: Credential refresh failure on expiration\nWhen client sessions retain credentials past expiration, API calls fail instead of refreshing credentials automatically.\nRank the 6 code functions above based on their relevance to contain the faults causing the GitHub issue. All the code functions should be included and listed using identifiers, in descending order of relevance. The output format should be [] > [], e.g., [D] > [B]. Only respond with the ranking results, do not say any word or explain."
  },
  {
    "from": "gpt",
    "value": "[C] > [B] > [D] > [A] > [F] > [E]"
  }
]
```

### Process

* **General**:
```mermaid
flowchart TD
    A["A. Receive Instance & Config"] --> B["B. Initial Rank Normalization<br/>(Rank indices 0..N)"]
    B --> C{"C. len(negatives) > window_size - 1?"}
    C -- Yes --> D["D. Random Sample window_size - 1 Negatives"]
    C -- No --> E["E. Retain All Negatives"]
    D --> F{"F. shuffle_context == True?"}
    E --> F
    F -- Yes --> G["G. Random Shuffle Context Order"]
    F -- No --> H["H. Keep Retriever Rank Order"]
    G --> I["I. Truncate Functions to max_len_per_code<br/>(1024 tokens)"]
    H --> I
    I --> J["J. get_input_context()<br/>(Sanitize brackets & assign [A]..[J])"]
    J --> K["K. Build User Prompt<br/>(Prefix + Code Context + Suffix)"]
    K --> L["L. get_model_response()<br/>(Place positive identifier first)"]
    L --> M{"M. User tokens > max_content_len?<br/>(16384 tokens)"}
    M -- Yes --> N["N. Truncate Query Tokens"]
    M -- No --> O["O. Assemble Conversation Output"]
    N --> O
    O --> Ret(["Return Conversations, Ranks, & Token Count"])
```

* **Step B: Window Sampling & Rank Normalization**:
  1. **Rank Normalization**: Merges retriever ranks (`negative_code_rank + [positive_code_rank]`) and converts them into normalized indices [0, ..., N] via sorted ranking indexing:
     ```python
     merged_code_rank = negative_code_rank + [positive_code_rank]
     full_rank = [sorted(merged_code_rank).index(x) for x in merged_code_rank]
     positive_code_rank = full_rank[-1]
     negative_code_rank = full_rank[:-1]
     ```
  2. **Negative Sub-sampling**: If the negative pool exceeds `window_size - 1`, samples exactly `window_size - 1` negatives without replacement via `random.sample()`, then recalibrates relative ranks across the sampled pool and the positive function.
  3. **Context Shuffling (`--shuffle_context`)**: When enabled (default: `True`), shuffles the candidate position order so the ground-truth function appears randomly across window slots [0, window_size - 1]. This prevents the reranker from learning position heuristics.

* **Step C: Code Token Truncation & Bracket Sanitization**:
  1. **Per-Code Snippet Truncation**: Truncates `positive_code` and each `negative_code` to `max_len_per_code` tokens (default: 1024) using the model tokenizer.
  2. **Sanitize Conflicting Brackets (`replace_number()`)**: Converts source code bracketed notation into parentheses so code syntax does not conflict with model ranking tags:
     * Alphabetical mode: `re.sub(r"\[([A-z]+)\]", r"(\1)", s)` (e.g., `[A]` $\rightarrow$ `(A)`)
     * Numeric mode: `re.sub(r"\[(\d+)\]", r"(\1)", s)` (e.g., `[1]` $\rightarrow$ `(1)`)

* **Step D: Multi-turn Prompt Construction (`get_input_context()`)**:
  1. **System Message**: Instantiates the reviewer persona:
     ```text
     You are CodeRanker, an intelligent code reviewer that can analyze GitHub issues and rank code functions based on their relevance to contain the faults causing the GitHub issue.
     ```
  2. **User Prefix**: Injects total function count and the issue query:
     ```text
     I will provide you with {num} code functions, each indicated by a alphabetical identifier []. Rank the code functions based on their relevance to contain the faults causing the GitHub issue: {query}.
     ```
  3. **Context Construction**: Formats each function under its identifier tag (`[A]`, `[B]`, ... or `[1]`, `[2]`, ...):
     ```text
     [A] boto3/utils.py/import_module
     def import_module(name):
         return importlib.import_module(name)
     ```
  4. **User Suffix**: Enforces strict output formatting and descending order:
     ```text
     GitHub Issue: {query}.
     Rank the {num} code functions above based on their relevance to contain the faults causing the GitHub issue. All the code functions should be included and listed using identifiers, in descending order of relevance. The output format should be [] > [], e.g., [D] > [B]. Only respond with the ranking results, do not say any word or explain.
     ```

* **Step E: Listwise Target Response Construction (`get_model_response()`)**:
  1. **Ground Truth First**: Retrieves the identifier corresponding to `positive_code_rank` and places it at the head of the ranking sequence.
  2. **Negative Permutations**: Shuffles remaining negative identifiers randomly and chains them with ` > `:
     ```text
     [C] > [B] > [D] > [A] > [F] > [E]
     ```
  3. **Top-1 Option (`--first_identifier_only`)**: If enabled, emits only the single winning identifier (`[C]`) instead of the full chain.

* **Step F: Query Truncation for Token Budget**:
  1. **Context Length Check**: Measures `user_msg_token_cnt + model_response_token_cnt`.
  2. **Issue Query Truncation**: If user message length exceeds `max_content_len` (default: 16384 tokens), trims `query` tokens from the end to satisfy `user_msg_token_cnt + model_response_token_cnt < max_content_len`.

### Note:
- **Position Bias Prevention**: Shuffling the presentation order (`--shuffle_context`) ensures the ground-truth function has equal probability of appearing at any position, verified by the histogram in `reranking_function_localization_positive_window_rank.png`.
- **Typo in Field Name**: The key for negative label permutations is written as `"neagtive_labels"` in the script output for backward compatibility with downstream training scripts.
- **Identifier Encodings**: Alphabetical identifiers (`[A]`, `[B]`, ...) are preferred over numerical ones (`[1]`, `[2]`, ...) to avoid token collision with common integer literals in programming languages.
