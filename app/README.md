# Code Locator web app

Paste a GitHub pull request link and get the 10 Python functions most likely to need changing, ranked by an AI model.
The model is our fine-tuned [swerankembed-small-neg8](https://huggingface.co/donggcao18/swerankembed-small-neg8), a fine-tuned [CodeRankEmbed](https://huggingface.co/nomic-ai/CodeRankEmbed).

```
React page (port 5173)  ──POST /api/functions──►  FastAPI (port 8000)
                                                    1. read the PR from the GitHub API
                                                    2. download the code at the PR's base commit
                                                    3. find all functions (same code as step 5)
                                                    4. rank them against the PR text (same as step 6)
                                                    5. cache functions + embeddings for that repo + commit
                        ◄──── JSON list of the top 10 functions
```

**Why the base commit?** The base commit is the code *before* the pull request changed anything, which is the code that still had the bug. The training data uses the same version.

## Run it

You need two terminals.

**1. Backend**
```bash
cd app/backend
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
# NVIDIA GPU (much faster): install torch from the CUDA index first
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
copy .env.example .env            # optional: add a GITHUB_TOKEN for higher rate limits
uvicorn app.main:app --reload
```
API docs with a "Try it out" button: http://localhost:8000/docs

The first ranking request downloads the model (about 0.5 GB). The first search on a large repository also has to embed every function, which takes a while on a CPU; after that the embeddings come from the cache.

**2. Frontend**
```bash
cd app/frontend
npm install
npm run dev
```
Open http://localhost:5173 and try, for example, `https://github.com/makinacorpus/easydict/pull/47`.

## Tests
```bash
cd app/backend
.venv\Scripts\python -m pytest
```

## Files

| File | What it does |
|---|---|
| `backend/app/main.py` | API endpoints and caching |
| `backend/app/github.py` | Reads the PR and downloads the code from GitHub |
| `backend/app/ranker.py` | Ranks functions with CodeRankEmbed, loaded through step 6's own model class |
| `backend/app/parser.py` | Gets the candidate functions using the pipeline's own helpers (`src/process/helpers`) |
| `backend/app/models.py` | **The API contract**: exact request and response fields |
| `frontend/src/utils/api.js` | The only place the page talks to the backend |
| `frontend/src/App.jsx` | Page layout and loading/error states |
| `frontend/src/components/` | Form, PR summary, function list, one function row |

## Notes

- **Same functions as training**: the backend calls `create_structure` and `find_py_or_non_dict_with_path`, the same code step 5 uses, so the list, the ids and the text the model reads match the training data exactly. That includes step 5's rules: test files are left out, `async` functions are skipped, and if two functions share an id (e.g. a property getter and setter) only the last one is kept. To change these rules, change them in `src/process/helpers`, not in the app.
- **Function IDs**: `path/file.py/Class/method` or `path/file.py/function`. Files in the repository root get the repo's folder name in front, e.g. `requests/setup.py/...`, just like in the training data.
- **Cache**: results are saved in `backend/.cache/`, so a second search on the same repo and commit is instant. Clear it with `DELETE /api/cache` or by deleting the folder.
- **Without a GitHub token** GitHub allows about 60 requests per hour (each search uses 2).
- **Limits**: public repositories only, downloads over 500 MB are refused, Python files over 1 MB are skipped.

## Ranking

`ranker.py` uses the model exactly like step 6 (`src/process/step6_repo_negative_mining.py`):
- **Query:** `"Represent this query for searching relevant code: "` + the PR title and description. In training, the query is the GitHub issue text.
- **Functions:** each function's `model_text`, the text step 5 builds (`id` line + code). It stays on the server.
- **Score:** cosine similarity of the normalized embeddings. The top `TOP_K = 10` (in `main.py`) are returned with `rank` and `score`.

To use another model with the same format, set `RANKER_MODEL` in `backend/.env`, e.g. `RANKER_MODEL=cornstack/CodeRankEmbed` for the pre-trained model, and restart the backend. Embeddings are cached per model, so switching back and forth is fast after the first search.
