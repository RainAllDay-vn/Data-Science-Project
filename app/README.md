# Code Locator web app

Paste a GitHub pull request link and get every Python function in the code the pull request started from.
Later, an AI model will rank these functions by how likely they are to contain the bug.

```
React page (port 5173)  ──POST /api/functions──►  FastAPI (port 8000)
                                                    1. read the PR from the GitHub API
                                                    2. download the code at the PR's base commit
                                                    3. find all functions (Python's ast module)
                                                    4. cache the result for that repo + commit
                        ◄──── JSON list of functions
```

**Why the base commit?** The base commit is the code *before* the pull request changed anything, which is the code that still had the bug. The training data uses the same version.

## Run it

You need two terminals.

**1. Backend**
```bash
cd app/backend
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env            # optional: add a GITHUB_TOKEN for higher rate limits
uvicorn app.main:app --reload
```
API docs with a "Try it out" button: http://localhost:8000/docs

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
| `backend/app/parser.py` | Finds functions in Python files |
| `backend/app/models.py` | **The API contract**: exact request and response fields |
| `frontend/src/api.js` | The only place the page talks to the backend |
| `frontend/src/App.jsx` | Page layout and loading/error states |
| `frontend/src/components/` | Form, PR summary, function list, one function row |

## Notes

- **Function IDs** follow the training data format: `path/file.py/Class/method` or `path/file.py/function`.
- **Cache**: results are saved in `backend/.cache/`, so a second search on the same repo and commit is instant. Clear it with `DELETE /api/cache` or by deleting the folder.
- **Without a GitHub token** GitHub allows about 60 requests per hour (each search uses 2).
- **Limits**: public repositories only, downloads over 500 MB are refused, Python files over 1 MB are skipped.

## Next: adding the AI ranking

Each function already has an empty `score` field. When the model is ready:
1. In `main.py`, after the functions are loaded, call the model with the PR (or issue) text and the functions, and set each `score`.
2. Sort the functions by score, highest first.
3. In `FunctionItem.jsx`, show the rank and score.

The frontend's request and the rest of the response stay the same.
