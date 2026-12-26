# Issue localization in Python repositories

Given a GitHub issue, which Python functions should a developer inspect first? This project ranks functions from the repository **before the fix**. We use merged pull requests to identify functions that changed, then fine-tune CodeRankEmbed with an InfoNCE loss to distinguish those functions from similar ones that were left unchanged.

The [project report](material/report/final-report/Report.pdf) compares retrieval methods on SWE-bench Lite and LocBench V1 at the file, module, and function levels. The [Code Locator demo](app/README.md) shows how to try the [fine-tuned model](https://huggingface.co/donggcao18/swerankembed-small-neg8) on a pull request.

## Choose your training data

- **[Use the published dataset](#a-use-the-published-dataset)** to start training without crawling GitHub or mining negatives.
- **[Rebuild the dataset](#b-rebuild-the-dataset)** to change the repositories, mining model, or filtering criteria.

Run the Bash commands from this repository's root. Both paths set `TRAIN_DATA` for the [training launcher](#train-coderankembed). Stay in the same shell so the variable remains available.

| Training field | Content |
| --- | --- |
| `query` | Issue description used as the search query. |
| `positive_code` | Code of a function at the base commit that the patch later changed. |
| `negative_codes` | List of similar functions from the same repository that the patch left unchanged. |

## A. Use the published dataset

Load [`donggcao18/swe-rank`](https://huggingface.co/datasets/donggcao18/swe-rank) with Hugging Face Datasets. The example previews one issue and saves just the three training fields to a local Parquet file. If the dataset requires authentication, run `hf auth login` after installing `datasets`.

```bash
python3.11 -m venv .venv/dataset
source .venv/dataset/bin/activate
python -m pip install datasets
mkdir -p data

python - <<'PY'
from datasets import load_dataset

train = load_dataset("donggcao18/swe-rank", split="train")
train = train.select_columns(["query", "positive_code", "negative_codes"])
print(f"{len(train):,} training examples")
print(train[0]["query"][:200])
print("Negatives in the first example:", len(train[0]["negative_codes"]))
train.to_parquet("data/swe-rank.parquet")
PY

TRAIN_DATA="$PWD/data/swe-rank.parquet"
deactivate
```

If you already have the filtered JSONL or Parquet file locally, skip the download and set `TRAIN_DATA` to its absolute path, for example `TRAIN_DATA="$PWD/data/repo_contrastive_mined_filtered.jsonl"`.

Continue to [Train CodeRankEmbed](#train-coderankembed).

## B. Rebuild the dataset

### Set up the collection environment

Use Linux or WSL with Git and Python 3.12. Keep the pipeline dependencies separate from the trainer's dependencies. Allow disk space for repository clones, Git worktrees, and intermediate Parquet files.

```bash
python3.12 -m venv .venv/pipeline
source .venv/pipeline/bin/activate
python -m pip install -r requirements.txt
cp -n .env.example .env
```

Set `GITHUB_TOKEN` in your local `.env` to a [GitHub token](https://github.com/settings/tokens) with read access to public repositories. **For a single token, leave `GITHUB_TOKENS=` empty.** Step 3 gives the plural setting priority, so remove its example value. Keep `.env` private. Large crawls can hit GitHub API rate limits.

### Collect issues and pull requests

Start with 100 PyPI packages and process up to five discovered repositories to check the setup. A small crawl may yield too few examples for training.

```bash
python src/collect/step1_get_top_pypi.py --max-repos 100
python src/collect/step2_get_valid_urls.py
python src/collect/step3_generate_tasks.py --start_idx 0 --num_repos_to_process 5
```

| Step | What it produces |
| --- | --- |
| 1 | `data/pypi_rankings.jsonl` with package metadata and GitHub URLs. |
| 2 | `data/valid_top_pypi_gitrepos.jsonl` with deduplicated `owner/repo` names. Despite the extension, it contains one JSON array. |
| 3 | Cached pull requests in `data/prs/` and task files in `data/tasks/` linking issues to patches and base commits. |

For a larger crawl, increase `--max-repos`, rerun Step 2, then run `python src/collect/step3_generate_tasks.py` without a repository limit. To supply your own list, skip Steps 1 and 2 and pass `--repo_list_path path/to/repos.json` to Step 3 using the same JSON array format, such as `["pallets/flask", "pytest-dev/pytest"]`.

### Extract functions, mine hard negatives, and filter

Check that `data/tasks/` contains Parquet files. Step 5 reads those files directly. Step 4 (`src/collect/step4_build_dataset_ft.py`) is an optional JSONL export.

```bash
python src/process/group_repo_tiers.py
python src/process/step5_get_train_by_repo.py --tier all --num_workers 2
python src/process/step6_repo_negative_mining.py --batch_size 28 --top_k_negatives 50
python src/process/step7_filter_dataset.py --min_rank 3 --max_rank 25 --min_negatives 1

TRAIN_DATA="$PWD/data/step7_output_filtered"
deactivate
```

| Stage | Operation | Output |
| --- | --- | --- |
| Group | Group repositories by task count. Rerun after adding tasks. | `data/repo_tiers.json` |
| 5 | Check out each base commit and match patch locations to existing Python functions. | `data/step5_output_parquet/` |
| 6 | Use `cornstack/CodeRankEmbed` to rank candidates and retain up to 50 hard negatives per example. | `data/step6_output_mined/` |
| 7 | Keep positive ranks 0–10 and negative ranks 3–25, inclusive and zero-based. Require at least one remaining negative. | `data/step7_output_filtered/` |

Step 6 downloads the embedding model. A CUDA GPU speeds up mining. Reduce `--batch_size` if GPU memory runs out.

**Rerunning the pipeline.** The scripts reuse existing files. For a fresh crawl and rebuild, start in a clean checkout with an empty `data/` directory. To change only the filters, rerun Step 7 with `--overwrite`. If you change the mining model, rerun both Steps 6 and 7 with `--overwrite`.

## Train CodeRankEmbed

The training script lives on the [`exp` branch of the companion repository](https://github.com/donggcao18/issue-loc/tree/exp). Clone it alongside this repository and create a separate environment. The default configuration uses one CUDA GPU with BF16 support.

```bash
git clone --branch exp --single-branch https://github.com/donggcao18/issue-loc.git ../issue-loc
python3.11 -m venv ../issue-loc/.venv
source ../issue-loc/.venv/bin/activate
python -m pip install -r ../issue-loc/requirements.txt
```

Run a two-step smoke test first. The launcher accepts either the local file from A or the directory of filtered Parquet files from B.

```bash
bash ../issue-loc/script/training/run_train_embed.sh --smoke --data "$TRAIN_DATA"
```

Check the trainer's reported number of usable rows. The launcher takes the first **eight distinct hard negatives** after removing blank entries and copies of the positive. It skips rows with fewer than eight or with an empty query or positive. Training requires at least two usable rows. To experiment with fewer negatives, append `--num-negatives 4` to both training commands.

Start the full two-epoch run after the smoke test succeeds.

```bash
bash ../issue-loc/script/training/run_train_embed.sh --data "$TRAIN_DATA"
```

The launcher saves full-run checkpoints in `../issue-loc/models/swerankembed-small/` and smoke-test outputs in `../issue-loc/models/swerankembed-small-smoke/`.

## Reference

Our approach to mining issue–function pairs and training a contrastive code retriever was inspired by Revanth Gangi Reddy et al., [*SweRank: Software Issue Localization with Code Ranking*](https://arxiv.org/abs/2505.07849). See the [original SweRank repository](https://github.com/SalesforceAIResearch/SweRank) for the authors' implementation.
