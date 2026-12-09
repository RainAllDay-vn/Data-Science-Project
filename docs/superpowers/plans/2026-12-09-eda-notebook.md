# EDA Notebook Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run `notebooks/eda/eda.py` locally step by step (via `uv` / VS Code `# %%` interactive cells — no Google Colab or notebook syncing), analyzing only high-signal pipeline stages (Funnel, Step 3, Step 5, Step 6, Step 7) while caching intermediate summaries locally under `data/eda_cache/`, applying `exploratory-data-analysis`, `data-visualization`, `data-storytelling`, and `data-analysis` best practices, and verifying all helper & chart logic via `uv` + `unittest`.

**Architecture:** A single self-contained percent-format analysis script (`notebooks/eda/eda.py`) with CLI `--stage` dispatch and `# %%` interactive cells. All pure-Python helpers (local path discovery, scope/observational-unit banners, robust distribution & sensitivity tables, data-quality overviews, manifest normalizer, patch classifier, compact Step 5 index reader, Step 7 filter, split diagnostics, accessible Matplotlib helpers) live in `eda.py`, are imported/exec'd in `tests/test_eda_notebook.py` for fast local TDD against synthetic Parquet fixtures and `reports/example-sample/`, persist stage caches to `data/eda_cache/`, and save publication figures to `notebooks/eda/assets/`.

**Tech Stack:** Python 3.11+, PyArrow (`pyarrow.parquet`, `pyarrow.compute`), DuckDB, Pandas, NumPy, Matplotlib, Seaborn, `uv`, `rclone` (to pull `data/step*_output/` locally when needed).

**Spec:** `docs/superpowers/specs/2026-12-09-eda-notebook-design.md`

---

## Global Constraints

- **Local-first workflow:** Work directly in `notebooks/eda/eda.py` using `# %%` cells and `argparse` (`--stage`). Do not use notebook syncing or raw `.ipynb` files. Run tests and stages locally via `uv run --offline --no-project --with pyarrow --with duckdb --with pandas --with numpy --with matplotlib --with seaborn ...`.
- **Self-contained analysis script:** Keep pure helper functions grouped at the top of `notebooks/eda/eda.py` (without top-level side effects when exec'd/imported by `tests/test_eda_notebook.py`) so tests run fast against synthetic fixtures.
- **Anti-goal (455.8 GB raw Step 5 / local SSD efficiency):** Even with compacted `step5_output` (~1.872 GiB), never materialize or decode `negative_codes` across all Step 5 repos; read only `kind=0`/`kind=1`/`kind=2` index metadata (`COMPACT_SCHEMA`) or non-code columns + `list_value_length(negative_ids)` (`PAIRS_SCHEMA`).
- **EDA, Visualization & Storytelling rigor:** Raw data under `data/` is strictly read-only. Every stage explicitly states its **observational unit** (`repo`, `PR`, `task`, `pair`), **scanned scope / truncation banner** (never silently extrapolating), **Data Overview / Quality table**, **classical (`mean`, `SD`) + robust (`median`, `IQR`, `MAD`, `p90`, `p99`, `5% trimmed mean`, `log1p median`) sensitivity**, and separates structural absence from failure and true zero. Charts use `seaborn-v0_8-whitegrid` at `150 DPI`, `sns.color_palette("colorblind")` + purposeful grey-vs-accent highlighting, insight-led titles + scope subtitles, direct labels, zero-based bars, clean spines, and companion printed/saved summary tables.
- **0-indexed ranks:** Step 6 `positive_code_rank` and `negative_code_rank` are 0-indexed (`0` = top-1); Step 7 keeps `0 <= positive_code_rank <= 10` and `3 <= neg_rank <= 25` with `>= 1` negative.
- **Manifest normalization:** Ignore stale top-level totals in `step6`/`step7` manifests; sum `repos[*].instances_count` directly. Treat `step5_gdrive_manifest.json` `task_count` as Step 3 tasks (not Step 5 pairs).

## Review Focus

1. **Mixed/empty Step 5 schemas:** A repo file in `step5_output` may use `COMPACT_SCHEMA`, legacy `PAIRS_SCHEMA`, or have 0 rows (`num_rows == 0`) — `read_step5_index_metadata` must handle all three without crashing or reading `negative_codes`.
2. **Step 3 `ovr` column & empty `test_patch`:** Rows in `step3_output/tasks/*.parquet` may have `hints_text=None` with the actual value (e.g., a list) inside JSON `ovr`, or `test_patch=""` — `extract_hints_and_ovr` must parse `ovr` safely without failing on malformed/null JSON.
3. **Step 5 `kind` row-group stats edge cases:** Compact files where `kind=0`/`kind=1`/`kind=2` share a row group or lack column statistics, or have `neg_pool_idx == -1` (null negative list) — `read_step5_index_metadata` must filter by `kind` cleanly and treat `-1` as pool size `0`.
4. **Step 6 empty negatives / rank-0 margin:** Instances with `negative_code_scores == []` or `positive_code_rank == 0` must compute `score_margin` cleanly (`pos_score - max(neg_scores)` when negatives exist, `NaN` when empty) without `ValueError`/`IndexError`.
5. **Repo identifier normalization (`owner/repo` vs file stem):** Manifests/filenames use bare repo names (or `wxWidgets__Phoenix`) while Parquet `repo` columns use `owner/repo` — `normalize_repo_stem` must map consistently without collapsing unrelated repos when aligning stages.

---

### Task 1: Stage 0 & Stage 1 — Rigorous EDA Foundation, Narrative Scaffold, Funnel & Repo Skew

**Files:**
- Create: `notebooks/eda/eda.py`
- Create: `tests/test_eda_notebook.py`

**Interfaces:**
- Produces (inside `# %% [code id=stage0_helpers]` of `notebooks/eda/eda.py`, guarded so importing/exec'ing helpers does not run local I/O or CLI execution):
  - `normalize_repo_stem(repo_or_filename: str) -> str`
  - `summarize_manifests(m5: dict, m6: dict, m7: dict) -> dict`
  - `compute_gini(values: list[float] | np.ndarray) -> float`
  - `assign_repo_tier(count: int) -> str` (`"zero"`, `"small"`, `"medium"`, `"large"`, `"heavy"`)
  - `summarize_distribution(values: list[float] | np.ndarray | pd.Series, name: str = "metric") -> dict` (classical `mean`/`sd` + robust `median`/`iqr`/`mad`/`p10`/`p90`/`p99` + sensitivity `trimmed_mean_5pct`/`log1p_median`, handling empty/all-null safely)
  - `summarize_table_quality(df: pd.DataFrame, max_cols: int = 20) -> pd.DataFrame` (Data Overview table: column, dtype, non_null_count, non_null_pct, unique_count)
  - `format_scope_banner(stage: str, observational_unit: str, coverage_note: str, exact_full_corpus: bool) -> str`
  - `apply_eda_theme()` & `set_insight_title(ax, title: str, subtitle: str)` & `format_compact_number(val: float) -> str`
  - `load_or_compute_stage(cache_path: str, force: bool, compute_fn)`

- [ ] **Step 1: Write failing tests for Stage 0 & Stage 1 helpers (and local chart smoke test) in `tests/test_eda_notebook.py`**

```python
# Test:
# - normalize_repo_stem (owner/repo, __, -pairs/-filtered suffixes)
# - summarize_manifests (ignores stale Step 6/7 headers, separates 7 tiny vs 7 mega excluded repos, checks Step 5/6/7 attrition)
# - compute_gini and assign_repo_tier
# - summarize_distribution (skewed distribution verifying mean > median, MAD, IQR, trimmed mean, log1p median, empty/NaN handling)
# - summarize_table_quality and format_scope_banner
# - headless matplotlib Figure smoke test with apply_eda_theme + set_insight_title
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run --offline --no-project --with pyarrow --with duckdb --with pandas --with numpy --with matplotlib --with seaborn python -m unittest tests/test_eda_notebook.py -v`
Expected: FAIL with `FileNotFoundError` for `notebooks/eda/eda.py`.

- [ ] **Step 3: Implement Stage 0 + Stage 1 in `notebooks/eda/eda.py` with Storytelling & Visualization rigor**

1. Create `notebooks/eda/eda.py` with:
   - Narrative executive markdown header explaining Setup → Conflict → Resolution across the pipeline, **Observational Unit Hierarchy** (`Repo` vs. `PR` vs. `Task/instance_id` vs. `Modified-Function Pair`), and Analysis Status (read-only, exploratory, non-causal).
   - Stage 0 `# EDA_HELPERS` cell with all normalized/statistical/quality/theme helpers (colorblind palette `['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3', '#937860']`, `seaborn-v0_8-whitegrid`, `150 DPI`, clean top/right spines, grey-vs-accent highlight helper).
   - Stage 0 local path discovery (`DATA_DIR = Path("data")`, `CACHE_DIR = Path("data/eda_cache")`, `ASSETS_DIR = Path("notebooks/eda/assets")`, scanning available local folders/manifests).
   - Stage 1 analysis functions/cells computing `data/eda_cache/stage1_repo_funnel.parquet` from local manifests (`data/step{5,6,7}_gdrive_manifest.json`) + local `step*_output` inventory, saving PNGs to `notebooks/eda/assets/` and outputting:
     1. Scope Banner + Funnel Data Overview table + Robust Distribution Sensitivity table (Mean/SD vs Median/IQR/MAD + 5% trimmed mean of per-repo instances at Steps 5/6/7).
     2. **Chart 1A (Narrative Funnel):** Stage-by-stage repository & item attrition with direct % survival annotations and step-to-step drop highlights (using spotlight accent color vs. muted grey baseline).
     3. **Chart 1B (Repository Skew & Tail Concentration):** Side-by-side Lorenz curve (with Gini annotation + top-1% / top-10% share callout) and horizontal sorted Repo Tier composition (`zero`, `1-5`, `6-30`, `31-100`, `>100` instances), separating structural 0-pair repos cleanly.
     4. **Chart 1C (14 Excluded Repos Anatomy):** Log-scale horizontal bar breakdown separating the 7 tiny 0-pair/non-Python repos vs. the 7 multi-GB Python mega-repos (`ray`, `statsmodels`, `sympy`, `tensorflow`, `twisted`, `wxWidgets__Phoenix`, `xarray`), with clear "ML-team split decision pinned" callout.

- [ ] **Step 4: Run local unit tests and execute Stage 1 on real local manifests**

Run:
```bash
uv run --offline --no-project --with pyarrow --with duckdb --with pandas --with numpy --with matplotlib --with seaborn python -m unittest tests/test_eda_notebook.py -v
uv run --offline --no-project --with pyarrow --with duckdb --with pandas --with numpy --with matplotlib --with seaborn python notebooks/eda/eda.py --stage 1
```
Expected: All tests PASS, `data/eda_cache/stage1_repo_funnel.parquet` written, and Stage 1 figures saved in `notebooks/eda/assets/`.

---

### Task 2: Stage 2 — Step 3 Issue Quality, `hints_text`, and Patch Anatomy

**Files:**
- Modify: `notebooks/eda/eda.py`
- Modify: `tests/test_eda_notebook.py`

**Interfaces:**
- Consumes: Stage 0 cache helpers + local `data/step3_output/tasks/` and `data/step3_output/prs/` (pulled via `rclone` if not yet present).
- Produces (in `# EDA_HELPERS`):
  - `classify_issue_text(text: str | None) -> dict` (returns `char_len`, `word_len`, `has_code_block`, `has_traceback`, `has_url_or_path`, `is_short_lt20`)
  - `extract_hints_and_ovr(hints_text: str | None, ovr_json: str | None) -> dict` (returns `has_hints`, `hints_chars`, `hints_from_ovr`, `ovr_keys`)
  - `classify_patch_anatomy(patch: str | None) -> dict` (returns `num_files`, `num_py_files`, `num_hunks`, `has_non_py`, `has_new_py_file`, `has_deleted_py_file`, `has_py_deletion_hunk`, `has_py_pure_add_hunk`, `has_new_def_or_class`, `patch_category` in `{"py_with_deletions", "py_pure_addition_existing_file", "py_new_file_only", "py_deleted_file_only", "non_py_only", "empty"}`)

- [ ] **Step 1: Write failing tests for Step 3 helpers in `tests/test_eda_notebook.py`**

Test `classify_issue_text` (traceback + fenced code vs short `<20` word issue), `extract_hints_and_ovr` (normal string, `None` + `ovr='{"hints_text": ["a", "b"]}'`, malformed `ovr`), and `classify_patch_anatomy` (new `.py` file `--- /dev/null`, deleted `.py` `+++ /dev/null`, pure `+` hunk with `+ def foo():`, edit with `-` lines, non-`.py` `.md` patch), plus a smoke test against `reports/example-sample/defusedcsv/step5_input_task_instances.json`.

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests/test_eda_notebook.py -v`
Expected: FAIL with `KeyError: 'classify_patch_anatomy'`.

- [ ] **Step 3: Implement Stage 2 helpers and local analysis cells in `notebooks/eda/eda.py`**

- Add `classify_issue_text`, `extract_hints_and_ovr`, `classify_patch_anatomy` to `# EDA_HELPERS`.
- Add Stage 2 cells scanning `data/step3_output/tasks/*.parquet` (plus `.jsonl.all` fallback if present) and counting PRs in `data/step3_output/prs/` for PR→task yield. Log exact scanned file/row scope and support `STEP3_MAX_FILES` (default `None` for full scan; switchable for fast bounded runs).
- Save `stage2_step3_task_stats.parquet` to `CACHE_DIR` and plot: (a) issue completeness composition (`has_code_block`, `has_traceback`, `<20` words), (b) `hints_text` availability & length ratio (highlighting context dropped in Step 5), (c) patch anatomy breakdown (`TODO.md` #2 prediction of Step 5 survival vs. drop) & `test_patch` coverage.

- [ ] **Step 4: Run local tests**

Run: `python3 -m unittest tests/test_eda_notebook.py -v`
Expected: PASS.

- [ ] **Step 5: Verify Stage 2 locally on `data/step3_output` and inspect outputs**

Run:
```bash
uv run --offline --no-project --with pyarrow --with duckdb --with pandas --with numpy --with matplotlib --with seaborn python -m unittest tests/test_eda_notebook.py -v
uv run --offline --no-project --with pyarrow --with duckdb --with pandas --with numpy --with matplotlib --with seaborn python notebooks/eda/eda.py --stage 2
```
Inspect printed Stage 2 summary tables, `data/eda_cache/stage2_step3_task_stats.parquet`, and PNGs in `notebooks/eda/assets/`.

---

### Task 3: Stage 3 — Step 5 Compact-Codec Index Audit, Multi-Function Explosion & Survival Join

**Files:**
- Modify: `notebooks/eda/eda.py`
- Modify: `tests/test_eda_notebook.py`

**Interfaces:**
- Consumes: `data/eda_cache/stage2_step3_task_stats.parquet` + local `data/step5_output/*.parquet`.
- Produces (in `# EDA_HELPERS`):
  - `read_step5_index_metadata(parquet_path: str) -> list[dict]` — returns per-pair rows with keys `repo`, `instance_id`, `positive_id`, `query_hash`, `query_chars`, `query_words`, `neg_pool_size` **without ever materializing `negative_codes`**. Handles `COMPACT_SCHEMA` (even when `kind` row-group stats are missing or `neg_pool_idx == -1`), `PAIRS_SCHEMA`, and 0-row Parquet files.

- [ ] **Step 1: Write failing tests for `read_step5_index_metadata` in `tests/test_eda_notebook.py`**

Build 3 temporary Parquet files in `tempfile.TemporaryDirectory()`:
1. `PAIRS_SCHEMA` with 2 rows (one with 3 `negative_ids`, one with empty `negative_ids=[]`).
2. `COMPACT_SCHEMA` produced by `src/process/helpers/step5_codec.py:encode_pairs_file` from the same data, plus a synthetic `COMPACT_SCHEMA` row with `neg_pool_idx = -1`.
3. Empty 0-row `PAIRS_SCHEMA` Parquet file.
Assert `read_step5_index_metadata` returns identical `repo`, `instance_id`, `positive_id`, `query_chars`, `query_words`, `query_hash`, and `neg_pool_size` across `PAIRS_SCHEMA` and `COMPACT_SCHEMA` (and `0` for `neg_pool_idx=-1`, `[]` for empty file).

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests/test_eda_notebook.py -v`
Expected: FAIL with `KeyError: 'read_step5_index_metadata'`.

- [ ] **Step 3: Implement Stage 3 helpers and local analysis cells in `notebooks/eda/eda.py`**

- Add `read_step5_index_metadata` to `# EDA_HELPERS` using `pq.ParquetFile` metadata/row-group stats for `COMPACT_SCHEMA` (`kind` column filtering fallback when mixed) and projected non-code columns + `pc.list_value_length` for `PAIRS_SCHEMA`.
- Add Stage 3 functions/cells iterating `data/step5_output/*.parquet`, saving `data/eda_cache/stage3_step5_pair_stats.parquet` and `data/eda_cache/stage3_step5_task_survival.parquet` (joined with `stage2_step3_task_stats.parquet` on normalized `(repo_stem, instance_id)`).
- Plot: (a) observed Step 3 → Step 5 survival rate by Stage 2 `patch_category` (answering `TODO.md` #2 empirically), (b) modified functions per surviving task (`pairs per instance_id`), (c) candidate pool size (`neg_pool_size`) distribution (log scale) + duplicate `query` / `(repo, query, positive_id)` summary.

- [ ] **Step 4: Run local tests**

Run: `python3 -m unittest tests/test_eda_notebook.py -v`
Expected: PASS.

- [ ] **Step 5: Run Stage 3 locally and verify memory & outputs**

Run:
```bash
uv run --offline --no-project --with pyarrow --with duckdb --with pandas --with numpy --with matplotlib --with seaborn python -m unittest tests/test_eda_notebook.py -v
uv run --offline --no-project --with pyarrow --with duckdb --with pandas --with numpy --with matplotlib --with seaborn python notebooks/eda/eda.py --stage 3
```
Verify low peak RAM, cached `data/eda_cache/stage3_step5_*.parquet`, and saved Stage 3 charts in `notebooks/eda/assets/`.

---

### Task 4: Stage 4 — Step 6 Zero-Shot `CodeRankEmbed` Behavior & Rank 0–2 Collision Anatomy

**Files:**
- Modify: `notebooks/eda/eda.py`
- Modify: `tests/test_eda_notebook.py`

**Interfaces:**
- Consumes: `data/eda_cache/stage3_step5_task_survival.parquet` + local `data/step6_output/*.parquet`.
- Produces (in `# EDA_HELPERS`):
  - `extract_file_and_module(func_id: str) -> tuple[str, str]` (splits `pkg/sub/file.py/Class/method` or `pkg/sub/file.py/func` into `file_path="pkg/sub/file.py"` and `top_module="pkg/sub"` or `"pkg"`)
  - `summarize_step6_record(rec: dict) -> dict` (computes `score_margin`, `top3_same_file_collision`, `top3_same_module_collision` for ranks `0..2`, handling empty `negative_code_scores` and `positive_code_rank == 0`).

- [ ] **Step 1: Write failing tests for Step 6 helpers in `tests/test_eda_notebook.py`**

Test `extract_file_and_module` (method in class, top-level function, root-level `mod.py/fn`), and `summarize_step6_record` on: (a) rank-0 positive, (b) rank-3 positive with a rank-1 negative in the same `.py` file, (c) empty negatives list (`[]`). Also smoke-test on `reports/example-sample/nodejs-wheel/step6_output_mined_triples.json`.

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests/test_eda_notebook.py -v`
Expected: FAIL with `KeyError: 'summarize_step6_record'`.

- [ ] **Step 3: Implement Stage 4 helpers and local analysis cells in `notebooks/eda/eda.py`**

- Add `extract_file_and_module` and `summarize_step6_record` to `# EDA_HELPERS`.
- Add Stage 4 cells projecting non-code columns from `step6_output/*.parquet` (`instance_id`, `repo`, `positive_id`, `positive_code_score`, `positive_code_rank`, `negative_ids`, `negative_code_scores`, `negative_code_rank`, `query` length), saving `stage4_step6_instance_stats.parquet`.
- Plot: (a) `positive_code_rank` distribution & cumulative Recall@1/@3/@5/@10/@25, (b) `score_margin` distribution + rank `0..2` same-file / same-module collision rates (`TODO.md` #3), (c) `positive_code_rank` conditioned on query length, traceback/code presence, candidate pool size, and modified-function count.

- [ ] **Step 4: Run local tests**

Run: `python3 -m unittest tests/test_eda_notebook.py -v`
Expected: PASS.

- [ ] **Step 5: Run Stage 4 locally and verify outputs**

Run:
```bash
uv run --offline --no-project --with pyarrow --with duckdb --with pandas --with numpy --with matplotlib --with seaborn python -m unittest tests/test_eda_notebook.py -v
uv run --offline --no-project --with pyarrow --with duckdb --with pandas --with numpy --with matplotlib --with seaborn python notebooks/eda/eda.py --stage 4
```
Inspect Stage 4 figures in `notebooks/eda/assets/`, companion tables, and `data/eda_cache/stage4_step6_instance_stats.parquet`.

---

### Task 5: Stage 5 — Step 7 Filtering Bias Audit, Negative Window & ML-Team Split Diagnostics

**Files:**
- Modify: `notebooks/eda/eda.py`
- Modify: `tests/test_eda_notebook.py`

**Interfaces:**
- Consumes: `stage4_step6_instance_stats.parquet` + `stage1_repo_funnel.parquet` + `step6_output/*.parquet` (and optional `step7_output` if mounted).
- Produces (in `# EDA_HELPERS`):
  - `filter_step7_flags(pos_rank: int | None, neg_ranks: list[int] | None, min_rank: int = 3, max_rank: int = 25, min_negatives: int = 1) -> dict` (returns `kept`, `drop_reason` in `{"kept", "pos_rank_out_of_range", "insufficient_negatives", "both"}`, `num_valid_negs`, `meets_step8_min5`)
  - `compute_split_diagnostics(repo_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame` (compares `"instance_balanced"` vs `"repo_balanced"` 80/10/10 tier-stratified assignments on the unfiltered Step 6 repo universe, plus flags for the 7 large Step 5-only mega-repos and SWE-bench benchmark overlap, guaranteeing disjoint repo sets).

- [ ] **Step 1: Write failing tests for Step 7 filter parity & split diagnostics in `tests/test_eda_notebook.py`**

Import `filter_single_record` from `src/process/step7_filter_dataset.py` and assert `filter_step7_flags(...)["kept"]` matches `filter_single_record(...) is not None` across edge cases (`pos_rank` in `{-1, 0, 10, 11}`, `neg_ranks` inside/outside `[3, 25]`, empty negatives). Test `compute_split_diagnostics` on synthetic skewed repo counts confirming zero repo overlap between `train`/`val`/`test` under both balancing strategies.

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m unittest tests/test_eda_notebook.py -v`
Expected: FAIL with `KeyError: 'filter_step7_flags'`.

- [ ] **Step 3: Implement Stage 5 helpers, diagnostics, and Executive Summary in `notebooks/eda/eda.py`**

- Add `filter_step7_flags` and `compute_split_diagnostics` to `# EDA_HELPERS`.
- Add Stage 5 cells computing `stage5_step7_audit.parquet` (matching manifest totals `211,863` / `4,316` repos), partitioning drop reasons, comparing retained vs. dropped feature distributions (pool size, query length, code/traceback, multi-function count), auditing `[3, 25]` negative count & `[0..2]` vs `[3..25]` vs `[26..50]` score gaps, and writing `stage5_split_diagnostics.parquet` (side-by-side instance-balanced vs. repo-balanced 80/10/10 diagnostics + 7 mega-repos + SWE-bench repo flags + post-Step-7 train shift).
- Add final Markdown + code Executive Summary table synthesizing findings for `GOAL.md` & `TODO.md` (`#1`–`#3`).

- [ ] **Step 4: Run full local test suite via `uv`**

Run: `uv run --offline --no-project --with pyarrow --with duckdb --with pandas --with numpy --with matplotlib --with seaborn python -m unittest tests/test_eda_notebook.py tests/test_pipeline_steps.py -v`
Expected: PASS across all tests.

- [ ] **Step 5: Run Stage 5 locally & verify final report and artifacts**

Run:
```bash
uv run --offline --no-project --with pyarrow --with duckdb --with pandas --with numpy --with matplotlib --with seaborn python notebooks/eda/eda.py --stage 5
```
Verify `data/eda_cache/stage5_*.parquet`, all figures in `notebooks/eda/assets/`, and final Executive Summary findings (`TODO.md` + `GOAL.md`).
