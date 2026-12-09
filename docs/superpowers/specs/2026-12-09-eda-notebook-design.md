# EDA Notebook Design Specification

**Date:** 2026-12-09  
**Target Notebook:** `notebooks/eda/eda.py` (synced locally via `notebooks/nb_sync.py sync` to `eda.ipynb` for manual Google Colab upload & execution)  
**Execution Environment:** Manual Google Colab upload & run (`drive.mount("/content/drive")`), with local Python/Parquet/Matplotlib unit verification via `uv`  
**Approach:** Single self-contained percent-format notebook with independent, cache-backed step sections executed one stage at a time, built around `exploratory-data-analysis`, `data-visualization`, `data-storytelling`, and `data-analysis` skills.

---

## 1. Intent & Why

We are building a supervised issue-to-code retrieval dataset and ranking model ([GOAL.md](../../GOAL.md)). Before locking in filtering rules, loss design ([TODO.md](../../TODO.md)), and repository-level train/validation/test splits, we need empirical Exploratory Data Analysis (EDA) across the real pipeline outputs stored on Google Drive.

Rather than mechanically profiling every pipeline step, this notebook focuses **only on stages with high analytical signal**: where data drops out, what bias filtering introduces, how AST patch mapping behaves on real diffs, and how a zero-shot code retriever (`cornstack/CodeRankEmbed`) performs before fine-tuning. The notebook will be implemented and executed **step by step**, verifying outputs and charts after each stage before moving to the next.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Quantify end-to-end funnel attrition from PyPI packages (11,000) and GitHub candidates (7,773) down through Step 3 (396K tasks), Step 5 (263K tasks / 878K pairs), Step 6, and Step 7 (212K filtered instances), including repository concentration and excluded mega-repos.
- Empirically answer open pipeline questions in [TODO.md](../../TODO.md) and [GOAL.md](../../GOAL.md):
  - How Step 5's `newly_added=True` rule, new files/functions, deletions, non-`.py` files, and module/class-body edits drive task attrition.
  - Issue text completeness (code blocks, stack traces, short/template issues) and the value/coverage of `hints_text` (dropped before Step 5).
  - Multi-function PR expansion (tasks → pairs) and candidate pool size skew across repositories.
  - Zero-shot `CodeRankEmbed` rank/score distributions, score margins, and rank 1–2 false-negative collisions (including same-file/same-module negatives).
  - Selection bias introduced by Step 7 filtering (`0 <= positive_code_rank <= 10`, negatives in `[3, 25]`, `>= 1` negative), which discards 75.9% of mined instances.
  - Repository-separated train/val/test split balance validation.
- Follow `exploratory-data-analysis`, `data-visualization`, `data-storytelling`, and `data-analysis` standards throughout every stage:
  - **Exploratory rigor:** Keep raw data strictly read-only; frame every finding as exploratory/non-causal; track explicit **observational units** (`repo`, `PR`, `task/instance_id`, `pair`) and never confuse correlated pair rows with independent repos/tasks; print an explicit **Scope & Bounds banner** on every stage/subtitle (no silent extrapolation); separate structural absence vs. true zero vs. filter attrition; pair `(mean, SD)` with `(median, IQR, MAD, p90, p99)` + log/trimmed outlier sensitivity; check split/text leakage before split recommendations.
  - **Visualization accessibility & craft:** Use `seaborn-v0_8-whitegrid` at `150 DPI`, `sns.color_palette("colorblind")` + purposeful grey-vs-accent highlighting, zero-based bar baselines, consistent panel scales, top/right spine removal, non-color encodings (direct value labels, dashed reference lines, linestyles), and a printed companion summary table alongside every chart.
  - **Storytelling narrative:** Structure each stage cleanly as Setup → Conflict → Resolution with **"so what?" insight-led chart titles**, contextual subtitles (`source | N scanned | filter`), structured Data Quality / Column Overview tables (`Non-null %`, `Unique`, anomalies), and actionable ML-decision cards.
- Cache intermediate per-stage summary tables on Google Drive (`colab_outputs/eda_cache/`) so stages can be iterated independently without re-scanning multi-GB datasets.

### Non-Goals
- Standalone EDA stages for:
  - **Step 1** (`step1_output/pypi_rankings.jsonl`) — simple download ranking table.
  - **Step 2** (`step2_output/valid_top_pypi_gitrepos.jsonl`) — mechanical `https://github.com/` URL extraction.
  - **Step 4** (`step4_output/`) — pure concatenation, per-repo shuffle, and `test_patch` removal.
  - **Step 8** (`step8_get_rerank_train_data.py`) — LLM reranking prompt formatting (already plots rank/token distributions; out of scope unless reranking becomes primary).
- Modifying raw Drive datasets or training models inside this notebook.

### Anti-Goals
- **Decompressing 455.8 GB of Step 5 `negative_codes`:** Step 5 EDA must never materialize full `negative_codes` lists across all repos; it must read compact index/metadata columns (`step5_codec.py` `kind=0`/`kind=2` or non-code columns + list lengths).
- **Re-scanning earlier stages to develop later stages:** Later stages must read cached summary artifacts produced by earlier stages.
- **Unscoped claims:** Never present a sampled/capped scan as a full-corpus statistic; every summary table and plot subtitle must record exact repo/row coverage.

---

## 3. Environment, Data & Workflow Constraints

- **Notebook Workflow ([AGENTS.md](../../AGENTS.md)):**
  - All files live in `notebooks/eda/` (`eda.py`, `eda.ipynb`, `eda.outputs.md`, `eda_assets/`, `.nb_sync_state.json`).
  - Never edit raw `.ipynb` directly; edit `notebooks/eda/eda.py` using `# %% [markdown id=...]` / `# %% [code id=...]` cells and sync locally via `python3 notebooks/nb_sync.py sync notebooks/eda/eda.py`.
  - **Manual Colab Execution:** The user manually uploads `notebooks/eda/eda.ipynb` to Google Drive and runs it on Colab (no automated `nb_sync.py run` or `colab` CLI execution). Stage 0 mounts Google Drive via `google.colab.drive.mount("/content/drive")` (when running inside Colab) with automatic folder discovery under `/content/drive/MyDrive/Data Science` (plus configurable overrides and clear diagnostic listings if another Drive folder structure is mounted). Local correctness & plotting smoke tests run via `uv run --offline --no-project --with pyarrow --with duckdb --with pandas --with numpy --with matplotlib --with seaborn python -m unittest tests/test_eda_notebook.py -v`.
- **Self-Contained Colab Execution:** Because the user uploads only `eda.ipynb` to Colab without cloning the local git repo inside Colab, all lightweight helpers (Drive path resolution, schema/quality summarizers, robust distribution/sensitivity table builder, `step5_codec` `kind=0/2` index reader, Step 7 filter predicate, patch-type classifier, chart formatting) must be self-contained inside `notebooks/eda/eda.py`.
- **Observed Google Drive Layout (`gdrive:Data Science/`):**
  - Data root: `/content/drive/MyDrive/Data Science/data` (with fallback to `/content/remote-data` if symlinked).
  - Observed folders in `Data Science/data/`: `step1_output/`, `step2_output/`, `step3_output/` (`prs/`, `tasks/`), `step4_output/`, `step5_output/`, `step5_output_backup/`, `step6_output/`, `misc/`.
  - **Step 5 Format:** `step5_output_backup/` indicates `step5_output/` was compacted via `step5_codec.py` (`COMPACT_SCHEMA` with `kind=0` strings, `kind=1` negative pools, `kind=2` pair index rows), though uncompacted `PAIRS_SCHEMA` files may also exist. The Step 5 reader must inspect `pf.schema_arrow.names` per file and handle both schemas.
  - **Step 7 Availability:** `step7_output` is not inside `Data Science/data/` (its manifest `data/step7_gdrive_manifest.json` references Drive folder ID `1CWMG-TTZpGyZ-4X3tkBy5hCTqYfQ_szV`). Stage 0 will check common Drive mount paths (`output_step7`, `step7_output`) if present, and Stage 5 will deterministically apply the exact Step 7 filter from `src/process/step7_filter_dataset.py` (`0 <= positive_code_rank <= 10`, negatives with `3 <= rank <= 25`, `>= 1` negative) directly on `step6_output`, cross-checking totals against `step7_gdrive_manifest.json` counts if available.
  - **Manifests:** `data/step{5,6,7}_gdrive_manifest.json` are local-only (gitignored) except `step5_gdrive_manifest.json` in `Data Science/data/misc/`. For Stage 1 to run on Colab seamlessly, either Stage 0 reads manifests uploaded/mirrored to `colab_outputs/eda_cache/manifests/` (or Drive `misc/`) OR Stage 1 derives live repo-level file counts directly from Drive directories + `reports/manifest_summary_steps_5_6_7.json` (which is tracked in git / can be mirrored to Drive).

---

## 4. Considered Approaches

1. **Single self-contained notebook (`notebooks/eda/eda.py`) with cache-backed step sections** *(Chosen)*
   - One percent-format notebook built and run stage by stage on Colab (`--drivemount`), writing compact summary Parquet/JSON tables after each stage into `colab_outputs/eda_cache/`.
   - *Pros:* Matches single-notebook goal, produces one coherent `.outputs.md` narrative, zero Colab repo-sync issues, supports cross-stage joins (`Step 3 → 5 → 6 → 7`) via cached IDs.
   - *Cons:* Helper functions live inside the notebook rather than `src/`.

2. **One separate notebook per interesting step (`notebooks/eda_funnel/`, `eda_step3/`, `eda_step5/`, `eda_step6_7/`)**
   - *Pros:* Strict per-stage isolation.
   - *Cons:* Harder cross-stage linkage and 4× sync/run overhead.

3. **Shared Python module + thin notebook (`src/eda/` + `notebooks/eda/eda.py`)**
   - *Pros:* Locally unit-testable helper module.
   - *Cons:* `nb_sync.py run` only ships `.ipynb`, requiring extra Colab repo sync/install plumbing.

---

## 5. Step-by-Step Notebook Design

### Stage 0 — Setup, Drive Discovery, Rigor & Visualization System
- Verify Colab Drive mount (`google.colab.drive.mount("/content/drive")` when in Colab, resolving `DATA_DIR` under `/content/drive/MyDrive/Data Science/data` or fallback Drive search, `CACHE_DIR = .../Data Science/colab_outputs/eda_cache`).
- Print the **Analysis Status & Observational Hierarchy Card** (read-only raw data, exploratory/non-causal framing, observational units: Repo / PR / Task / Pair, zero automatic deletion/imputation).
- Discover available folders (`step1_output`, `step2_output`, `step3_output/prs`, `step3_output/tasks`, `step5_output`, `step6_output`, optional `step7_output` / `output_step7`, `misc`).
- Define shared configuration (`FORCE_RECOMPUTE` dict per stage, `MAX_WORKERS`, bounded sample/scan controls with explicit coverage printer `format_scope_banner(...)`), robust statistics + sensitivity helper (`summarize_distribution(...)` computing `n`, `missing_n`, `mean`, `sd`, `median`, `iqr`, `mad`, `p10`, `p90`, `p99`, `trimmed_mean_5pct`, `log1p_median`), structured Data Overview helper (`summarize_table_quality(...)`), colorblind-safe Matplotlib/Seaborn theme (`apply_eda_theme()`, `format_compact_number()`, insight title + scope subtitle helper, companion-table printer), and cache read/write helpers.

### Stage 1 — Pipeline Funnel & Repository Skew
- **Data:** Drive file inventory + manifests (`step5_gdrive_manifest.json`, `step6_gdrive_manifest.json`, `step7_gdrive_manifest.json` if staged to Drive `eda_cache/manifests/`, plus live `step3_output` / `step5_output` / `step6_output` file counts/sizes).
  - *Builder call (manifest normalization):* Always sum per-repo `repos[*].instances_count` for Step 6 (`878,373`) and Step 7 (`211,863`) rather than trusting stale top-level manifest totals (`871,149` / `210,748`). Treat `step5_gdrive_manifest.json`'s `task_count` explicitly as Step 3 task count (not Step 5 pair count), and normalize `<owner>/<repo>` vs. filename `<repo_name>` stems when aligning across stages.
- **Analyses:**
  - Stage-by-stage retention funnel (11K PyPI → 7,773 GitHub repos → PRs → tasks → pairs → mined → filtered).
  - Zero-output repository counts at each stage (1,983 at Step 5; 3,106 at Step 6; 3,331 at Step 7) and breakdown of the 14 excluded repos into the 7 tiny 0-pair/non-Python repos (`ripgrep`, `scalar`, `sccache`, `sentry-cli`, `strict-kwargs`, `typos`, `zizmor`) vs. the 7 large 2–4 GB Python mega-repos (`ray`, `statsmodels`, `sympy`, `tensorflow`, `twisted`, `wxWidgets__Phoenix`, `xarray`).
  - Repository size concentration: Lorenz curve, Gini coefficient, and repo tiers (`<=5`, `6-30`, `31-100`, `>100` instances).
- **Cache:** `stage1_repo_funnel.parquet`.

### Stage 2 — Step 3: Task & Issue Quality + Patch Anatomy
- **Data:** `step3_output/tasks/*.parquet` (plus `.jsonl.all` fallback if any exist; `step3_output/prs` file-level counts for PR→task yield). Support full scan or documented repo-stratified/capped scan if I/O-bound, explicitly printing coverage.
- **Analyses:**
  - `problem_statement` quality beyond word count: character/word/token-proxy distributions (mean/SD vs median/IQR/MAD), presence of code fences (` ``` `), Python tracebacks (`Traceback (most recent call last)`), URLs/file-path mentions, and ultra-short/empty boilerplate issues (`<20` words).
  - `hints_text` & `ovr` audit: non-empty rate, length relative to `problem_statement`, and `ovr` override frequency (e.g., list-typed `hints_text` per `task_instances_spec.py`), quantifying context lost when Step 5 drops `hints_text`.
  - `test_patch` coverage: share of tasks with vs. without tests, and whether `test_patch` presence correlates with richer `problem_statement`.
  - **Patch Anatomy (`TODO.md` #2 prediction):** parse `patch` diffs at task level to classify touched files and hunks into: (a) non-`.py` only, (b) new `.py` file (`--- /dev/null`), (c) deleted `.py` file (`+++ /dev/null`), (d) pure-addition hunks (`+` only, 0 `-` lines), (e) `+ def`/`+ class` additions, and (f) edits with deletions (`-` lines) in `.py` files. Measure file/hunk breadth per task.
- **Cache:** `stage2_step3_task_stats.parquet` (per-`instance_id` lightweight metrics + per-repo summary).

### Stage 3 — Step 5: AST Mapping, Pair Explosion & Attrition Causes
- **Data:** `step5_output/*.parquet` using a schema-aware compact-index reader:
  - For `COMPACT_SCHEMA`: read `kind` row-group statistics; load `kind == 2` (`query_idx`, `pos_id_idx`, `repo_idx`, `inst_idx`, `neg_pool_idx`), look up `kind == 0` strings ONLY for `repo`, `instance_id`, `positive_id`, and `query` length/presence (never reading `positive_code` or `negative_codes` bodies unless inspecting small sampled examples), and read `list_length(neg_id_idxs)` from `kind == 1` to get exact negative pool sizes.
  - For `PAIRS_SCHEMA`: project only `instance_id`, `repo`, `positive_id`, `query`, and `pa.compute.list_value_length(negative_ids)`.
- **Analyses:**
  - Join Stage 2 (`instance_id`) with Stage 3 (`instance_id`) to verify **observed Step 3 → Step 5 survival rate** across every Stage 2 patch category (confirming how pure additions, new files, deletions, and non-`.py` patches drop out).
  - Modified functions per surviving task (`pairs per instance_id`): distribution (1 vs 2 vs 3+ functions) and share of total training rows coming from multi-function PRs.
  - Candidate pool size (`len(negative_ids)`) distribution per repo/instance (10s vs 1,000s of functions), and storage/duplication factor.
  - Duplicate check: exact duplicate `query` text or `(repo, query, positive_id)` pairs across PRs/tasks.
- **Cache:** `stage3_step5_pair_stats.parquet`, `stage3_step5_task_survival.parquet`.

### Stage 4 — Step 6: Zero-Shot `CodeRankEmbed` Behavior & Hard-Negative Geometry
- **Data:** `step6_output/*.parquet` (~2.9 GB across 7,647 repos). Project `instance_id`, `repo`, `positive_id`, `positive_code_score`, `positive_code_rank`, `negative_ids`, `negative_code_scores`, `negative_code_rank` (plus `query` length; skip `positive_code` and `negative_codes` text except on a small diagnostic sample). Note: Step 6 ranks are **0-indexed** (`0` = top-1 overall across `[pos] + negs`).
- **Analyses:**
  - `positive_code_rank` distribution (Recall@1 at rank `0`, @3, @5, @10, @25, >25/missed) and `positive_code_score` distribution.
  - Score margin (`positive_code_score - top_negative_score`) and **rank 0–2 collision anatomy** (`TODO.md` #3): when `positive_code_rank > 0`, how often do higher-scoring negatives in ranks `0..2` share the **same `.py` file** or **same top-level module/directory** as `positive_id`?
  - Conditioning analysis: how `positive_code_rank` changes by `problem_statement` length bucket, code/traceback presence, candidate pool size (from Stage 3), and modified-function count per task.
- **Cache:** `stage4_step6_instance_stats.parquet`.

### Stage 5 — Step 7: Filtering Bias Audit, Negative Window & Split Diagnostics
- **Data:** `stage4_step6_instance_stats.parquet` + `step6_output` negative rank lists (plus cross-check against `step7_output` if mounted, and manifest counts).
- **Analyses:**
  - **Attrition breakdown:** partition the ~75.9% dropped instances into (i) `pos_rank > 10` (or `< 0`), (ii) `0 <= pos_rank <= 10` but 0 negatives in `[3, 25]` (0-indexed), and (iii) both.
  - **Selection bias comparison (Retained vs. Dropped):** compare distributions of repo candidate-pool size, query length, code/traceback presence, modified functions per task, and `positive_code` length (if checked on sample) to see if filtering skews training toward small repos or "easy" issues.
  - **Hard-negative window `[3, 25]` audit:** distribution of surviving negatives per retained instance (and how many meet `>= 5` negatives for Step 8), plus comparison of `negative_code_scores` gap across ranks `[0..2]` vs `[3..25]` vs `[26..50]`.
  - **Repository-separated split diagnostics (`GOAL.md` — pinned ML-team policy options):**
    - *Builder call (split universe):* Partition the **unfiltered Step 6 repository universe** (and flag Step 5-only / 14 excluded repos) and validate val/test balance on **unfiltered** rows so Step 7's `CodeRankEmbed` filter never leaks into evaluation; separately report how Step 7 shifts the resulting train split.
    - *Pinned for ML lead decision:* Generate side-by-side split diagnostics comparing **(a) instance-balanced vs. repo-balanced** 80/10/10 stratification within size tiers, and **(b) handling of the 7 large Step 5-only Python mega-repos** (excluded vs. held-out stress test vs. split) + standard benchmark repo overlap (e.g., `django`, `scikit-learn`), exporting a parameterized candidate table so the ML lead can pick the final split policy without re-running EDA.
  - **Final Executive Summary:** consolidated table of findings, answered `TODO.md` questions, and actionable recommendations for filtering/loss/splits.
- **Cache:** `stage5_step7_audit.parquet`, `stage5_split_diagnostics.parquet`.

---

## 6. What's Left to the Builder

- Exact DuckDB / PyArrow streaming implementation details (batch sizes, error handling for malformed Parquet or fallback `.jsonl.all` files, memory cleanup `gc.collect()`).
- Exact chart layouts, bin edges, log-scale choices, and annotation formatting following `data-visualization`.
- Helper setup for staging local `data/step{5,6,7}_gdrive_manifest.json` onto Drive (if Stage 1 needs exact manifest metadata on Colab alongside live Drive directory scans).
- Executing one stage at a time manually in Google Colab (mounted Google Drive) after syncing `.py` → `.ipynb` with `python3 notebooks/nb_sync.py sync notebooks/eda/eda.py`, inspecting each stage's narrative, companion tables, and saved figures before continuing.
