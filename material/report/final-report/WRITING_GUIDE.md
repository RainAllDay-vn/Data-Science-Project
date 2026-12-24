# Research report writing guide

Draft with the research-paper-writing workflow: ground each claim in evidence, draft, reverse-outline, and conduct an adversarial self-review. Record the source and limitations for each substantive claim in `evidence/chapterN_claim_map.md`. Follow ml-paper-writing for LaTeX and build conventions. Apply paper-check to audit numbers, code, filters and terminology; request a peer-review scientific review after intake. Verify all claims against primary sources; the skill-test reviews are useful leads, not primary evidence.

## Terminology and snapshots

A task instance is an issue/PR query and associated fix; a query–function pair is a row, and multiple rows may belong to one task. Keep mined, expanded, and filtered stages distinct. The current Step 7 filter accepts positive score rank 0–10 inclusive and requires at least one negative with rank 3–25 inclusive (default configuration); ties can share a rank. Filter selection is not evidence of held-out improvement.

| Snapshot | Mined | Expanded | Filtered | Scope |
|---|---:|---:|---:|---|
| Saved EDA output | 893,467 pairs / 131,895 tasks | 890,725 pairs / 131,887 tasks | 214,489 pairs / 93,755 tasks | 7,654 processed at filtering; 4,323 with pairs |
| Manifest | 878,373 instances | — | 211,863 instances | 7,647 completed repositories; 24.12% overall instance retention |

Do not merge the snapshots or assume the reason for their discrepancy. EDA gives 3,779,509 PRs; progress material reports approximately 4.69 million; populations and dates remain unreconciled. The EDA duplicate query counts are rows minus distinct exact queries within each stage, not duplicate tasks, repositories, or cross-split leakage. The reported 92.6% for filtered instances in large/heavy repositories uses a per-repository weight whose selected field and denominator are not established in the saved output; do not call it a verified share of globally distinct tasks. The tier audit does not establish an actual held-out split. Identity checks cannot exclude semantic leakage.

The example and manifest call the miner CodeBERT; current mining code defaults to CodeRankEmbed. Historical checkpoint is unverified. Training data is described as issue-text based, while app inference uses PR title and description: preserve this query mismatch and verify the actual run configuration.

## Shared conventions

Use `ch:`, `sec:`, `fig:`, `tab:`, `eq:`, and `lst:` label prefixes. Use `\placeholder{describe missing fact}` for inline gaps and `\figplaceholder{0.8\linewidth}{4cm}{describe missing figure}` inside a figure. `\metricnote{snapshot}` is available for small snapshot annotations. Outline prompts are hidden by `\outlinefalse`; set `\outlinetrue` in Report.tex to restore the original scaffold prompts.

Run `python3 scripts/generate_metrics.py` after evidence updates. It verifies frozen expected source values and fails on drift; resolve and review drift before updating the script. Generated `includes/metrics.tex` is the authoritative macro list, with names and values shown directly in that file. Percent macros include the percent sign. Cite and qualify snapshot sources in prose.

Figures copied from notebook saved outputs (titles are descriptive, not independent validation):

| File | Chart |
|---|---|
| eda_funnel_pairs_tasks.png | Corpus funnel: pairs and distinct instances |
| eda_repository_tiers.png | Repository size tiers by expanded pairs |
| eda_repository_skew.png | Per-repository pair-count skew across stages |
| eda_pypi_links.png | PyPI repository link outcomes and median rank |
| eda_shared_repositories.png | Most shared repositories across PyPI packages |
| eda_issue_patch_breadth.png | Issue length and patch breadth |
| eda_task_timeline.png | Task creation timeline |
| eda_pool_function_breadth.png | Negative pools and modified functions |
| eda_code_lengths.png | Target and negative code lengths |
| eda_cutoff_leakage_audit.png | Rank cutoff and identity/duplicate audit |
| eda_split_tier_skew.png | Repository-tier distribution for split planning |

The cutoff chart's title overstates retrieval improvement and leakage conclusions; contextualize it or replace it before publication. Saved figures are descriptive and their titles are not causal evidence.

Build from `reports/final-report/`:

```sh
pdflatex -interaction=nonstopmode -halt-on-error Report.tex
bibtex Report
pdflatex -interaction=nonstopmode -halt-on-error Report.tex
pdflatex -interaction=nonstopmode -halt-on-error Report.tex
```
