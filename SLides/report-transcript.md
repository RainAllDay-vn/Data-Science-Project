# From GitHub issues to Python functions

29 slides. Sections follow Chapters 1, 2, 3, 5 and 6 of the [report](../reports/final-report/Report.tex). Chapter 5 describes planned experiments. Slides 15–16 use the reported values from [Viet’s EDA update](eda-review-e3ae48b/README.md).

---

## Slide 01 — From GitHub issues to Python functions

**On screen**

1. Problem Introduction and Problem Definition (02–04)
2. Data Collection and EDA (05–19)
3. Methodology (20–23)
4. Experiments and Evaluation (24–28) 
5. Live Demonstration (29)

**Speaker notes**

When someone reports a bug, where should a developer start looking? We will define that search problem, show how we learn from past fixes, compare ways to rank functions and explain how we would test them on unfamiliar projects. We’ll finish with a live demonstration.

**Transition** — Let’s start with a real Python issue.

**Evidence** — From GitHub issues to Python functions

---

# Part 1 · Problem Introduction and Problem Definition

---

## Slide 02 — From a Bug Report to a Code Change

**On screen**

Why does the app crash when no theme is set?

Illustrative example based on EasyDict #46

```python
settings = EasyDict()
settings.pop("theme", "light")
```

- Expected — Return the default theme, `"light"`.
- Actual — Deleting the missing key raises `AttributeError`.

Which function should the developer inspect first?

**Speaker notes**

Imagine you maintain a Python project with thousands of functions. A user reports a crash. Where would you start? Here is a simplified version of a real EasyDict bug. Think of settings as a list of saved preferences. It starts empty. The second line asks for the theme and supplies light as a fallback. The old code tried to delete the missing setting before it could return that fallback. This report actually named pop, which gives us a head start. Many users can describe only what they saw. Searching for a word like theme may never lead us to the library code that failed.

**Transition** — How can we turn that search into a precise task?

**Evidence** — Final report §1.1 · [Original issue #46](../reports/final-report/images/easydict-issue-46.png) · [PR #47 patch](../reports/example-sample/step5_input/easydict-task-instances.json)

---

## Slide 03 — Task and Objectives

**On screen**

Function-level issue localization ranks existing functions by their relevance to a reported issue.

- **Input** — Issue description + code before the fix
- **Process** — Rank existing functions by relevance
- **Output** — Function names and file paths, in ranked order

A target is a function the fix changed, such as EasyDict.pop().

**Speaker notes**

Localization means finding where to look. Function-level means we point to a particular method inside a file. In EasyDict, pull request #47 changed the pop method. We call it a target because the fix changed it. We know that from the accepted patch, which gives us a way to check a ranking after the fact. At search time the system sees only the issue and the earlier code. The developer still diagnoses the problem and writes the fix. An unchanged function may also be worth inspecting.

Our goal is to reduce the number of functions a developer needs to inspect.

**Transition** — What would make that list useful on a project the model has never seen?

**Evidence** — Final report §1.2 · EasyDict PR #47

---

## Slide 04 — Research Questions

**On screen**

- **RQ1 · Effectiveness** — Can training on past fixes outperform keyword search and pretrained models?
- **RQ2 · Difficulty** — How do incomplete reports and complex fixes affect retrieval?
- **RQ3 · Data quality** — Does filtering training examples help on unfamiliar projects?

**Speaker notes**

First, how far down the list does a developer have to look? The EasyDict report names pop, so a keyword search already has a strong clue. Second, what if the report just says the app crashed, or the fix touches several functions? Finding one may leave others undiscovered. Third, we choose which past fixes the model learns from. To test whether that choice helps, we will compare models on the same issues from unfamiliar projects.

**Transition** — To answer these questions, we need real issues linked to the functions developers changed. How can we build that dataset?

**Evidence** — Final report §1.3

---

# Part 2 · Data Collection and EDA

---

## Slide 05 — How a historical fix becomes a training example

**On screen**

| Data crawling | Data cleaning and preparation |
|---|---|
| **1. PyPI Package Crawling**<br>Find popular packages | **4. Task Dataset Consolidation**<br>Combine tasks in a separate export |
| **2. GitHub Repository Filtering**<br>Identify unique source repositories | **5. Issue–Function Pair Mining**<br>Map removed lines to functions |
| **3. PR & Issue Scraping**<br>Collect issues and accepted fixes | **6. Issue–Function Similarity Ranking**<br>Rank functions by relevance |
|  | **7. Quality Filtering**<br>Select training pairs |

- **Issue** — Reported problem
- **Task** — Issue + original code + fix
- **Pair** — Issue + target function

**Visual direction** — Read down each column. Place the three definitions side by side below the steps.

**Speaker notes**

Think back to EasyDict. A user reported that a missing key caused an error. That report is the issue. When we connect it to the code before the change and the fix in pull request #47, we have a task.

The left column shows how we find those records. We start with popular Python packages, locate their source code on GitHub and collect issues with accepted fixes.

The right column shows how we turn those records into training examples. Step 4 combines the tasks into a separate export. Step 5 can read each project’s task file directly. It uses removed lines to identify the functions that changed. For EasyDict, we pair issue #46 with the pop method. If a fix changes two existing functions, one task can give us two pairs. We then rank the alternatives and filter the examples for training.

**Transition** — Let’s start with data crawling. We began with 11,000 packages. Why did we end up with only 7,766 projects?

**Evidence** — EDA report, PDF pp. 3–4. The map is conceptual. The separate Step 4 export is not a required input to the Step 5 script.

---

## Slide 06 — Why do 11,000 packages lead to 7,766 projects?

**On screen · Steps 1–2**

**Package** · Installable software. **Repository** · Project code and history.

**11,000 ranked packages → 9,512 usable GitHub links → 7,766 distinct repositories**

**282 repositories** are shared by multiple packages. 

**Visual direction — two different reasons for the reduction**

Across the upper half, use a three-number flow. Label the first gap “1,488 packages without usable links” and the second “1,746 repeated references.” Below, draw two arrows from `azure-core` and `azure-identity` into `Azure/azure-sdk-for-python`. Caption it “Two packages, one project.” Keep the diagram readable without displaying all 169 package names.

**Speaker notes**

We start from HugoVK’s download ranking on the Python Package Index, or PyPI. We read the package metadata and normalize a usable GitHub link to its owner and repository name. Two different things reduce the count. First, 1,454 packages lack a link, 28 have a non-GitHub link and six links cannot be parsed. Second, several packages share the same source project. Removing repeated references saves collection work. Missing links have a different consequence because those projects may be absent from the sample. Our results mainly describe popular Python packages with accessible GitHub links.

The Azure repository alone serves 169 packages. We collect each project history once.

**Transition** — Once we have a repository, we need to find changes that explain which problem they solved.

**Evidence** — Final report §2.2, EDA pp. 10–12. [Source ranking](https://hugovk.dev/top-pypi-packages/top-pypi-packages.min.json) · [URL audit](../reports/final-report/figures/eda_pypi_links.png) · [Shared repositories](../reports/final-report/figures/eda_shared_repositories.png)

---

## Slide 07 — Which pull requests qualify?

**On screen**

A pull request proposes changes. A patch records the edits.

- Merged pull request
- Linked, resolved issue
- Nonempty problem description
- Implementation changes beyond tests

EasyDict #46 · Missing key error → PR #47 · Check before deletion

3,779,509 PRs → 396,124 candidate tasks · 10.5 per 100 PRs

**Speaker notes**

Closing a PR does not mean the maintainers accepted the change, so we check whether it was merged. We also need issue text to serve as a query and implementation changes to identify possible targets. A test-only patch cannot supply those targets under our rules. The collector examines up to 3,000 recent closed PRs per repository. That bounds collection cost but can leave out older history. Keyword matching can also miss genuine fixes. The 10.5% ratio describes the observed yield. It cannot tell us which individual check removed the most records.

We look for issue references in the PR or its commits and separate tests from implementation changes.

**Transition** — How do we store issue #46 and its fix without giving the search system the answer?

**Evidence** — Final report §2.2, Figure 2.1. [Collection diagram](../reports/final-report/figures/data_sources_pipeline.jpg) · [Eligibility checks](../src/collect/helpers/build_dataset.py#L73)

---

## Slide 08 — What goes into one task?

**On screen**

| Field | EasyDict #46 | Purpose |
| --- | --- | --- |
| Problem statement | Missing key error | Search query |
| Base commit | dd58934 | Original code |
| Earlier comments | Missing key example | Optional hints |
| Implementation patch | Check before deletion | Target labels |

260,639 tasks in the Step 4 export. Step 5 reads project files directly.

**Speaker notes**

The task ID combines the repository and pull request, so we can trace multiple training rows back to the same fix. We keep comments updated before the first PR commit as optional hints. The consolidated export groups tasks by repository, shuffles them within each group and removes test patches. The important separation is between the question and the answer. The retriever sees the issue text and searches the original code. The accepted patch helps us assign labels. We cannot attribute the entire difference between the candidate and assembled counts to duplicate removal without matching individual records.

The 396,124 candidates and the 260,639 exported records describe separate snapshots. Without matching records, we cannot say how much of the difference comes from any specific rule. The next chart compares the two populations.

The base commit identifies the snapshot before the fix. We exclude the test patch from the consolidated export.

**Transition** — Since we have both the issue and earlier comments, which text is consistently available?

**Evidence** — Final report §2.3, Figure 2.2. [Task schema](../reports/final-report/figures/data_integration_schema.png) · [Consolidation code](../src/collect/step4_build_dataset_ft.py#L108)

---

## Slide 09 — Issue descriptions are usually longer than hints

**On screen · EDA of assembled tasks**

**131 words** in the median problem statement versus **7 words** in the median hint.

Use the issue title and body as the query. Hints are optional.

**Plot data — share shorter than 50 characters**

| Text field | Raw candidate tasks | Assembled tasks |
|---|---:|---:|
| Problem statement | 1.4% | 1.3% |
| Hints | 55.7% | 50.4% |

**Visual direction — paired horizontal bars**

Use the left two-thirds for two pairs of bars on a common 0–60% axis. Directly label each value. Use light gray for raw tasks and teal for assembled tasks. Label the raw sample **396,124** and the assembled sample **260,639** in the legend. Use the right third for the 131 versus 7 word comparison. Keep words and percentages on separate scales.

**Speaker notes**

The gap is visible in both populations. Even after assembly, only 1.3% of problem descriptions are very short, compared with 50.4% of hints. A system that required long hints would be hard to use on many issues. Length measures available text, but it cannot tell us whether a hint improves ranking. A fair test would compare the same issues with and without hints. The patches also look fairly focused. The median patch touches two files and four separate change regions, adds 20 lines and removes five. That leads to a more precise question about where to search.

**Transition** — How do we use the patch to identify the functions that changed?

**Evidence** — Final report §2.5, Figure 2.4. [Text and patch distributions](../reports/final-report/figures/eda_text_patch_distributions.png) · EDA report pp. 13–15. The 50-character threshold describes the data and is not a training exclusion rule.

---

## Slide 10 — How do changed lines become function labels?

**On screen**

An abstract syntax tree (AST) links removed lines to existing functions.

EasyDict PR #47
```diff
- delattr(self, k)
+ if hasattr(self, k):
+     delattr(self, k)
```

| Term | Meaning | EasyDict |
| --- | --- | --- |
| Target | Mapped change | pop() |
| Negative candidate | No mapped change | update() |
| Negative pool | Eligible alternatives | 3 methods |

One training pair · Issue #46 → EasyDict.pop()

**Speaker notes**

The minus sign shows the line the fix removed. It tried to delete a key even when the key was missing. The new code checks first. We locate the removed line inside the original pop method, so pop becomes the target for issue #46. We can compare it with another method, such as update. We call update a negative candidate because we found no mapped change there. The three eligible alternatives together form the negative pool. A developer might still need to inspect one of them.

A new function is absent from the original code. If a change only adds lines inside an existing function, this rule cannot label it from those additions alone. This is one way a relevant function can be missing from our labels.

The pool contains update, __init__ and __setattr__.

**Transition** — EasyDict gives us one target and three alternatives. How many choices do we see across the dataset?

**Evidence** — Final report §2.4 · [Patch](../reports/example-sample/step5_input/easydict-task-instances.json) · [Step 5 pairs](../reports/example-sample/step5_output/easydict-pairs.json)

---

## Slide 11 — How large is the function search space?

**On screen · EDA of function mining**

**Step 5 mined 893,467 pairs from 131,895 tasks.** Each chart has its own scale.

**Plot data**

| Distribution | Median | Mean | 90th percentile |
|---|---:|---:|---:|
| Modified functions per task | 2 | 6.8 | 10 |
| Negative candidates per pair | 1,087 | 4,216 | 8,834 |

**Visual direction — two separate distributions**

Use two horizontal bar charts with aligned rows for the median, mean and 90th percentile. Start both axes at zero and use separate scales of 0–10 functions per task and 0–9,000 candidates per pair. Highlight the medians in teal and align values at the right. Keep the 99th percentile of 56,981 candidates per pair in a separate takeaway below the charts.

**Speaker notes**

The charts summarize two different populations. A typical task has two changed functions, and a typical pair has 1,087 negative candidates. The mean number of targets per task is higher at 6.8. Some unusually broad fixes generate many more pairs. That explains why a query can legitimately occur several times. The other distribution describes the number of negative candidates attached to each pair. The median is already above one thousand. At the 90th percentile, a pair has 8,834 candidates. The two medians summarize different populations. We cannot assume they describe the same issue. Together they explain why we preserve multiple targets and select a manageable set of competing functions.

**Transition** — If we can only keep a few alternatives, which ones would teach the model the most?

**Evidence** — Final report §2.5, Figure 2.5. [Pool and target distributions](../reports/final-report/figures/eda_pool_function_breadth.png) · EDA report pp. 16–17.

---

## Slide 12 — How do we choose alternatives for training?

**On screen**

CodeRankEmbed ranks functions by similarity to the issue. Rank 0 is best.

EasyDict #46

| Method | Score | Rank |
| --- | --- | --- |
| pop() · Target | 383.00 | 0 |
| __init__() | 192.25 | 1 |
| update() | 151.00 | 2 |
| __setattr__() | 105.50 | 3 |

Keep the target and up to 50 top alternatives. Step 6 scored 890,725 pairs across 131,887 tasks.

**Speaker notes**

The patch already told us which function changed. The scorer tells us how closely each candidate matches the issue. The top alternative here is the initializer. We call a highly ranked alternative a hard negative because the model may confuse it with the target. The numbers are similarity scores from the mining step. They are neither probabilities nor held-out evaluation results.

The next filter starts with the 890,725 scored pairs. We have separate totals for mining and scoring, but no matched audit of the missing records. We should not count that gap as a Step 7 rejection.

Step 6 records 2,742 fewer pairs and eight fewer tasks than Step 5. The counts alone cannot explain the gap.

**Transition** — If a close alternative might actually help a developer, should we train against it?

**Evidence** — Final report §2.6 · [EasyDict mining record](../reports/example-sample/step6_output/easydict-mined.json)

---

## Slide 13 — Which candidates pass the quality filter?

**On screen**

Target rank 0–10 · Negative rank 3–25 (inclusive)

EasyDict #46 · pop() at 0 qualifies. Skip __init__() at 1 and update() at 2. Keep __setattr__() at 3.

At least one eligible negative must remain.

**Speaker notes**

The two windows answer different questions. First, does the target qualify? Yes, pop ranked zero. Second, which alternatives qualify? We skip ranks one and two because the closest alternatives may be useful functions themselves. Rank three is the first eligible alternative. This leaves one comparison, so the pair passes. The cutoffs are heuristics and equal scores can share a rank.

Keeping targets near the top favors examples the scorer already recognizes. We need a controlled test to find out whether these cutoffs help learning.

The upper limit of 25 drops alternatives that may be too easy.

**Transition** — Across the whole dataset, which rule removed the most pairs?

**Evidence** — Final report §2.6 · [EasyDict filtered record](../reports/example-sample/step7_output/easydict-filtered.json)

---

## Slide 14 — The target cutoff accounts for almost all removals

**On screen · EDA of the two eligibility checks**

Only **24.3%** of scored pairs put the target inside ranks 0–10. Of those that pass, **1.1%** lack a negative in the required range.

**Plot data — apply the checks in order**

| Checkpoint | Pairs remaining | Pairs removed by this check |
|---|---:|---:|
| All scored pairs | 890,725 | — |
| Target rank 0–10 | 216,802 | 673,923 |
| At least one negative at ranks 3–25 | 214,489 | 2,313 |

**Visual direction — two-stage loss chart**

Use three horizontal bars on one zero-based axis, with exact counts at their ends. The last two bars should look nearly identical. Connect the two lower counts with a bracket labeled “2,313 more removed.” Keep the bars on one scale.

Selection bias — Filtering favors highly ranked targets. The rank shift alone cannot show learning gains.

**Speaker notes**

Start at the bottom and work backward. The report gives 214,489 retained pairs and 2,313 additional failures among targets already inside the cutoff. Adding those gives 216,802 pairs that passed the target check. Subtracting from 890,725 gives 673,923 removed by the first rule. The two percentages on screen use different denominators. The positive cutoff matters most for dataset size. That makes it the first parameter I would vary in a follow-up experiment. We have not established that rank 10 gives the best model.

**Transition** — Which kinds of fixes are most likely to pass the target cutoff?

**Evidence** — Final report §2.5, Figure 2.7 and accompanying text. [Positive rank distribution](../reports/final-report/figures/eda_positive_rank_distribution.png). The intermediate count and first loss are arithmetic derived from the report.

---

## Slide 15 — Pairs from broader fixes pass the cutoff less often

**On screen · Step 6 · Task size**

| Group | Share of scored pairs with target rank 0–10 |
|---|---:|
| 1 pair per task | 67.3% |
| More than 50 pairs per task | 7.6% |

Evaluate small and large fixes separately.

**Speaker notes**

How often does a changed function rank near the top? These two groups show the ends of the task-size distribution. Among pairs from single-pair tasks, 67.3% have a target at rank zero through ten. For tasks with over fifty pairs, that share falls to 7.6%. The denominator in each group is pairs. A broad fix may still retain some targets. This comparison uses the mining model before the negative check. It suggests the cutoff can leave us with an incomplete picture of broad fixes.

**Transition** — Does it also matter whether the report tells us where to look?

**Evidence** — [Viet’s Chapter 2 update](https://github.com/RainAllDay-vn/Data-Science-Project/blob/e3ae48b0810267859c68b60b8e095331acf1759b/reports/final-report/content/Chapter2.tex) · [Original chart](eda-review-e3ae48b/eda_positives_per_task.png)

---

## Slide 16 — Naming the file or function is a strong clue

**On screen · Step 6 · Issue wording**

| Group | Share of scored pairs with target rank 0–10 |
|---|---:|
| Neither name appears | 18.3% |
| File name appears | 54.7% |
| Function name only | 65.6% |

Compare retrieval methods with and without naming clues.

**Speaker notes**

EasyDict issue #46 names pop. How much does a clue like that matter? We check whether the query includes the target file or function name. The string-matching rule counts a file match first when both appear. These are shares of scored pairs in each group, before checking the negatives. Differences in wording and issue difficulty may go together. The chart shows an association. To see whether a ranker can handle symptoms alone, we should report performance for the group with neither clue.

**Transition** — Now apply both rules. If we lose three quarters of the pairs, do we lose three quarters of the problems too?

**Evidence** — [Viet’s Chapter 2 update](https://github.com/RainAllDay-vn/Data-Science-Project/blob/e3ae48b0810267859c68b60b8e095331acf1759b/reports/final-report/content/Chapter2.tex) · [Original chart](eda-review-e3ae48b/eda_lexical_shortcut.png)

---

## Slide 17 — Most tasks survive filtering

**On screen · EDA of coverage**

The average falls from **6.75 to 2.29 pairs per task**.

**Plot data — retention from Step 6 to Step 7**

| Counting unit | Before | After | Retained |
|---|---:|---:|---:|
| Issue–function pairs | 890,725 | 214,489 | 24.1% |
| Distinct tasks | 131,887 | 93,755 | 71.1% |
| Repositories with at least one pair | 4,548 | 4,323 | 95.1% |

A task survives if at least one target remains.

**Speaker notes**

Each bar uses its own Step 6 total. For example, 4,323 contributing repositories divided by 4,548 gives 95.1%. We exclude empty outputs from both counts. The contrast between pairs and tasks matters. The model still sees many different problems, but it sees fewer target functions associated with them. That could reduce noisy labels, or it could discard useful parts of complex fixes. The chart measures coverage. We need a separate experiment to judge the effect on learning.

**Transition** — Keeping most contributing projects sounds encouraging. Do those projects contribute similar amounts of data?

**Evidence** — Final report §2.5, Table 2.1 and Figure 2.6. [Pair and task counts](../reports/final-report/figures/eda_funnel_pairs_tasks.png) · [Repository counts in Cell 4](../notebooks/eda/eda.outputs.md). The two averages divide pairs by distinct tasks within each stage.

---

## Slide 18 — Large repositories can yield very different training sets

**On screen · EDA of repository imbalance**

Across 7,661 repositories, including empty results · Median 2 · Mean 28 filtered pairs.

**Plot data — examples selected from the five largest expanded contributors**

| Repository | Scored pairs | Filtered pairs | Retained |
|---|---:|---:|---:|
| plotly.py | 15,589 | 288 | 1.8% |
| pulumi-cloudflare | 12,529 | 24 | 0.2% |
| modin | 9,737 | 1,951 | 20.0% |

modin kept 1,951 pairs. pulumi-cloudflare kept 24 despite starting with more.

**Speaker notes**

The reported distribution includes 7,661 repositories, including those with zero pairs. That is why its average differs from an average over only the contributing repositories on Slide 17. Look at modin and pulumi-cloudflare. Modin starts with fewer pairs but retains 1,951 compared with 24. These projects illustrate variation. They do not establish a causal relationship between size and retention. When we split by repository, we should check the size mix and report results both per task and averaged across projects.

Dividing the same 214,489 filtered pairs by the 4,323 contributing repositories gives a mean of 49.6. The larger denominator includes projects with zero pairs. The mining audit covers 7,661 repositories, while discovery identified 7,766. The aggregate counts do not establish the reason for this difference.

The two other examples are pulumi-grafana (13,524 scored, 109 retained) and pulumi-snowflake (9,585 scored, 103 retained).

**Transition** — Even a balanced split can give a misleading result if we misunderstand the labels or repeated queries.

**Evidence** — EDA report pp. 6–9, [repository statistics in Cells 9–12](../notebooks/eda/eda.outputs.md) · [Distribution chart](../reports/final-report/figures/eda_repository_skew.png). Final report §§2.5 and 5.1 caution against treating the repository-weighted tier statistic as a share of globally distinct tasks.

---

## Slide 19 — What did the label audit actually verify?

**On screen**

| Count | Audit finding |
| --- | --- |
| 0 | Targets in their own negative pools across Steps 5–7 |
| 122,353 | Extra occurrences of identical queries after filtering |
| 3,839 | Repeated target-code occurrences after filtering |

Split by repository. Keep task rows together. Check query and code overlap.

**Speaker notes**

The automated check compares target identities. It cannot determine which unchanged functions are useful to a developer. No manual relevance audit was reported for this snapshot. The repeated query count measures extra occurrences within repository-level processing, not the number of duplicated tasks. In the hypothetical two-target example, two rows already share one issue. A random row split could put one in training and the other in testing. We should split entire repositories and explicitly check overlap in task identifiers, queries and code.

For instance, an unchanged method like __setattr__ may still help a developer diagnose the EasyDict bug.

**Transition** — We have 214,489 filtered pairs across 93,755 tasks in 4,323 contributing repositories. How can we use them to rank functions for a new issue?

**Evidence** — Final report §§2.4–2.6. [Identity and repetition checks in Cell 38](../notebooks/eda/eda.outputs.md) · EDA report pp. 18–20.

---

# Part 3 · Methodology

---

## Slide 20 — Retrieval Framework

**On screen**

Every method searches the same pre-fix code.

1. **Build the pool** — Extract eligible functions.
2. **Score** — Compare each function with the issue.
3. **Rank** — Return names and paths in score order.

The historical patch supplies labels for evaluation.

**Speaker notes**

The function pool defines what a method can find. If a parser missed a method or the fix created a new one, no ranker can recover it from this pool. Keeping the revision and extraction rules fixed lets us compare how the scoring rules behave.

**Transition** — The simplest scoring rule looks for words the report and code share.

**Evidence** — Final report §3.1

---

## Slide 21 — BM25 Lexical Retrieval

**On screen**

Issue #46 · `pop(k, d)` fails with AttributeError.

Candidate · `EasyDict.pop`

Symptom only · “The app crashes when no theme is set.”

Rare matching terms carry more weight.

**Speaker notes**

BM25 is our proposed lexical baseline. An identifier or exception can point to a useful function when it occurs in only a few candidates. Tokenization matters. For example, splitting a Python name at underscores lets a query match one part of the name. We would fix those choices before testing.

BM25 also adjusts for document length and gives repeated terms diminishing returns.

**Transition** — Can we compare the meaning of two descriptions even when their words differ?

**Evidence** — Final report §3.2

---

## Slide 22 — Pretrained Code Embeddings

**On screen**

Issue → Text encoder → Issue vector

Code → Code encoder → Function vectors

Rank by cosine similarity in a shared vector space. Reuse function vectors for the same snapshot.

**Speaker notes**

A dense encoder might connect a missing theme setting to a missing dictionary key even when the wording differs. It encodes each side independently, so we can reuse the code vectors. We still need a held-out comparison to learn whether this helps. The mining model, the application checkpoint and this proposed baseline serve different roles.

The pretrained baseline receives no further training on these pairs.

**Transition** — How could we adapt that ranking to the examples we collected?

**Evidence** — Final report §3.3

---

## Slide 23 — Fine-Tuning and Reranking

**On screen**

Training goal for EasyDict #46 · Score pop() above __setattr__().

Search · Retrieve a shortlist → Score each function jointly with the issue → Reorder.

A reranker cannot recover a function missing from the shortlist.

**Speaker notes**

For EasyDict issue #46, the training objective favors pop over __setattr__. We must exclude other known targets for the same issue from negatives. A second model could then examine a small set of candidates in more detail. These are proposed comparisons. The preparation scripts alone do not establish a performance gain.

**Transition** — How do we test these methods without exposing the answers during training?

**Evidence** — Final report §3.4

---

# Part 4 · Experiments and Evaluation

---

## Slide 24 — Evaluation Protocol

**On screen**

Split whole repositories before filtering or tuning.

1. **Training** — Fit the model.
2. **Validation** — Choose settings on separate projects.
3. **Test** — Compare models on the same unseen projects.

Audit shared identifiers, repeated queries and copied code across splits.

**Speaker notes**

A random pair split could put the same multi-function issue in both training and test. Even a task split can expose project conventions. We will record repository and task IDs, the seed and data versions. Each method gets the same pre-fix snapshot, candidates and labels. We will account separately for tasks with no eligible target.

**Transition** — What should count as success when a fix changes several functions?

**Evidence** — Final report §5.1

---

## Slide 25 — Ranking Metrics

**On screen**

Illustrative ranking · Targets at positions 2 and 8

| Metric | Calculation | This query |
| --- | --- | --- |
| Reciprocal rank | 1 ÷ 2 | 0.50 |
| Recall@5 | 1 of 2 targets | 50% |
| Recall@10 | 2 of 2 targets | 100% |
| All-positive coverage@10 | Both targets found | Yes |

MRR averages reciprocal rank across queries. Evaluation positions start at 1.

**Speaker notes**

These numbers describe one invented ranking. For the full evaluation, we average each measure across eligible queries. A method can score well on the first hit while missing a second function. If the second target fell to position eleven, reciprocal rank would stay the same, recall at ten would halve and full coverage would fall to zero for this issue.

Mining ranks start at zero. For this evaluation, the first result is position one.

**Transition** — Which methods will we compare under these rules?

**Evidence** — Final report §5.2

---

## Slide 26 — Comparison of Ranking Methods

**On screen**

Planned comparison · Same issues and candidates

| Method | What we test |
| --- | --- |
| BM25 | How far can shared words take us? |
| Pretrained encoder | Does vector similarity help beyond keyword matching? |
| Fine-tuned encoder | Does training on past fixes improve retrieval? |
| Optional reranker | Does reordering a fixed shortlist help? |

Report first hit, recall and full coverage. Held-out scores are pending.

**Speaker notes**

We will compare methods on identical query IDs. For each metric, we will report uncertainty, query counts and the range of candidate pool sizes. A reranker sees only a shortlist, so we will name its first-stage retriever and report the end-to-end result. The report has no completed comparison table yet.

**Transition** — How can we separate the effect of filtering from the choice of test examples?

**Evidence** — Final report §5.3

---

## Slide 27 — Filtering and Label Ablations

**On screen**

Median mining rank changes from 95 to 2. Does training improve?

Same model and settings → A before Step 7 vs. B after Step 7 → Same unseen projects, issues, candidates and labels.

Reserve test issues before filtering. Record training sizes.

**Speaker notes**

The same scorer helped select these pairs. A better median after selection tells us which examples survived. To test learning, we must keep difficult examples in the evaluation. In separate runs, vary negative selection and test how including test functions or asynchronous code changes label coverage. Also group results by issue completeness. Compare common eligible cases when extraction rules change.

**Transition** — If a method misses a target, what should we inspect first?

**Evidence** — Final report §5.4

---

## Slide 28 — Error Analysis

**On screen**

- **Extraction** — Was the target in the candidate pool?
- **Ranking** — Did different wording or a multi-function fix hide it?
- **Labels** — Did the patch miss useful code or include unrelated edits?

For EasyDict #46, how soon would a developer find EasyDict.pop()?

**Speaker notes**

We will sample complete misses and partial hits across projects, issue lengths and patch sizes. Reviewers will compare the query, candidates, source and patch and record disagreements. Reviewing only positive labels cannot tell us how many useful functions are missing. We must also inspect unlabeled candidates. These are hypotheses to test, and the audit will determine how often each occurs.

**Transition** — Let’s see how a developer would use the ranked list in a live search.

**Evidence** — Final report §5.5

---

## Slide 29 — Live Demonstration

-----
Some notes for the pipeline presenter professor may ask later: 
Potential addition	What it demonstrates
Data source selection	Why PyPI and GitHub were selected
Collection architecture	How large-scale collection is organized
Data integration	How issue, PR, commit and patch records are connected
Function extraction challenges	AST parsing, patch mapping and unsupported cases
Computational challenges	Scoring large candidate pools and managing resources
Dataset storage and organization	Parquet, repository partitioning and intermediate datasets