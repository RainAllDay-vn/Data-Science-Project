# Master placeholder checklist

**Active missing marker occurrences: 141.** These count manuscript source markers, not unique pieces of evidence; table cells displayed as TBD remain individual active markers.
**Inactive figure fallback occurrences: 4.** Their image files currently exist and the fallback text is not rendered. Total source occurrences: 145.

## Highest-priority evidence

1. Frozen repository split and comparable benchmark metrics, confidence intervals, counts and exclusions.
2. Manual label-audit design, annotations, agreement and findings.
3. Data snapshots, dated EDA revision, collection and attrition manifests, and leakage checks.
4. Model and training checkpoint provenance, configuration, citations and reproducible run logs.
5. Verified held-out demo cases, rankings, diff checks and screenshots, plus member sign-off.

## Cover and administrative confirmations

- [ ] Confirm course title, course number, semester and submission date in `includes/course-info.tex`.
- [ ] Confirm instructor and cover details in `includes/teacher-info.tex`; remove or confirm unused office, hours, phone and email before displaying them.
- [ ] Confirm all student names, IDs and email addresses against the official roster and cover.
- [ ] Confirm each member’s contribution, deliverable and final approval.

## Active manuscript markers

### content/Preface.tex

- [ ] `content/Preface.tex:6` — placeholder: completed benchmark results and uncertainty
- [ ] `content/Preface.tex:6` — placeholder: verified demonstration screenshots
- [ ] `content/Preface.tex:6` — placeholder: team-member confirmations
### content/Chapter1.tex

- [ ] `content/Chapter1.tex:11` — placeholder: verify the example's membership and prediction in a held-out evaluation before presenting it as a test case
- [ ] `content/Chapter1.tex:24` — placeholder: verify the checkpoint and configuration used for the historical mining run
- [ ] `content/Chapter1.tex:24` — placeholder: provide verified citations and configurations for the lexical baseline and encoder
- [ ] `content/Chapter1.tex:31` — placeholder: report final held-out quantitative answers to RQ1 and the baseline comparisons
- [ ] `content/Chapter1.tex:33` — placeholder: report the audit protocol, held-out subgroup results, and quantitative answer to RQ2
- [ ] `content/Chapter1.tex:35` — placeholder: verify the final split and report the controlled filtering comparison and quantitative answer to RQ3
### content/Chapter2.tex

- [ ] `content/Chapter2.tex:18` — placeholder: recover collection failure counts and denominators from run logs
- [ ] `content/Chapter2.tex:27` — placeholder: document the actual deduplication and cleaning logs
- [ ] `content/Chapter2.tex:27` — placeholder: verify whether and how code blocks and tracebacks were transformed in the collected issue text
- [ ] `content/Chapter2.tex:29` — placeholder: recover per-stage missing-link, checkout, patch and parse-failure counts with their denominators
- [ ] `content/Chapter2.tex:43` — placeholder: record the dated immutable EDA revision and notebook or export location for each statistic and figure
- [ ] `content/Chapter2.tex:80` — placeholder: report audit sampling design, annotator agreement and positive/negative error rates
- [ ] `content/Chapter2.tex:91` — placeholder: reconcile snapshot dates, populations, processing runs and count units using original manifests
- [ ] `content/Chapter2.tex:111` — placeholder: verify the historical mining checkpoint and training checkpoint from saved run configuration
### content/Chapter3.tex

- [ ] `content/Chapter3.tex:24` — placeholder: Verify and cite the BM25 formulation and its original source.
- [ ] `content/Chapter3.tex:28` — placeholder: Identify the project BM25 implementation and IDF variant.
- [ ] `content/Chapter3.tex:28` — placeholder: Record the selected BM25 $k_1$ and $b$.
- [ ] `content/Chapter3.tex:28` — placeholder: Record the exact query and function tokenization, identifier splitting, and indexed fields.
- [ ] `content/Chapter3.tex:38` — placeholder: Verify and cite the relevant CodeRankEmbed and bi-encoder sources.
- [ ] `content/Chapter3.tex:42` — placeholder: Verify the exact pooling configuration and tokenizer of the deployed checkpoint.
- [ ] `content/Chapter3.tex:44` — placeholder: Verify and cite CodeBERT.
- [ ] `content/Chapter3.tex:44` — placeholder: Confirm the exact historical mining checkpoint and revision.
- [ ] `content/Chapter3.tex:44` — placeholder: Confirm the fine-tuning base checkpoint, output revision, and training run.
- [ ] `content/Chapter3.tex:49` — placeholder: Verify and cite the contrastive objective or InfoNCE if actually used.
- [ ] `content/Chapter3.tex:49` — placeholder: Record the exact loss function and temperature, if applicable.
- [ ] `content/Chapter3.tex:49` — placeholder: Record training batch size, learning rate, and epochs.
- [ ] `content/Chapter3.tex:49` — placeholder: Record the hard-negative count and sampling policy used by the training run.
- [ ] `content/Chapter3.tex:49` — placeholder: Provide training logs and checkpoint provenance.
- [ ] `content/Chapter3.tex:53` — placeholder: Verify and cite a cross-encoder reranking source.
- [ ] `content/Chapter3.tex:53` — placeholder: Specify the actual reranker architecture, checkpoint, shortlist size, and inference procedure if evaluated.
### content/Chapter4.tex

- [ ] `content/Chapter4.tex:86` — placeholder: verify remaining retry and recovery behavior
- [ ] `content/Chapter4.tex:86` — placeholder: record verified environment and dependency lock versions
- [ ] `content/Chapter4.tex:86` — placeholder: record hardware and cloud configuration
- [ ] `content/Chapter4.tex:86` — placeholder: measure end-to-end pipeline runtime and conditions
- [ ] `content/Chapter4.tex:127` — placeholder: capture observed ranked response with function path, name, rank, and score
- [ ] `content/Chapter4.tex:127` — placeholder: measure live request latency and state cache and hardware conditions
### content/Chapter5.tex

- [ ] `content/Chapter5.tex:22` — placeholder: counts
- [ ] `content/Chapter5.tex:23` — placeholder: counts
- [ ] `content/Chapter5.tex:24` — placeholder: counts
- [ ] `content/Chapter5.tex:25` — placeholder: seed and date
- [ ] `content/Chapter5.tex:26` — placeholder: SHA and snapshot
- [ ] `content/Chapter5.tex:27` — placeholder: audit output
- [ ] `content/Chapter5.tex:74` — placeholder: final tie and zero-positive policy and counts
- [ ] `content/Chapter5.tex:93` — placeholder: score, CI
- [ ] `content/Chapter5.tex:93` — placeholder: score, CI
- [ ] `content/Chapter5.tex:93` — placeholder: score, CI
- [ ] `content/Chapter5.tex:93` — placeholder: score, CI
- [ ] `content/Chapter5.tex:93` — placeholder: $n$
- [ ] `content/Chapter5.tex:93` — placeholder: stats
- [ ] `content/Chapter5.tex:94` — placeholder: score, CI
- [ ] `content/Chapter5.tex:94` — placeholder: score, CI
- [ ] `content/Chapter5.tex:94` — placeholder: score, CI
- [ ] `content/Chapter5.tex:94` — placeholder: score, CI
- [ ] `content/Chapter5.tex:94` — placeholder: $n$
- [ ] `content/Chapter5.tex:94` — placeholder: stats
- [ ] `content/Chapter5.tex:95` — placeholder: score, CI
- [ ] `content/Chapter5.tex:95` — placeholder: score, CI
- [ ] `content/Chapter5.tex:95` — placeholder: score, CI
- [ ] `content/Chapter5.tex:95` — placeholder: score, CI
- [ ] `content/Chapter5.tex:95` — placeholder: $n$
- [ ] `content/Chapter5.tex:95` — placeholder: stats
- [ ] `content/Chapter5.tex:96` — placeholder: score, CI
- [ ] `content/Chapter5.tex:96` — placeholder: score, CI
- [ ] `content/Chapter5.tex:96` — placeholder: score, CI
- [ ] `content/Chapter5.tex:96` — placeholder: score, CI
- [ ] `content/Chapter5.tex:96` — placeholder: $n$
- [ ] `content/Chapter5.tex:96` — placeholder: stats
- [ ] `content/Chapter5.tex:122` — placeholder: settings
- [ ] `content/Chapter5.tex:122` — placeholder: result
- [ ] `content/Chapter5.tex:122` — placeholder: result
- [ ] `content/Chapter5.tex:122` — placeholder: $n$
- [ ] `content/Chapter5.tex:123` — placeholder: cohorts
- [ ] `content/Chapter5.tex:123` — placeholder: result
- [ ] `content/Chapter5.tex:123` — placeholder: result
- [ ] `content/Chapter5.tex:123` — placeholder: $n$
- [ ] `content/Chapter5.tex:124` — placeholder: slices
- [ ] `content/Chapter5.tex:124` — placeholder: result
- [ ] `content/Chapter5.tex:124` — placeholder: result
- [ ] `content/Chapter5.tex:124` — placeholder: $n$
- [ ] `content/Chapter5.tex:125` — placeholder: settings
- [ ] `content/Chapter5.tex:125` — placeholder: result
- [ ] `content/Chapter5.tex:125` — placeholder: result
- [ ] `content/Chapter5.tex:125` — placeholder: $n$
- [ ] `content/Chapter5.tex:126` — placeholder: scopes
- [ ] `content/Chapter5.tex:126` — placeholder: result
- [ ] `content/Chapter5.tex:126` — placeholder: result
- [ ] `content/Chapter5.tex:126` — placeholder: $n$
- [ ] `content/Chapter5.tex:133` — figplaceholder: Planned Recall@K and MRR comparison curves with cohorts, uncertainty, and sample counts
- [ ] `content/Chapter5.tex:157` — placeholder: count
- [ ] `content/Chapter5.tex:157` — placeholder: case
- [ ] `content/Chapter5.tex:158` — placeholder: count
- [ ] `content/Chapter5.tex:158` — placeholder: case
- [ ] `content/Chapter5.tex:159` — placeholder: count
- [ ] `content/Chapter5.tex:159` — placeholder: case
- [ ] `content/Chapter5.tex:160` — placeholder: count
- [ ] `content/Chapter5.tex:160` — placeholder: case
- [ ] `content/Chapter5.tex:161` — placeholder: count
- [ ] `content/Chapter5.tex:161` — placeholder: case
- [ ] `content/Chapter5.tex:162` — placeholder: count
- [ ] `content/Chapter5.tex:162` — placeholder: case
- [ ] `content/Chapter5.tex:167` — placeholder: estimate, interval, denominator
- [ ] `content/Chapter5.tex:167` — placeholder: estimate, interval, denominator and reference
- [ ] `content/Chapter5.tex:167` — placeholder: audited cases and source references
### content/Chapter6.tex

- [ ] `content/Chapter6.tex:9` — placeholder: verified held-out PR URL
- [ ] `content/Chapter6.tex:9` — placeholder: repository
- [ ] `content/Chapter6.tex:9` — placeholder: full base commit SHA
- [ ] `content/Chapter6.tex:9` — placeholder: evidence of split membership and case selection rationale
- [ ] `content/Chapter6.tex:22` — figplaceholder: Future screenshot: PR input and candidate summary, including the base commit and candidate counts.
- [ ] `content/Chapter6.tex:33` — figplaceholder: Future screenshot: ranked functions with similarity scores and an expanded source-code viewer.
- [ ] `content/Chapter6.tex:58` — placeholder: version, latency
- [ ] `content/Chapter6.tex:58` — placeholder: IDs and ranks
- [ ] `content/Chapter6.tex:58` — placeholder: verified modified functions and diff
- [ ] `content/Chapter6.tex:59` — placeholder: version, latency
- [ ] `content/Chapter6.tex:59` — placeholder: IDs and ranks
- [ ] `content/Chapter6.tex:59` — placeholder: hits, misses, ambiguity and diff
- [ ] `content/Chapter6.tex:60` — placeholder: version, latency
- [ ] `content/Chapter6.tex:60` — placeholder: IDs and ranks
- [ ] `content/Chapter6.tex:60` — placeholder: in-scope misses and diff
### content/Chapter7.tex

- [ ] `content/Chapter7.tex:15` — placeholder: Insert Chapter 5 held-out ranking results, metrics, and uncertainty.
- [ ] `content/Chapter7.tex:15` — placeholder: Insert Chapter 5 issue-completeness analysis and its limitations.
- [ ] `content/Chapter7.tex:15` — placeholder: Insert Chapter 5 audited-label findings and their effect on evaluation.
- [ ] `content/Chapter7.tex:15` — placeholder: Insert Chapter 5 controlled filtering comparison on a fixed test set.
- [ ] `content/Chapter7.tex:15` — placeholder: Insert Chapter 5 model-selection conclusion with comparative results and practical trade-offs.
### content/Chapter8.tex

- [ ] `content/Chapter8.tex:15` — placeholder: Confirm responsibilities
- [ ] `content/Chapter8.tex:15` — placeholder: Confirm deliverable links
- [ ] `content/Chapter8.tex:16` — placeholder: Confirm responsibilities
- [ ] `content/Chapter8.tex:16` — placeholder: Confirm deliverable links
- [ ] `content/Chapter8.tex:17` — placeholder: Confirm responsibilities
- [ ] `content/Chapter8.tex:17` — placeholder: Confirm deliverable links
- [ ] `content/Chapter8.tex:18` — placeholder: Confirm responsibilities
- [ ] `content/Chapter8.tex:18` — placeholder: Confirm deliverable links
- [ ] `content/Chapter8.tex:19` — placeholder: Confirm responsibilities
- [ ] `content/Chapter8.tex:19` — placeholder: Confirm deliverable links
- [ ] `content/Chapter8.tex:39` — placeholder: Confirm
- [ ] `content/Chapter8.tex:40` — placeholder: Confirm
- [ ] `content/Chapter8.tex:41` — placeholder: Confirm
- [ ] `content/Chapter8.tex:42` — placeholder: Confirm
- [ ] `content/Chapter8.tex:43` — placeholder: Confirm

## Inactive existing-figure fallbacks

- `content/Chapter2.tex:49` — EDA function and negative-pool breadth (fallback only; figure exists)
- `content/Chapter2.tex:73` — EDA pairs and tasks funnel (fallback only; figure exists)
- `content/Chapter2.tex:84` — EDA rank and identity audit (fallback only; figure exists)
- `content/Chapter5.tex:36` — Pre-split repository-tier planning chart unavailable (fallback only; figure exists)
