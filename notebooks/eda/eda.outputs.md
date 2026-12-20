# Notebook Outputs (Read-Only)

## Cell 4 (`f6a7b8c9`, In [3])

```text
                                                                                  Value
Pipeline Stage                Metric                                                   
1. PyPI Package Ranking       Packages ranked                                    11,000
2. GitHub Repository Filter   Valid GitHub repositories                           7,766
3. PR & Issue Scraping        Repositories with candidate tasks                   7,769
                              Candidate task instances                          396,124
                              Repositories with pull requests                     7,773
                              Pull requests collected                         3,779,509
4. Task-Instance Assembly     Repositories with assembled tasks                   5,572
                              Assembled task instances                          260,639
5. Function-Level Pair Mining Repositories processed                              7,661
                              Repositories with >= 1 pair                         4,548
                              Repositories with 0 pairs                           3,113
                              Mined query-function pairs                        893,467
                              Distinct task instances                           131,895
6. Instance Expansion         Repositories processed                              7,654
                              Repositories with >= 1 pair                         4,548
                              Repositories with 0 pairs                           3,106
                              Expanded training pairs                           890,725
                              Distinct task instances                           131,887
7. Quality Filtering          Repositories processed                              7,654
                              Repositories with >= 1 pair                         4,323
                              Repositories with 0 pairs                           3,331
                              Filtered training pairs                           214,489
                              Distinct task instances                            93,755
Stage Attrition               Repositories dropped (Step 5 -> Step 6)                 7
                              Repositories lost (Step 6 -> Step 7)                    0
                              Pair retention (Step 5 -> Step 6)                   99.7%
                              Pair retention (Step 6 -> Step 7)                   24.1%
                              Distinct-instance retention (Step 6 -> Step 7)      71.1%
```

## Cell 6 (`c9d0e1f2`, In [4])

**stdout:**
```text
Representative repository: JDonaghy/code-coordinator (1,197 examples)
```

```text
                                                                          Issue / PR Query (excerpt)  \
Task Instance                                                                                          
JDonaghy__code-coordinator-71   Worker question/STUCK detection — surface decision points to coor...   
JDonaghy__code-coordinator-870  seam: OpenAPI spec + served Swagger/ReDoc for the agent/daemon/da...   

                                                    Target Function   Score  Rank  
Task Instance                                                                      
JDonaghy__code-coordinator-71                   coord/cli.py/notify  207.12     9  
JDonaghy__code-coordinator-870  coord/dashboard/server.py/build_app  290.00     0
```

## Cell 7 (`d0e1f2a3`, In [5])

```text
                                                      Description     Type    Completeness Unique Values
Field                                                                                                   
Task Instance ID          Unique identifier for the issue/PR task     Text  100.0% (1,197)           647
Repository                  Source GitHub repository (owner/name)     Text  100.0% (1,197)             1
Base Commit                      Git commit hash prior to the fix     Text  100.0% (1,197)           593
Issue / PR Query             Natural-language problem description     Text  100.0% (1,197)           647
Target Function ID    File path and symbol of the target function     Text  100.0% (1,197)           671
Target Function Code           Source code of the target function     Text  100.0% (1,197)         1,195
Relevance Score                          Retrieval matching score  Decimal  100.0% (1,197)           618
Relevance Rank               Rank position of the target function  Integer  100.0% (1,197)            11
```

## Cell 9 (`f2a3b4c5`, In [6])

```text
                                Pair Mining (Step 5) Instance Expansion (Step 6) Quality Filtering (Step 7)
Statistic                                                                                                  
Repositories                                   7,661                       7,661                      7,661
Mean                                           116.6                       116.3                       28.0
Standard deviation                             530.8                       523.8                       85.0
Median                                             3                           3                          2
Interquartile range (IQR)                         40                          40                         18
Median absolute deviation (MAD)                    3                           3                          2
10th percentile                                    0                           0                          0
90th percentile                                  226                         226                         71
99th percentile                                1,955                       1,955                        392
5% trimmed mean                                 40.4                        40.4                       14.0
Gini coefficient                               0.897                       0.897                      0.846
```

## Cell 10 (`a3b4c5d6`, In [7])

```text
                                 Repositories Share of Corpus
Repository Tier (Expanded Pairs)                             
Zero (0)                                3,113           40.6%
Small (1-5)                             1,173           15.3%
Medium (6-30)                           1,235           16.1%
Large (31-100)                            917           12.0%
Heavy (>100)                            1,223           16.0%
```

## Cell 12 (`c6d7e8a9`, In [8])

```text
                  Mined Pairs (Step 5) Expanded Pairs (Step 6) Filtered Pairs (Step 7) Step 6 -> 7 Retention
Repository                                                                                                  
plotly.py                       15,589                  15,589                     288                  1.8%
pulumi-grafana                  13,524                  13,524                     109                  0.8%
pulumi-cloudflare               12,529                  12,529                      24                  0.2%
modin                            9,737                   9,737                   1,951                 20.0%
pulumi-snowflake                 9,585                   9,585                     103                  1.1%
```

## Cell 13 (`b4c5d6e7`, In [9])

```text
              Mined Pairs (Step 5) Expanded Pairs (Step 6)                      Reason
Repository                                                                            
ripgrep                          0                       0  Zero mined pairs to expand
scalar                           0                       0  Zero mined pairs to expand
sccache                          0                       0  Zero mined pairs to expand
sentry-cli                       0                       0  Zero mined pairs to expand
strict-kwargs                    0                       0  Zero mined pairs to expand
typos                            0                       0  Zero mined pairs to expand
zizmor                           0                       0  Zero mined pairs to expand
```

## Cell 15 (`d6e7f8a9`, In [10])

![cell 15 output](eda_assets/cell_15_0.png)

![cell 15 output](eda_assets/cell_15_1.png)

![cell 15 output](eda_assets/cell_15_2.png)

## Cell 19 (`4a5b6c7d`, In [12])

```text
                                                 Value
Measure                                               
Total PyPI Packages                             11,000
Valid GitHub Links                       9,512 (86.5%)
Missing Links                                    1,454
Non-GitHub Links                                    28
Unparseable Links                                    6
Distinct Repositories                            7,766
Shared Repositories (Multiple Packages)            282
Median Stars — Retained                            351
Median Stars — Dropped                             746
Median Rank — Retained                         5,395.5
Median Rank — Dropped                          6,052.5
```

## Cell 20 (`5a6b7c8d`, In [13])

```text
                               Packages Sharing Repository  \
Repository                                                   
youtype/mypy_boto3_builder                             398   
Azure/azure-sdk-for-python                             169   
ronaldoussoren/pyobjc                                  144   
python/typeshed                                        133   
googleapis/google-cloud-python                         113   

                                                                                         Sample Packages  
Repository                                                                                                
youtype/mypy_boto3_builder                        mypy-boto3-s3, boto3-stubs, mypy-boto3-sqs (+395 more)  
Azure/azure-sdk-for-python                    azure-core, azure-identity, azure-storage-blob (+166 more)  
ronaldoussoren/pyobjc           pyobjc-core, pyobjc-framework-cocoa, pyobjc-framework-quartz (+141 more)  
python/typeshed                                 types-requests, types-pyyaml, types-protobuf (+130 more)  
googleapis/google-cloud-python        googleapis-common-protos, google-auth, google-api-core (+110 more)
```

## Cell 21 (`6a7b8c9d`, In [14])

```text
                                   Repositories Share of Discovered
Coverage Check                                                     
Discovered Repositories                   7,766              100.0%
Missing from Task Scraping                   74                1.0%
Missing from Pull-Request Scraping           71                0.9%
```

## Cell 22 (`7a8b9c0d`, In [15])

![cell 22 output](eda_assets/cell_22_0.png)

![cell 22 output](eda_assets/cell_22_1.png)

## Cell 26 (`5a6b7c9d`, In [17])

```text
                                           Raw Tasks Deduplicated Tasks
Measure                                                                
Tasks Analysed                               396,124            260,639
Problem Statement — Median Words                 126                131
Problem Statement — Median Characters          1,012              1,061
Hints — Median Words                               0                  7
Hints — Median Characters                          0                 44
Short Problem Statements (< 50 Characters)      1.4%               1.3%
Short Hints (< 50 Characters)                  55.7%              50.4%
Files Changed — Median                             2                  2
Diff Hunks — Median                                4                  4
Lines Added — Median                              20                 20
Lines Deleted — Median                             5                  5
```

## Cell 27 (`6b7c8d9e`, In [18])

```text
                                Value
Measure                              
Earliest Task Creation     2011-01-14
Latest Task Creation       2026-11-06
Time Span                  5,775 days
Time Span (Approx. Years)  15.8 years
```

## Cell 28 (`7b8c9d0e`, In [19])

![cell 28 output](eda_assets/cell_28_0.png)

![cell 28 output](eda_assets/cell_28_1.png)

## Cell 31 (`6d6e6f60`, In [20])

```text
                                                              Value
Measure                                                            
Repositories Mined                                            7,661
Training Pairs Scanned                                      893,467
Modified Functions per Instance — Median                          2
Modified Functions per Instance — Mean                          6.8
Modified Functions per Instance — 90th Percentile                10
Negative Pool Size — Median                                   1,087
Negative Pool Size — Mean                                     4,216
Negative Pool Size — 90th Percentile                          8,834
Negative Pool Size — 99th Percentile                         56,981
Target Function Code Length — Median (Characters)               824
Target Function Code Length — 90th Percentile (Characters)    3,759
Negative Code Length — Median (Characters)                      419
Negative Code Length — 90th Percentile (Characters)           1,781
Repositories with No Mined Tasks                              40.6%
Repositories with No Expanded Pairs                           40.6%
```

## Cell 33 (`6f7a8b9c`, In [21])

![cell 33 output](eda_assets/cell_33_0.png)

![cell 33 output](eda_assets/cell_33_1.png)

## Cell 37 (`7a8b9c0e`, In [23])

```text
                                          Mined Pairs Expanded Pairs Filtered Pairs
Measure                                                                            
Pairs Scored                                        —        890,725        214,489
Median Relevance Score                              —          118.4          241.2
Median Target Rank                                  —             95              2
Targets Within Cutoff (Rank 0-10)                   —          24.3%         100.0%
Targets Beyond Cutoff (Rank > 10)                   —          75.7%           0.0%
Pairs with Hard Negatives (Ranks 3-25)              —        888,412        214,489
Hard Negatives per Pair — Median                    —             23             23
Positive-minus-Hard-Negative Gap — Median           —          -80.9           10.5
```

## Cell 38 (`7b9c0d1f`, In [24])

```text
                                               Mined Pairs Expanded Pairs Filtered Pairs
Leakage Check                                                                           
Pairs Audited                                      893,467        890,725        214,489
Positive Found Among Its Negatives                       0              0              0
Contamination Rate                                    0.0%           0.0%           0.0%
Duplicate Queries (Exact)                          764,818        762,084        122,353
Duplicate Queries (Whitespace-Insensitive)         764,819        762,085        122,354
Duplicate Target Code (Exact)                       39,029         38,906          3,839
Duplicate Target Code (Whitespace-Insensitive)      42,328         42,205          4,051
Positive-minus-Strongest-Negative Gap — Median           —         -113.4           10.5
```

## Cell 39 (`7c0d1e2a`, In [25])

```text
                                                                          Value
Split Check                                                                    
Repositories — Zero (0) Pairs                                             3,113
Repositories — Small (1-5) Pairs                                          1,173
Repositories — Medium (6-30) Pairs                                        1,235
Repositories — Large (31-100) Pairs                                         917
Repositories — Heavy (>100) Pairs                                         1,223
Filtered Instances in Large + Heavy Repositories                          92.6%
Instances Spanning Multiple Repositories                                      0
Repositories Spanning Multiple Tiers                                          0
Split Overlap Verdict                             Clean — no overlap violations
```

## Cell 41 (`7f0a1b2c`, In [26])

![cell 41 output](eda_assets/cell_41_0.png)

![cell 41 output](eda_assets/cell_41_1.png)

## Cell 44 (`8b0c1d2e`, In [27])

```text
                                                                                     Observed Signal  \
Pipeline Stage                                                                                         
1. Corpus Funnel     893,467 mined pairs shrink to 214,489 filtered examples; 24.1% of expanded p...   
2. Sourcing & Links  86.5% of 11,000 packages resolve to a GitHub repository; 7,766 distinct repo...   
3. Tasks & Patches   Median problem statement runs 131 words against 7 hint words; 50.4% of tasks...   
4. Function Pools    A typical fix modifies 2 functions (90th percentile 10); negative pools hold...   
5. Cutoffs & Splits  24.3% of expanded pairs reach the top-10 cutoff before filtering versus 100....   

                                                                          Engineering Recommendation  
Pipeline Stage                                                                                        
1. Corpus Funnel     Corpus funnel: size training and evaluation budgets around the 214,489 examp...  
2. Sourcing & Links  Sourcing: deduplicate the 282 multi-package repositories before scraping so ...  
3. Tasks & Patches   Task assembly: build retrieval prompts from the full problem statement rathe...  
4. Function Pools    Pair mining: group training examples by task instance, since one issue commo...  
5. Cutoffs & Splits  Quality gates: keep the top-10 relevance cutoff and re-run the contamination...
```
