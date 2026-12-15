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
