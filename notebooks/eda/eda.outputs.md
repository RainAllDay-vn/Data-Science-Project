# Notebook Outputs (Read-Only)

## Cell 2 (`c3d4e5f6`, In [1])

**stdout:**
```text
eda_helpers package: /home/ubuntu/Workspace/Personal Projects/DS/notebooks/eda/eda_helpers
```

## Cell 3 (`d4e5f6a7`, In [2])

**stdout:**
```text
DATA_DIR       -> /home/ubuntu/Workspace/Personal Projects/DS/data
EDA_CACHE_DIR  -> /home/ubuntu/Workspace/Personal Projects/DS/data/eda_cache
CHART_DIR      -> /home/ubuntu/Workspace/Personal Projects/DS/data/eda_cache/charts
SELECTED_REPOS -> None
RAM cap        -> 1,536 MB (override via the EDA_MAX_RAM_MB env var)
RSS now        -> 128 MB
```

## Cell 5 (`f6a7b8c9`, In [3])

**stdout:**
```text
Stage 1 — Funnel | unit: repository | N = 7,661 repos with step5 shards (4,548 with >= 1 pair), scanned from local shards | data basis: EXACT FULL CORPUS
```

```text
         repo_stem  step5_size_bytes  step6_size_bytes  step7_size_bytes  \
0          .github              3265              2681              2681   
1  2captcha-python              3265              2681              2681   
2     3dbinpacking             10517             17527             17095   
3    AccessControl             53376             62932             31096   
4  Adafruit_Blinka            111605            140439             86126   

   step5_pairs  step5_distinct_instances  step6_pairs  \
0            0                         0            0   
1            0                         0            0   
2            1                         1            1   
3          111                         5          111   
4          146                        34          146   

   step6_distinct_instances  step7_pairs  step7_distinct_instances  in_step5  \
0                         0            0                         0      True   
1                         0            0                         0      True   
2                         1            1                         1      True   
3                         5            6                         3      True   
4                        34           42                        27      True   

   in_step6  in_step7  dropped_after_step5 repo_tier  
0      True      True                False      zero  
1      True      True                False      zero  
2      True      True                False     small  
3      True      True                False     heavy  
4      True      True                False     heavy
```

## Cell 6 (`a7b8c9d0`, In [4])

```text
                         stage  \
0          step5 — pair mining   
1          step5 — pair mining   
2          step5 — pair mining   
3          step5 — pair mining   
4          step5 — pair mining   
5      step6 — mined instances   
6      step6 — mined instances   
7      step6 — mined instances   
8      step6 — mined instances   
9      step6 — mined instances   
10  step7 — filtered instances   
11  step7 — filtered instances   
12  step7 — filtered instances   
13  step7 — filtered instances   
14  step7 — filtered instances   
15      step1 — upstream input   
16      step2 — upstream input   
17      step3 — upstream input   
18      step3 — upstream input   
19      step3 — upstream input   
20      step3 — upstream input   
21      step4 — upstream input   
22      step4 — upstream input   
23                   attrition   
24                   attrition   
25                   attrition   
26                   attrition   
27                   attrition   

                                            metric      value  
0                                      repo shards     7661.0  
1                             repos with >= 1 pair     4548.0  
2                               repos with 0 pairs     3113.0  
3                                      total pairs   893467.0  
4                         total distinct instances   131895.0  
5                                      repo shards     7654.0  
6                             repos with >= 1 pair     4548.0  
7                               repos with 0 pairs     3106.0  
8                                      total pairs   890725.0  
9                         total distinct instances   131887.0  
10                                     repo shards     7654.0  
11                            repos with >= 1 pair     4323.0  
12                              repos with 0 pairs     3331.0  
13                                     total pairs   214489.0  
14                        total distinct instances    93755.0  
15                                 packages ranked    11000.0  
16                              valid github repos     7766.0  
17                            task-instance shards     7769.0  
18                              task-instance rows   396124.0  
19                                       PR shards     7773.0  
20                                         PR rows  3779509.0  
21                       repos with task instances     5572.0  
22                              task-instance rows   260639.0  
23                    repos dropped step5 -> step6        7.0  
24                       repos lost step6 -> step7        0.0  
25               pair retention step5 -> step6 (%)       99.7  
26               pair retention step6 -> step7 (%)       24.1  
27  distinct-instance retention step6 -> step7 (%)       71.1
```

## Cell 8 (`c9d0e1f2`, In [5])

**stdout:**
```text
sampled shard: claude-coordinator-filtered.parquet (1,197 rows)
```

```text
                      instance_id                       repo  \
0   JDonaghy__code-coordinator-71  JDonaghy/code-coordinator   
1  JDonaghy__code-coordinator-870  JDonaghy/code-coordinator   
2  JDonaghy__code-coordinator-868  JDonaghy/code-coordinator   

                                base_commit  \
0  015c31947c9d7def290d05bec1c4fcd784b7132e   
1  01f95d3842879ec6087944c2ebbdd333ee9d22f0   
2  01f95d3842879ec6087944c2ebbdd333ee9d22f0   

                                               query  \
0  Worker question/STUCK detection — surface deci...   
1  seam: OpenAPI spec + served Swagger/ReDoc for ...   
2  Interactive briefing dropped ~30% of the time ...   

                                         positive_id  \
0                                coord/cli.py/notify   
1                coord/dashboard/server.py/build_app   
2  coord/interactive.py/_inject_briefing_into_tmu...   

                                       positive_code  positive_code_score  \
0  coord/cli.py/notify\ndef notify(config_path: P...              207.125   
1  coord/dashboard/server.py/build_app\ndef build...              290.000   
2  coord/interactive.py/_inject_briefing_into_tmu...              291.500   

   positive_code_rank  
0                   9  
1                   0  
2                   0
```

## Cell 9 (`d0e1f2a3`, In [6])

```text
                column    dtype  non_null_count  non_null_pct  unique_count
0          instance_id      str            1197         100.0           647
1                 repo      str            1197         100.0             1
2          base_commit      str            1197         100.0           593
3                query      str            1197         100.0           647
4          positive_id      str            1197         100.0           671
5        positive_code      str            1197         100.0          1195
6  positive_code_score  float64            1197         100.0           618
7   positive_code_rank    int64            1197         100.0            11
```

## Cell 11 (`f2a3b4c5`, In [7])

```text
name               step5 pairs / repo  step6 mined / repo  \
n                         7661.000000         7661.000000   
missing_n                    0.000000            0.000000   
mean                       116.625375          116.267459   
sd                         530.794260          523.794753   
median                       3.000000            3.000000   
iqr                         40.000000           40.000000   
mad                          3.000000            3.000000   
p10                          0.000000            0.000000   
p90                        226.000000          226.000000   
p99                       1955.400000         1955.400000   
trimmed_mean_5pct           40.428571           40.428571   
log1p_median                 1.386294            1.386294   

name               step7 filtered / repo  
n                            7661.000000  
missing_n                       0.000000  
mean                           27.997520  
sd                             85.013153  
median                          2.000000  
iqr                            18.000000  
mad                             2.000000  
p10                             0.000000  
p90                            71.000000  
p99                           392.000000  
trimmed_mean_5pct              14.018854  
log1p_median                    1.098612
```

## Cell 12 (`a3b4c5d6`, In [8])

**stdout:**
```text
step5 pairs       0.897
step6 mined       0.897
step7 filtered    0.846
```

```text
             tier  repos  share_pct
0        zero (0)   3113       40.6
1     small (1-5)   1173       15.3
2   medium (6-30)   1235       16.1
3  large (31-100)    917       12.0
4    heavy (>100)   1223       16.0
```

## Cell 13 (`c6d7e8a9`, In [9])

```text
           repo_stem  step5_pairs  step6_pairs  step7_pairs repo_tier
0          plotly.py        15589        15589          288     heavy
1     pulumi-grafana        13524        13524          109     heavy
2  pulumi-cloudflare        12529        12529           24     heavy
3              modin         9737         9737         1951     heavy
4   pulumi-snowflake         9585         9585          103     heavy
```

## Cell 14 (`b4c5d6e7`, In [10])

```text
       repo_stem  step5_pairs  step6_pairs  step5_size_kib
0        ripgrep            0            0             1.4
1         scalar            0            0             1.4
2        sccache            0            0             1.4
3     sentry-cli            0            0             1.4
4  strict-kwargs            0            0             1.4
5          typos            0            0             1.4
6         zizmor            0            0             1.4
```

## Cell 16 (`d6e7f8a9`, In [11])

**stdout:**
```text
/home/ubuntu/Workspace/Personal Projects/DS/data/eda_cache/charts/stage1_1a_funnel.png
/home/ubuntu/Workspace/Personal Projects/DS/data/eda_cache/charts/stage1_1b_repo_tiers.png
/home/ubuntu/Workspace/Personal Projects/DS/data/eda_cache/charts/stage1_1c_repo_skew.png
```

## Cell 17 (`e7f8a9b0`, In [12])

![cell 17 output](eda_assets/cell_17_0.png)

![cell 17 output](eda_assets/cell_17_1.png)

![cell 17 output](eda_assets/cell_17_2.png)

**stdout:**
```text
RAM cap: 1,536 MB | RSS after all analysis: 312 MB
```
