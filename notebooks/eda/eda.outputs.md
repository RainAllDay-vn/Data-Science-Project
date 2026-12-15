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
```

## Cell 5 (`f6a7b8c9`, In [3])

**stdout:**
```text
Stage 1 — Funnel | unit: repository | N = 7,661 repos (step5/6/7 manifest union) | data basis: EXACT FULL CORPUS
```

```text
                          repo_stem  step5_task_count  step5_size_bytes  \
0                           .github                 0              1621   
1                   2captcha-python                 4              1621   
2                  Amplitude-Python                 0              1621   
3  Aspose.Words-for-Python-via-.NET                 0              1621   
4                          AttrDict                 0              1621   

   step6_instances  step7_instances  in_step5  in_step6  in_step7  \
0                0                0      True      True      True   
1                0                0      True      True      True   
2                0                0      True      True      True   
3                0                0      True      True      True   
4                0                0      True      True      True   

   excluded_from_step6 excluded_reason repo_tier  
0                False             NaN      zero  
1                False             NaN      zero  
2                False             NaN      zero  
3                False             NaN      zero  
4                False             NaN      zero
```

## Cell 6 (`a7b8c9d0`, In [4])

```text
                         stage                                 metric  \
0          step5 — task mining               repositories in manifest   
1          step5 — task mining                   repos with >= 1 task   
2          step5 — task mining                     repos with 0 tasks   
3          step5 — task mining                      total tasks mined   
4      step6 — mined instances               repositories in manifest   
5      step6 — mined instances               repos with >= 1 instance   
6      step6 — mined instances                 repos with 0 instances   
7      step6 — mined instances                        total instances   
8   step7 — filtered instances               repositories in manifest   
9   step7 — filtered instances               repos with >= 1 instance   
10  step7 — filtered instances                 repos with 0 instances   
11  step7 — filtered instances                        total instances   
12            step6 exclusions              repos excluded from step6   
13            step6 exclusions                         tiny (< 1 MiB)   
14            step6 exclusions                        mega (>= 1 GiB)   
15            step6 exclusions                                  other   
16                   attrition              repos lost step5 -> step6   
17                   attrition              repos lost step6 -> step7   
18                   attrition  instance retention step6 -> step7 (%)   

       value  
0     7661.0  
1     5678.0  
2     1983.0  
3   263226.0  
4     7647.0  
5     4541.0  
6     3106.0  
7   878373.0  
8     7647.0  
9     4316.0  
10    3331.0  
11  211863.0  
12      14.0  
13       7.0  
14       7.0  
15       0.0  
16      14.0  
17       0.0  
18      24.1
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
name               step5 tasks / repo  step6 mined / repo  \
n                         7661.000000         7661.000000   
missing_n                    0.000000            0.000000   
mean                        34.359222          114.655136   
sd                          99.304077          520.619959   
median                       4.000000            3.000000   
iqr                         22.000000           40.000000   
mad                          4.000000            3.000000   
p10                          0.000000            0.000000   
p90                         82.000000          224.000000   
p99                        489.800000         1940.000000   
trimmed_mean_5pct           17.033648           39.890355   
log1p_median                 1.609438            1.386294   

name               step7 filtered / repo  
n                            7661.000000  
missing_n                       0.000000  
mean                           27.654745  
sd                             84.004013  
median                          2.000000  
iqr                            18.000000  
mad                             2.000000  
p10                             0.000000  
p90                            70.000000  
p99                           387.200000  
trimmed_mean_5pct              13.883104  
log1p_median                    1.098612
```

## Cell 12 (`a3b4c5d6`, In [8])

**stdout:**
```text
step5 tasks       0.828
step6 mined       0.897
step7 filtered    0.845
```

```text
             tier  repos  share_pct
0        zero (0)   3120       40.7
1     small (1-5)   1173       15.3
2   medium (6-30)   1235       16.1
3  large (31-100)    917       12.0
4    heavy (>100)   1216       15.9
```

## Cell 13 (`c6d7e8a9`, In [9])

```text
           repo_stem  step5_task_count  step6_instances  step7_instances  \
0          plotly.py               226            15589              288   
1     pulumi-grafana                78            13524              109   
2  pulumi-cloudflare                96            12529               24   
3              modin              2200             9737             1951   
4   pulumi-snowflake               104             9585              103   

  repo_tier  
0     heavy  
1     heavy  
2     heavy  
3     heavy  
4     heavy
```

## Cell 14 (`b4c5d6e7`, In [10])

```text
             repo_stem  step5_task_count     excluded_reason  size_mib
0              ripgrep               127  tiny_or_non_python      0.00
1               scalar               286  tiny_or_non_python      0.00
2              sccache               205  tiny_or_non_python      0.00
3                  ray               352           mega_repo   3786.39
4           sentry-cli               181  tiny_or_non_python      0.00
5        strict-kwargs               419  tiny_or_non_python      0.00
6          statsmodels               712           mega_repo   3599.94
7                typos               211  tiny_or_non_python      0.00
8              twisted               438           mega_repo   2378.83
9                sympy               495           mega_repo   3996.94
10          tensorflow               534           mega_repo   4363.26
11  wxWidgets__Phoenix               425           mega_repo   3366.21
12              xarray               788           mega_repo   2098.75
13              zizmor               322  tiny_or_non_python      0.00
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
