"""Data-discovery and stage-loader tests (steps 1-4): repo-stem
normalization, DATA_DIR resolution order, cache-or-compute staging,
and the step1/step2/step3/step4 raw-format loaders."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

try:
    from .helpers import REPO_ROOT, eda
except ImportError:  # imported as a top-level module (e.g. run as a script)
    from helpers import REPO_ROOT, eda


class TestNormalizeRepoStem(unittest.TestCase):
    def test_owner_slash_repo_maps_to_double_underscore(self):
        self.assertEqual(eda.normalize_repo_stem("wxWidgets/Phoenix"), "wxWidgets__Phoenix")
        self.assertEqual(eda.normalize_repo_stem("brightdata/sdk-python"), "brightdata__sdk-python")

    def test_unrelated_repos_stay_distinct(self):
        self.assertNotEqual(
            eda.normalize_repo_stem("brightdata/sdk-python"),
            eda.normalize_repo_stem("browserbase/sdk-python"),
        )

    def test_filename_with_pairs_suffix_and_extension(self):
        self.assertEqual(eda.normalize_repo_stem("wxWidgets__Phoenix-pairs.parquet"), "wxWidgets__Phoenix")

    def test_mined_filtered_task_instances_suffixes(self):
        self.assertEqual(eda.normalize_repo_stem("ray-mined.parquet"), "ray")
        self.assertEqual(eda.normalize_repo_stem("ray-filtered.parquet"), "ray")
        self.assertEqual(eda.normalize_repo_stem("ray-task-instances.parquet"), "ray")
        self.assertEqual(eda.normalize_repo_stem("ray-task-instances.jsonl"), "ray")

    def test_all_extension_stripped(self):
        self.assertEqual(eda.normalize_repo_stem("ray.all"), "ray")
        self.assertEqual(eda.normalize_repo_stem("ray.jsonl"), "ray")

    def test_path_prefix_is_stripped(self):
        self.assertEqual(eda.normalize_repo_stem("data/step5_output/ray-pairs.parquet"), "ray")

    def test_dotted_repo_key_preserved(self):
        self.assertEqual(eda.normalize_repo_stem(".github-pairs.parquet"), ".github")
        self.assertEqual(eda.normalize_repo_stem(".github"), ".github")

    def test_idempotent_on_already_normalized_stems(self):
        for raw in ["wxWidgets/Phoenix", "ray-pairs.parquet", ".github-mined.parquet"]:
            self.assertEqual(eda.normalize_repo_stem(eda.normalize_repo_stem(raw)), eda.normalize_repo_stem(raw))

    def test_empty_and_none_inputs(self):
        self.assertEqual(eda.normalize_repo_stem(""), "")
        self.assertEqual(eda.normalize_repo_stem(None), "")


class TestResolveDataDirOrder(unittest.TestCase):
    def _call(self, monkeypatch_env, chdir):
        import os, importlib
        saved_sys_path = list(sys.path)
        for key in ("DATA_DIR", "DS_DATA_DIR"):
            os.environ.pop(key, None)
        os.environ.update(monkeypatch_env)
        try:
            os.chdir(chdir)
            importlib.reload(eda.loaders)  # re-runs resolve_data_dir() at module level
            importlib.reload(eda)  # re-exports the recomputed DATA_DIR
            return eda.DATA_DIR
        finally:
            sys.path[:] = saved_sys_path
            for key in ("DATA_DIR", "DS_DATA_DIR"):
                os.environ.pop(key, None)
            os.chdir(REPO_ROOT)

    def test_env_and_fallback_order(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(self._call({"DATA_DIR": "/tmp/envdir"}, td), Path("/tmp/envdir"))
            self.assertEqual(self._call({"DS_DATA_DIR": "/tmp/dsdir"}, td), Path("/tmp/dsdir"))
            (Path(td) / "data").mkdir()
            self.assertEqual(self._call({}, td), Path(td) / "data")
            self.assertEqual(self._call({}, REPO_ROOT / "tests"), REPO_ROOT / "data")  # local ./data exists


class TestLoadOrComputeStage(unittest.TestCase):
    def test_computes_once_then_reads_cache(self):
        calls = {"n": 0}

        def compute_fn():
            calls["n"] += 1
            return pd.DataFrame({"repo_stem": ["a", "b"], "val": [1, 2]})

        with tempfile.TemporaryDirectory() as td:
            cache_path = Path(td) / "cache" / "stage_test.parquet"
            df1 = eda.load_or_compute_stage(cache_path, force=False, compute_fn=compute_fn)
            df2 = eda.load_or_compute_stage(cache_path, force=False, compute_fn=compute_fn)
            self.assertEqual(calls["n"], 1)
            self.assertTrue(cache_path.exists())
            pd.testing.assert_frame_equal(df1, df2)

    def test_force_recomputes(self):
        calls = {"n": 0}

        def compute_fn():
            calls["n"] += 1
            return pd.DataFrame({"v": [calls["n"]]})

        with tempfile.TemporaryDirectory() as td:
            cache_path = Path(td) / "stage_force.parquet"
            eda.load_or_compute_stage(cache_path, force=False, compute_fn=compute_fn)
            df = eda.load_or_compute_stage(cache_path, force=True, compute_fn=compute_fn)
            self.assertEqual(calls["n"], 2)
            self.assertEqual(df["v"].iloc[0], 2)

    def test_corrupt_cache_falls_back_to_recompute(self):
        calls = {"n": 0}

        def compute_fn():
            calls["n"] += 1
            return pd.DataFrame({"v": [1]})

        with tempfile.TemporaryDirectory() as td:
            cache_path = Path(td) / "corrupt.parquet"
            cache_path.write_bytes(b"not-a-parquet-file")
            df = eda.load_or_compute_stage(cache_path, force=False, compute_fn=compute_fn)
            self.assertEqual(calls["n"], 1)
            self.assertEqual(df["v"].iloc[0], 1)
            self.assertTrue(cache_path.exists())


class TestLoadStageStep1Step2(unittest.TestCase):
    def _fixtures(self, d):
        (d / "step1_output").mkdir(parents=True)
        recs = [
            {"rank": 0, "name": "pkg-a", "url": "https://pypi.org/project/pkg-a", "github": "https://github.com/alpha/beta", "stars": 10, "pulls": 1},
            {"rank": 1, "name": "pkg-b", "url": "https://pypi.org/project/pkg-b", "github": None, "stars": None, "pulls": None},
        ]
        with open(d / "step1_output" / "pypi_rankings.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in recs)
        (d / "step2_output").mkdir(parents=True)
        # real file is written via json.dump(repo_names, f, indent=2) — a line-delimited
        # reader sees 4 garbage lines; the loader must parse ONE array
        (d / "step2_output" / "valid_top_pypi_gitrepos.jsonl").write_text(
            json.dumps(["alpha/beta", "gamma/delta"], indent=2))

    def test_step1_fields_and_unfiltered_by_repos(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self._fixtures(Path(td))
            df = eda.load_stage_data(Path(td), "step1", repos=["alpha/beta"])
            self.assertEqual(list(df.columns), ["rank", "name", "url", "github", "stars", "pulls"])
            self.assertEqual(len(df), 2)  # step1 returned UNFILTERED

    def test_step2_array_not_jsonl(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self._fixtures(Path(td))
            df = eda.load_stage_data(Path(td), "step2")
            self.assertEqual(len(df), 2)                      # single JSON array, not 2 lines->records crash
            self.assertEqual(sorted(df["owner_repo"]), ["alpha/beta", "gamma/delta"])
            sub = eda.load_stage_data(Path(td), "step2", repos="alpha/beta")  # str repos accepted
            self.assertEqual(list(sub["owner_repo"]), ["alpha/beta"])


class TestLoadStageStep3Step4(unittest.TestCase):
    def _fixtures(self, d):
        t = d / "step3_output" / "tasks"; t.mkdir(parents=True)
        (t / "alpha-task-instances.jsonl").write_text(json.dumps(
            {"instance_id": "i1", "problem_statement": "x" * 60, "hints_text": "", "patch": "", "test_patch": "tp"}) + "\n")
        p4 = d / "step4_output"; p4.mkdir(parents=True)
        (p4 / "alpha-task-instances.jsonl").write_text(json.dumps(
            {"instance_id": "i1", "payload_json": json.dumps({"problem_statement": "y" * 60, "patch": "p"})}) + "\n")

    def test_step4_test_patch_normalized(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            self._fixtures(Path(td))
            df = eda.load_stage_data(Path(td), "step4", repos=["alpha"])
            self.assertEqual(len(df), 1)
            self.assertIn("test_patch", df.columns)
            self.assertTrue(pd.isna(df["test_patch"].iloc[0]))  # None/NaN, no KeyError

    def test_step3_parquet_shards_loaded(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            tasks = d / "step3_output" / "tasks"
            tasks.mkdir(parents=True)
            pq.write_table(
                pa.table(
                    {
                        "repo": ["alpha"],
                        "pull_number": [1],
                        "instance_id": ["i1"],
                        "base_commit": ["c1"],
                        "patch": ["p"],
                        "test_patch": ["tp"],
                        "problem_statement": ["s" * 60],
                    }
                ),
                tasks / "alpha-task-instances.parquet",
            )
            prs = d / "step3_output" / "prs"
            prs.mkdir(parents=True)
            pq.write_table(
                pa.table(
                    {
                        "owner": ["alpha"],
                        "repo": ["alpha"],
                        "number": [7],
                        "item": [{"title": "t"}],
                        "resolved_issues": [[]],
                    }
                ),
                prs / "alpha-prs.parquet",
            )
            df = eda.load_stage_data(d, "step3", repos=["alpha"])
            self.assertEqual(len(df), 2)
            self.assertEqual(set(df["repo_stem"]), {"alpha"})
            self.assertIn("instance_id", df.columns)
            self.assertIn("pull_number", df.columns)
            sub = eda.load_stage_data(d, "step3", repos=["other__repo"])
            self.assertTrue(sub.empty)

    def test_step4_nested_tasks_parquet_layout(self):
        import pyarrow as pa, pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            owner, repo = "octocat", "widgets"
            stem = f"{owner}__{repo}"
            part_dir = d / "step4_output" / "tasks" / owner / repo
            part_dir.mkdir(parents=True)
            rows = [
                {"instance_id": f"{stem}-1", "pull_number": 1,
                 "payload_json": json.dumps({"problem_statement": "z" * 60, "patch": "p1"})},
                {"instance_id": f"{stem}-2", "pull_number": 2,
                 "payload_json": json.dumps({"problem_statement": "w" * 60, "patch": "p2", "test_patch": "tp2"})},
            ]
            pq.write_table(pa.Table.from_pylist(rows), part_dir / "part-000000.parquet")
            df = eda.load_stage_data(d, "step4", repos=[stem])
            self.assertEqual(len(df), 2)
            self.assertEqual(set(df["repo_stem"]), {stem})
            self.assertIn("test_patch", df.columns)
            self.assertIn("problem_statement", df.columns)
            self.assertEqual(list(df["patch"]), ["p1", "p2"])
            self.assertTrue(pd.isna(df["test_patch"].iloc[0]))
            self.assertEqual(df["test_patch"].iloc[1], "tp2")
            other = eda.load_stage_data(d, "step4", repos=["other__repo"])
            self.assertTrue(other.empty)

    def test_step4_flat_parquet_shard(self):
        import pyarrow as pa, pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            shard = d / "step4_output" / "octocat__widgets-task-instances.parquet"
            shard.parent.mkdir(parents=True)
            rows = [{"repo": "octocat/widgets", "instance_id": "r-1", "pull_number": 7,
                     "patch": "p1", "problem_statement": "q" * 60, "test_patch": "tp1"}]
            pq.write_table(pa.Table.from_pylist(rows), shard)
            df = eda.load_stage_data(d, "step4", repos=["octocat/widgets"])
            self.assertEqual(len(df), 1)
            self.assertEqual(df["repo_stem"].iloc[0], "octocat__widgets")
            self.assertEqual(df["instance_id"].iloc[0], "r-1")
            self.assertEqual(df["test_patch"].iloc[0], "tp1")


if __name__ == "__main__":
    unittest.main()
