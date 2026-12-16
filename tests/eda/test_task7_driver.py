"""Task 7: the `run_all_stages` driver (`eda_helpers/driver.py`).

Smoke coverage over a miniature multi-stage fixture (steps 1/2/5/6/7, no
step3/step4 shards), partial checkouts (steps 5-7 only, or a completely
empty data dir), `repos` subsetting of the Stage 1 funnel, chart-directory
placement rules, and the return-contract (`stage1`..`stage6` keys whose
values list existing, non-empty files).
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

try:
    from .helpers import PAIR_PLAIN_SCHEMA, eda
except ImportError:  # imported as a top-level module (e.g. run as a script)
    from helpers import PAIR_PLAIN_SCHEMA, eda

_STAGE_KEYS = ["stage1", "stage2", "stage3", "stage4", "stage5", "stage6"]


def _write_pair_shards(d: Path) -> None:
    """Plain scalar step5/6/7 shards for two repos (no step3/step4 dirs).

    step5: a__b (2 pairs / 2 instances) + c__d (1 / 1);
    step6: a__b (3 / 3); step7: a__b (1 / 1). c__d is dropped after step 5.
    """
    step5 = d / "step5_output"
    step5.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"instance_id": "a-1", "repo": "a/b", "query": "q1"},
                {"instance_id": "a-2", "repo": "a/b", "query": "q2"},
            ],
            schema=PAIR_PLAIN_SCHEMA,
        ),
        step5 / "a__b-pairs.parquet",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [{"instance_id": "c-1", "repo": "c/d", "query": "q1"}],
            schema=PAIR_PLAIN_SCHEMA,
        ),
        step5 / "c__d-pairs.parquet",
    )

    step6 = d / "step6_output"
    step6.mkdir()
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"instance_id": "a-1", "repo": "a/b", "query": "q1"},
                {"instance_id": "a-2", "repo": "a/b", "query": "q2"},
                {"instance_id": "a-3", "repo": "a/b", "query": "q3"},
            ],
            schema=PAIR_PLAIN_SCHEMA,
        ),
        step6 / "a__b-mined.parquet",
    )

    step7 = d / "step7_output"
    step7.mkdir()
    pq.write_table(
        pa.Table.from_pylist(
            [{"instance_id": "a-1", "repo": "a/b", "query": "q1"}],
            schema=PAIR_PLAIN_SCHEMA,
        ),
        step7 / "a__b-filtered.parquet",
    )


def _mini_data(d: Path) -> None:
    """Steps 1/2/5/6/7 checkout: two PyPI packages linking to a/b and c/d."""
    step1 = d / "step1_output"
    step1.mkdir(parents=True)
    records = [
        {
            "rank": 1,
            "name": "pkg-a",
            "url": "https://pypi.org/project/pkg-a/",
            "github": "https://github.com/a/b",
            "stars": 120,
            "pulls": 30,
        },
        {
            "rank": 2,
            "name": "pkg-c",
            "url": "https://pypi.org/project/pkg-c/",
            "github": "https://github.com/c/d",
            "stars": 80,
            "pulls": 20,
        },
    ]
    (step1 / "pypi_rankings.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8"
    )

    step2 = d / "step2_output"
    step2.mkdir()
    (step2 / "valid_top_pypi_gitrepos.jsonl").write_text(
        json.dumps({"repos": ["a/b", "c/d"]}), encoding="utf-8"
    )

    _write_pair_shards(d)


def _assert_stage_artifacts(test: unittest.TestCase, results: dict, out: Path) -> None:
    test.assertEqual(sorted(results), _STAGE_KEYS)
    seen_names: set[str] = set()
    for stage, paths in results.items():
        stems = [str(path) for path in paths]
        test.assertEqual(len(stems), len(set(stems)), msg=f"{stage} has duplicate paths")
        for path in paths:
            test.assertTrue(path.exists(), msg=f"{stage}: missing {path}")
            test.assertGreater(path.stat().st_size, 0, msg=f"{stage}: empty {path}")
            seen_names.add(path.name)
    for stage_png in ("stage1_1a_funnel.png", "stage2_2a_url_audit.png", "stage2_2b_repo_collisions.png"):
        test.assertIn(stage_png, seen_names, msg=f"missing chart {stage_png}")
    pngs = list(out.glob("*.png"))
    test.assertTrue(pngs, msg="no PNG charts written directly into the custom out_dir")
    rec_path = out / "stage6_recommendations.txt"
    test.assertTrue(rec_path.exists(), msg="stage6_recommendations.txt missing")
    lines = [line for line in rec_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    test.assertTrue(lines, msg="stage6_recommendations.txt has no recommendation lines")


class TestRunAllStagesSmoke(unittest.TestCase):
    def setUp(self):
        import matplotlib.pyplot as plt

        plt.close("all")

    def tearDown(self):
        import matplotlib.pyplot as plt

        plt.close("all")

    def test_runs_all_stages_on_fixture_subset(self):
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as to:
            data_dir = Path(td)
            out = Path(to)
            _mini_data(data_dir)

            captured: list[pd.DataFrame] = []
            original = eda.driver.make_stage1_charts

            def _spy(funnel_df, summary, chart_dir):
                captured.append(pd.DataFrame(funnel_df))
                return original(funnel_df, summary, chart_dir)

            with mock.patch.object(eda.driver, "make_stage1_charts", _spy):
                results = eda.run_all_stages(data_dir=data_dir, repos=["a/b"], out_dir=out)

            _assert_stage_artifacts(self, results, out)
            # Stage 3 has no step3/step4 shards: it must degrade to [].
            self.assertEqual(results["stage3"], [])
            # repos=["a/b"] filters the charted funnel to that repo only, while
            # the cached whole-corpus funnel parquet still holds both repos.
            self.assertEqual(len(captured), 1, msg="make_stage1_charts not called exactly once")
            self.assertEqual(sorted(captured[0]["repo_stem"]), ["a__b"])
            funnel_cache = pd.read_parquet(out / "stage1_repo_funnel.parquet")
            self.assertEqual(sorted(funnel_cache["repo_stem"]), ["a__b", "c__d"])
            self.assertIn("stage1_repo_funnel.parquet", {path.name for path in results["stage1"]})

    def test_partial_fixture_without_step1_step2_still_runs(self):
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as to:
            data_dir = Path(td)
            out = Path(to)
            _write_pair_shards(data_dir)

            results = eda.run_all_stages(data_dir=data_dir, out_dir=out)

            self.assertEqual(sorted(results), _STAGE_KEYS)
            self.assertEqual(results["stage2"], [], msg="no step1/step2: stage 2 must be empty")
            self.assertEqual(results["stage3"], [], msg="no step3/step4: stage 3 must be empty")
            for stage in ("stage1", "stage4", "stage5", "stage6"):
                self.assertTrue(results[stage], msg=f"{stage} produced no artifacts")
            for paths in results.values():
                for path in paths:
                    self.assertTrue(path.exists(), msg=str(path))
                    self.assertGreater(path.stat().st_size, 0, msg=f"empty {path}")
            self.assertTrue((out / "stage1_repo_funnel.parquet").exists())
            self.assertTrue((out / "stage6_recommendations.txt").exists())

    def test_empty_data_dir_degrades_to_empty_stages(self):
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as to:
            results = eda.run_all_stages(data_dir=Path(td), out_dir=Path(to))

            self.assertEqual(sorted(results), _STAGE_KEYS)
            self.assertEqual(results["stage2"], [])
            self.assertEqual(results["stage3"], [])
            for paths in results.values():
                for path in paths:
                    self.assertTrue(path.exists(), msg=str(path))
                    self.assertGreater(path.stat().st_size, 0, msg=f"empty {path}")
            self.assertTrue((Path(to) / "stage6_recommendations.txt").exists())

    def test_chart_dir_placement_rules(self):
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as tc:
            data_dir = Path(td)
            _write_pair_shards(data_dir)

            # Default layout (out_dir=None): charts nest under <data>/eda_cache/charts.
            eda.run_all_stages(data_dir=data_dir)
            self.assertTrue((data_dir / "eda_cache" / "charts" / "stage1_1a_funnel.png").exists())

            # Explicit chart_dir wins over every other placement rule.
            custom = Path(tc) / "custom_charts"
            eda.run_all_stages(data_dir=data_dir, out_dir=Path(tc) / "elsewhere", chart_dir=custom)
            self.assertTrue((custom / "stage1_1a_funnel.png").exists())
            self.assertFalse((Path(tc) / "elsewhere" / "stage1_1a_funnel.png").exists())


if __name__ == "__main__":
    unittest.main()
