"""Stage 2 PyPI/URL audit: categorization, retention, collisions, drop-offs,
presentation tables, cached audit loader, and Stage 2 charts."""

import json
import tempfile
import unittest
import warnings
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

try:
    from .helpers import eda
except ImportError:  # imported as a top-level module (e.g. run as a script)
    from helpers import eda


def _step1_frame():
    return pd.DataFrame(
        {
            "name": ["p1", "p2", "p3"],
            "rank": [0, 1, 2],
            "stars": [10, 5, 1],
            "pulls": [1, 1, 0],
            "github": ["https://github.com/a/b", "https://github.com/a/b", None],
        }
    )


class TestStage2UrlAudit(unittest.TestCase):
    def test_categorize_github_url_categories(self):
        self.assertEqual(eda.categorize_github_url(None), "null")
        self.assertEqual(eda.categorize_github_url("git@github.com:o/r"), "non_github")
        self.assertEqual(eda.categorize_github_url("https://gitlab.com/o/r"), "non_github")
        self.assertEqual(eda.categorize_github_url("https://github.com/org"), "parse_failure")
        self.assertEqual(eda.categorize_github_url("https://github.com/o/r/tree/main/x"), "parsed_ok")

    def test_categorize_github_url_missing_and_strict_prefix(self):
        self.assertEqual(eda.categorize_github_url(""), "null")
        self.assertEqual(eda.categorize_github_url("   "), "null")
        self.assertEqual(eda.categorize_github_url(float("nan")), "null")
        self.assertEqual(eda.categorize_github_url(pd.NA), "null")
        # The collector's substring gate is strict: close-but-wrong URLs stay non-GitHub.
        self.assertEqual(eda.categorize_github_url("http://github.com/o/r"), "non_github")
        self.assertEqual(eda.categorize_github_url("https://github.com"), "non_github")
        self.assertEqual(eda.categorize_github_url("https://github.com/"), "parse_failure")
        self.assertEqual(eda.categorize_github_url("https://github.com/ /r"), "parse_failure")

    def test_retention_and_collisions_and_dropoffs(self):
        step1 = _step1_frame()
        audit = eda.audit_step2_urls(step1)
        self.assertAlmostEqual(audit["retention_rate"], 2 / 3, places=6)
        self.assertEqual(audit["category_counts"]["null"], 1)
        self.assertEqual(audit["category_counts"]["parsed_ok"], 2)
        self.assertEqual(audit["total_packages"], 3)
        self.assertEqual(audit["unique_owner_repos"], 1)
        retained = audit["retained_vs_dropped"]["retained"]
        dropped = audit["retained_vs_dropped"]["dropped"]
        self.assertEqual(set(retained), {"rank", "stars", "pulls"})
        self.assertAlmostEqual(retained["stars"]["median"], 7.5, places=9)
        self.assertAlmostEqual(dropped["rank"]["median"], 2.0, places=9)

        coll = eda.count_pypi_repo_collisions(step1)
        self.assertEqual(list(coll.columns), ["owner_repo", "package_count", "packages"])
        self.assertEqual(coll.iloc[0]["package_count"], 2)  # a/b collapsed by step2's set()
        self.assertEqual(coll.iloc[0]["owner_repo"], "a/b")
        self.assertEqual(list(coll.iloc[0]["packages"]), ["p1", "p2"])

        drops = eda.step2_crawl_dropoffs(["a/b", "c/d"], task_stems=["a/b"], pr_stems=["a/b"])
        self.assertEqual(drops["tasks_missing"], ["c/d"])
        self.assertEqual(drops["prs_missing"], ["c/d"])

    def test_collisions_preserve_collector_casing_and_suffix(self):
        # step2_get_valid_urls keeps the first two stripped segments verbatim,
        # including casing and any .git suffix; collisions must do the same.
        step1 = pd.DataFrame(
            {
                "name": ["one", "two"],
                "github": [
                    "https://github.com/Org/Repo.git/tree/main",
                    "https://github.com/ Org / Repo.git ",
                ],
            }
        )
        coll = eda.count_pypi_repo_collisions(step1)
        self.assertEqual(coll.iloc[0]["owner_repo"], "Org/Repo.git")
        self.assertEqual(coll.iloc[0]["package_count"], 2)

    def test_collisions_sorted_by_count_then_name(self):
        step1 = pd.DataFrame(
            {
                "name": ["a", "b", "c", "d"],
                "github": [
                    "https://github.com/zeta/one",
                    "https://github.com/alpha/two",
                    "https://github.com/zeta/one",
                    "https://github.com/alpha/two",
                ],
            }
        )
        coll = eda.count_pypi_repo_collisions(step1)
        self.assertEqual(list(coll["owner_repo"]), ["alpha/two", "zeta/one"])

    def test_audit_empty_and_missing_column_inputs(self):
        empty_audit = eda.audit_step2_urls(pd.DataFrame())
        self.assertEqual(empty_audit["retention_rate"], 0.0)
        self.assertEqual(
            empty_audit["category_counts"],
            {"null": 0, "non_github": 0, "parse_failure": 0, "parsed_ok": 0},
        )
        self.assertEqual(empty_audit["retained_vs_dropped"], {"retained": {}, "dropped": {}})

        no_github = eda.audit_step2_urls(pd.DataFrame({"rank": [0, 1]}))
        self.assertEqual(no_github["retention_rate"], 0.0)
        self.assertEqual(no_github["total_packages"], 2)
        self.assertEqual(set(no_github["retained_vs_dropped"]["retained"]), {"rank"})

        empty_coll = eda.count_pypi_repo_collisions(pd.DataFrame())
        self.assertTrue(empty_coll.empty)
        self.assertEqual(list(empty_coll.columns), ["owner_repo", "package_count", "packages"])

    def test_dropoffs_normalize_filenames_but_return_originals(self):
        drops = eda.step2_crawl_dropoffs(
            ["alpha/beta", "gamma/delta"],
            task_stems=["alpha__beta-task-instances.parquet"],
            pr_stems=[],
        )
        self.assertEqual(drops["tasks_missing"], ["gamma/delta"])
        self.assertEqual(drops["prs_missing"], ["alpha/beta", "gamma/delta"])
        self.assertEqual(
            eda.step2_crawl_dropoffs(None, None, None),
            {"tasks_missing": [], "prs_missing": []},
        )


class TestStage2PresentationAndCache(unittest.TestCase):
    def test_url_audit_table_labels_and_dash_medians(self):
        table = eda.format_stage2_url_audit_table(eda.audit_step2_urls(_step1_frame()))
        by_measure = table.set_index("Measure")["Value"]
        self.assertEqual(by_measure["Total PyPI Packages"], "3")
        self.assertEqual(by_measure["Valid GitHub Links"], "2 (66.7%)")
        self.assertEqual(by_measure["Missing Links"], "1")
        self.assertEqual(by_measure["Distinct Repositories"], "1")
        self.assertEqual(by_measure["Shared Repositories (Multiple Packages)"], "1")
        self.assertEqual(by_measure["Median Stars — Retained"], "7.5")
        self.assertEqual(by_measure["Median Stars — Dropped"], "1")

        empty = eda.format_stage2_url_audit_table(None).set_index("Measure")["Value"]
        self.assertEqual(empty["Total PyPI Packages"], "0")
        self.assertEqual(empty["Median Stars — Retained"], "—")
        self.assertEqual(empty["Median Rank — Dropped"], "—")

    def test_collisions_and_dropoff_tables(self):
        step1 = pd.DataFrame(
            {
                "name": ["p1", "p2", "p3", "p4", "p5"],
                "github": ["https://github.com/a/b"] * 5,
            }
        )
        table = eda.format_stage2_collisions_table(eda.count_pypi_repo_collisions(step1), n=5)
        self.assertEqual(
            list(table.columns),
            ["Repository", "Packages Sharing Repository", "Sample Packages"],
        )
        self.assertEqual(table.iloc[0]["Repository"], "a/b")
        self.assertEqual(table.iloc[0]["Packages Sharing Repository"], "5")
        self.assertEqual(table.iloc[0]["Sample Packages"], "p1, p2, p3 (+2 more)")

        empty = eda.format_stage2_collisions_table(pd.DataFrame())
        self.assertEqual(empty.iloc[0]["Repository"], "—")

        dropoffs = eda.step2_crawl_dropoffs(["a/b", "c/d"], ["a/b"], [])
        drop_table = eda.format_stage2_crawl_dropoff_table(dropoffs, total=2)
        by_check = drop_table.set_index("Coverage Check")
        self.assertEqual(by_check.loc["Discovered Repositories", "Repositories"], "2")
        self.assertEqual(by_check.loc["Missing from Task Scraping", "Share of Discovered"], "50.0%")
        self.assertEqual(by_check.loc["Missing from Pull-Request Scraping", "Repositories"], "2")

        empty_drop = eda.format_stage2_crawl_dropoff_table(None)
        self.assertEqual(set(empty_drop["Repositories"]), {"—"})

    def test_presentation_tables_have_no_raw_column_names(self):
        audit_table = eda.format_stage2_url_audit_table(eda.audit_step2_urls(_step1_frame()))
        blob = audit_table.to_string().lower()
        for raw in ("github_url", "category_counts", "retention_rate", "missing_n", "owner_repo"):
            self.assertNotIn(raw, blob)

    def test_load_or_compute_stage2_audit_and_cache(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "data"
            cache_dir = Path(td) / "cache"
            (data_dir / "step1_output").mkdir(parents=True)
            records = [
                {"rank": 0, "name": "p1", "url": "u", "github": "https://github.com/a/b", "stars": 3, "pulls": 1},
                {"rank": 1, "name": "p2", "url": "u", "github": None, "stars": 1, "pulls": 0},
            ]
            (data_dir / "step1_output" / "pypi_rankings.jsonl").write_text(
                "".join(json.dumps(record) + "\n" for record in records)
            )
            (data_dir / "step2_output").mkdir(parents=True)
            (data_dir / "step2_output" / "valid_top_pypi_gitrepos.jsonl").write_text(
                json.dumps(["a/b", "c/d"])
            )
            tasks = data_dir / "step3_output" / "tasks"
            tasks.mkdir(parents=True)
            # Real task/PR shard filenames predominantly key by repository
            # name alone (here "b"), so coverage matches on that component
            # while drop-offs are reported as full owner/repository strings.
            pq.write_table(pa.table({"repo": ["a/b"]}), tasks / "b-task-instances.parquet")
            prs = data_dir / "step3_output" / "prs"
            prs.mkdir(parents=True)
            pq.write_table(pa.table({"repo": ["a/b"]}), prs / "b-prs.parquet")

            result = eda.load_or_compute_stage2_audit(data_dir, cache_dir=cache_dir)
            self.assertAlmostEqual(result["audit"]["retention_rate"], 0.5, places=9)
            self.assertEqual(result["dropoffs"]["tasks_missing"], ["c/d"])
            self.assertEqual(result["total_step2_repositories"], 2)
            self.assertTrue((cache_dir / "stage2_collisions.parquet").exists())

            again = eda.load_or_compute_stage2_audit(data_dir, cache_dir=cache_dir)
            self.assertEqual(again["collisions"]["owner_repo"].tolist(), ["a/b"])

    def test_load_or_compute_stage2_audit_missing_dirs_is_empty_safe(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "data"
            data_dir.mkdir(parents=True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = eda.load_or_compute_stage2_audit(data_dir, cache_dir=Path(td) / "cache")
            self.assertEqual(result["audit"]["retention_rate"], 0.0)
            self.assertTrue(result["collisions"].empty)
            self.assertEqual(
                result["dropoffs"], {"tasks_missing": [], "prs_missing": []}
            )

    def test_make_stage2_charts_writes_pngs_and_skips_empty(self):
        import matplotlib.pyplot as plt

        coll = eda.count_pypi_repo_collisions(_step1_frame())
        audit = eda.audit_step2_urls(_step1_frame())
        with tempfile.TemporaryDirectory() as td:
            paths = eda.make_stage2_charts(audit, coll, Path(td))
            self.assertEqual(
                {p.name for p in paths},
                {"stage2_2a_url_audit.png", "stage2_2b_repo_collisions.png"},
            )
            for path in paths:
                self.assertGreater(path.stat().st_size, 0)
            empty_out = Path(td) / "empty"
            self.assertEqual(eda.make_stage2_charts({}, pd.DataFrame(), empty_out), [])
        plt.close("all")

    def test_make_stage2_charts_rank_panel_and_collision_headroom(self):
        import matplotlib.pyplot as plt
        from unittest import mock

        coll = eda.count_pypi_repo_collisions(_step1_frame())
        audit = eda.audit_step2_urls(_step1_frame())
        captured = []
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(
                plt, "close", lambda fig=None, *a, **k: captured.append(fig)
            ):
                paths = eda.make_stage2_charts(audit, coll, Path(td))
            self.assertEqual(len(paths), 2)
            try:
                fig_2a, fig_2b = captured[0], captured[1]
                rank_ax = fig_2a.axes[1]
                self.assertEqual(
                    rank_ax.get_title(),
                    "Median PyPI Rank (Lower = More Popular)",
                )
                self.assertEqual(rank_ax.get_ylabel(), "Median PyPI Rank")
                tick_text = " ".join(
                    label.get_text() for label in rank_ax.get_xticklabels()
                )
                fig_2a.canvas.draw()
                tick_text = " ".join(
                    label.get_text() for label in rank_ax.get_xticklabels()
                )
                self.assertIn("n = 2", tick_text)
                self.assertIn("n = 1", tick_text)
                # Largest collision count is 2 packages; the x-axis must leave
                # headroom (x2 * 1.12) so its value label is off the border.
                self.assertAlmostEqual(fig_2b.axes[0].get_xlim()[1], 2 * 1.12)
                self.assertEqual(
                    fig_2a.get_suptitle(),
                    "PyPI Repository Links: Most Packages Resolve to GitHub",
                )
                self.assertEqual(
                    fig_2b.axes[0].get_title(loc="left"),
                    "Most Shared Repositories Across PyPI Packages",
                )
                for _fig in captured:
                    _titles = []
                    if _fig.get_suptitle():
                        _titles.append(_fig.get_suptitle())
                    for _ax in _fig.axes:
                        for _loc in ("left", "center", "right"):
                            _title = _ax.get_title(loc=_loc)
                            if _title:
                                _titles.append(_title)
                    for _title in _titles:
                        self.assertNotRegex(
                            _title,
                            r"^\s*(?:1a|1b|1c|2a|2b|3a|3b)\s*—",
                            msg=f"chart title still has a numbered prefix: {_title!r}",
                        )
            finally:
                plt.close("all")


if __name__ == "__main__":
    unittest.main()
