"""Stage 4/5 chart builders and the cross-stage engineering recommendation
table: PNG smoke tests over the real cached audit stats (with synthetic
fallbacks), empty-input tolerance, chart presentation rules, and
plain-English output checks."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

try:
    from .helpers import DATA_DIR, eda
except ImportError:  # imported as a top-level module (e.g. run as a script)
    from helpers import DATA_DIR, eda

STAGE4_CACHE = DATA_DIR / "eda_cache" / "stage4_pool_stats.json"
STAGE5_CACHE = DATA_DIR / "eda_cache" / "stage5_audits.json"
_REAL_CACHES_AVAILABLE = STAGE4_CACHE.exists() and STAGE5_CACHE.exists()

_RECOMMENDATION_PREFIXES = [
    "Corpus funnel:",
    "Sourcing:",
    "Task assembly:",
    "Pair mining:",
    "Quality gates:",
]

_PLAIN_ENGLISH_BANNED_TERMS = (
    "manifest",
    "parquet",
    ".jsonl",
    "None",
    "nan",
    "pool_size",
    "pairs_scanned",
    "repos_scanned",
    "zero_pair_repos_pct",
    "zero_task_repos_pct",
    "modified_functions_per_instance",
    "code_lengths",
    "positive_code_chars",
    "negative_code_chars",
    "positive_code_score",
    "positive_code_rank",
    "negative_code_scores",
    "negative_ids",
    "negative_codes",
    "positive_id",
    "rank_le10_pct",
    "rank_gt10_pct",
    "hard_negative_band",
    "score_gap_vs_hardest",
    "pairs_with_band",
    "band_negatives_per_pair",
    "score_separation",
    "contaminated_pairs",
    "contamination_pct",
    "query_exact_dups",
    "query_hash_dups",
    "positive_code_exact_dups",
    "positive_code_hash_dups",
    "tier_balance",
    "overlap_violations",
    "large_repo_dominance",
    "split_feasibility",
)


def _synthetic_pool_stats() -> dict:
    return {
        "pairs_scanned": 893467,
        "repos_scanned": 7661,
        "zero_pair_repos_pct": 40.6,
        "modified_functions_per_instance": {"median": 2.0, "p90": 10.0},
        "pool_size": {"median": 1087.0, "p99": 56981.0},
        "code_lengths": {
            "positive": {"median": 824.0, "p90": 3759.0},
            "negative": {"median": 419.0, "p90": 1781.0},
        },
    }


def _synthetic_audits() -> dict:
    return {
        "step6": {
            "score_rank": {
                "rank_le10_pct": 24.3,
                "positive_code_score": {"median": 118.4},
            }
        },
        "step7": {
            "score_rank": {
                "rank_le10_pct": 100.0,
                "positive_code_score": {"median": 241.2},
            },
            "contamination": {"pairs_audited": 214489, "contaminated_pairs": 0},
        },
        "split_feasibility": {
            "overlap_violations": 0,
            "large_repo_dominance": 92.6,
            "tier_balance": {"zero": 3113, "small": 1173, "large": 917},
        },
    }


def _stage45_payloads() -> tuple[dict, dict]:
    """Real cached audit stats when available, synthetic equivalents otherwise."""
    if _REAL_CACHES_AVAILABLE:
        return (
            json.loads(STAGE4_CACHE.read_text(encoding="utf-8")),
            json.loads(STAGE5_CACHE.read_text(encoding="utf-8")),
        )
    return _synthetic_pool_stats(), _synthetic_audits()


def _synthetic_stage_results() -> dict:
    """Notebook-shaped stage payloads for the recommendation builders."""
    pool_stats, audits = _stage45_payloads()
    return {
        "stage1": {
            "step5": {"total_pairs": 893467},
            "step7": {"total_pairs": 214489},
            "attrition": {
                "pair_retention_pct_step6_to_step7": 24.1,
                "instance_retention_pct_step6_to_step7": 71.1,
            },
        },
        "stage2": {
            "audit": {
                "total_packages": 11000,
                "retention_rate": 86.5,
                "unique_owner_repos": 7766,
            },
            "collisions": pd.DataFrame(
                [{"package_count": 398}, {"package_count": 2}, {"package_count": 1}]
            ),
        },
        "stage3": {
            "issue": {
                "problem_statement_words": {"median": 131},
                "hints_text_words": {"median": 7},
                "short_rates": {"hints_text": 50.4},
            },
            "patch": {
                "files_changed": {"median": 2},
                "lines_added": {"median": 20},
                "lines_deleted": {"median": 5},
            },
        },
        "stage4": pool_stats,
        "stage5": audits,
    }


def _capture_chart_figures(builder, payload, out_dir):
    """Run a chart builder while capturing the figures it creates."""
    import matplotlib.pyplot as plt

    captured = []
    with mock.patch.object(plt, "close", lambda fig=None, *a, **k: captured.append(fig)):
        paths = builder(payload, Path(out_dir))
    return paths, [fig for fig in captured if fig is not None]


def _all_figure_text(fig) -> list[str]:
    texts = []
    if fig._suptitle is not None and fig._suptitle.get_text():
        texts.append(fig._suptitle.get_text())
    for ax in fig.axes:
        for loc in ("left", "center", "right"):
            title = ax.get_title(loc=loc)
            if title:
                texts.append(title)
        texts.extend(t.get_text() for t in ax.texts)
    texts.extend(t.get_text() for t in fig.texts)
    return texts


class TestStage45ChartSmoke(unittest.TestCase):
    @unittest.skipUnless(_REAL_CACHES_AVAILABLE, "real eda_cache audit stats not present")
    def test_stage_chart_builders_write_expected_pngs(self):
        pool_stats, audits = _stage45_payloads()
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            paths4 = eda.make_stage4_charts(pool_stats, out_dir)
            paths5 = eda.make_stage5_charts(audits, out_dir)
            self.assertEqual(
                [p.name for p in paths4],
                [
                    "stage4_4a_pool_and_function_breadth.png",
                    "stage4_4b_code_length_comparison.png",
                ],
            )
            self.assertEqual(
                [p.name for p in paths5],
                [
                    "stage5_5a_cutoff_and_leakage_audit.png",
                    "stage5_5b_split_tier_skew.png",
                ],
            )
            for path in paths4 + paths5:
                self.assertTrue(path.exists(), msg=f"missing {path}")
                self.assertGreater(path.stat().st_size, 0, msg=f"empty {path}")

    def test_chart_titles_have_no_numbered_prefixes(self):
        pool_stats, audits = _stage45_payloads()
        with tempfile.TemporaryDirectory() as td:
            _, figs4 = _capture_chart_figures(eda.make_stage4_charts, pool_stats, td)
            _, figs5 = _capture_chart_figures(eda.make_stage5_charts, audits, td)
            titles = [
                text
                for fig in figs4 + figs5
                for text in _all_figure_text(fig)
            ]
            self.assertTrue(titles, msg="chart builders produced no figure text")
            for title in titles:
                self.assertNotRegex(
                    title,
                    r"^\s*(?:4a|4b|5a|5b)\s*—",
                    msg=f"chart title still has a numbered prefix: {title!r}",
                )
        import matplotlib.pyplot as plt

        plt.close("all")

    def test_chart_text_has_no_implementation_chatter(self):
        pool_stats, audits = _stage45_payloads()
        with tempfile.TemporaryDirectory() as td:
            _, figs4 = _capture_chart_figures(eda.make_stage4_charts, pool_stats, td)
            _, figs5 = _capture_chart_figures(eda.make_stage5_charts, audits, td)
            for fig in figs4 + figs5:
                for text in _all_figure_text(fig):
                    lowered = text.lower()
                    for banned in ("manifest", "parquet", ".jsonl"):
                        self.assertNotIn(banned, lowered, msg=f"in {text!r}")
        import matplotlib.pyplot as plt

        plt.close("all")

    def test_suptitle_sits_strictly_above_subtitle(self):
        pool_stats, audits = _stage45_payloads()
        with tempfile.TemporaryDirectory() as td:
            _, figs4 = _capture_chart_figures(eda.make_stage4_charts, pool_stats, td)
            _, figs5 = _capture_chart_figures(eda.make_stage5_charts, audits, td)
            multi_panel = [fig for fig in figs4 + figs5 if len(fig.axes) >= 2]
            self.assertTrue(multi_panel, msg="no multi-panel charts were captured")
            for fig in multi_panel:
                self.assertTrue(fig._suptitle.get_text(), msg="missing suptitle")
                subtitles = [
                    t for t in fig.texts if t is not fig._suptitle and t.get_text()
                ]
                self.assertTrue(subtitles, msg="multi-panel chart has no subtitle")
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                title_bbox = fig._suptitle.get_window_extent(renderer)
                for subtitle in subtitles:
                    sub_bbox = subtitle.get_window_extent(renderer)
                    self.assertGreater(
                        title_bbox.y0,
                        sub_bbox.y1,
                        msg=(
                            f"suptitle bbox bottom ({title_bbox.y0:.2f}) must sit "
                            f"strictly above subtitle bbox top ({sub_bbox.y1:.2f})"
                        ),
                    )
        import matplotlib.pyplot as plt

        plt.close("all")


class TestChartInputTolerance(unittest.TestCase):
    def test_empty_results_produce_no_charts(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(eda.make_stage4_charts({}, Path(td)), [])
            self.assertEqual(eda.make_stage5_charts({}, Path(td)), [])
            self.assertEqual(eda.make_stage4_charts(None, Path(td)), [])
            self.assertEqual(eda.make_stage5_charts(None, Path(td)), [])
        import matplotlib.pyplot as plt

        plt.close("all")

    def test_minimal_flat_payloads_still_render(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            paths4 = eda.make_stage4_charts({"pool_size": {"median": 3}}, out_dir)
            self.assertEqual(len(paths4), 1)
            paths4_pairs = eda.make_stage4_charts(
                {"pairs_scanned": 5, "zero_pair_repos_pct": 25.0}, out_dir
            )
            self.assertEqual(len(paths4_pairs), 1)
            paths5 = eda.make_stage5_charts({"contaminated_pairs": 1}, out_dir)
            self.assertEqual(len(paths5), 1)
            for path in paths4 + paths4_pairs + paths5:
                self.assertGreater(path.stat().st_size, 0, msg=f"empty {path}")
        import matplotlib.pyplot as plt

        plt.close("all")

    def test_stage5_nonnegative_panels_start_at_zero(self):
        import matplotlib.pyplot as plt

        ylims: list[float] = []
        orig_close = plt.close

        def _capture_close(fig=None):
            if fig is not None and hasattr(fig, "axes") and len(fig.axes) >= 2:
                ylims.extend(ax.get_ylim()[0] for ax in fig.axes[:2])
            return orig_close(fig)

        with tempfile.TemporaryDirectory() as td, mock.patch.object(
            plt, "close", side_effect=_capture_close
        ):
            eda.make_stage5_charts(_synthetic_stage_results()["stage5"], Path(td))
        self.assertEqual(ylims[:2], [0.0, 0.0])


class TestBuildRecommendations(unittest.TestCase):
    def test_build_recommendations_covers_stages_in_canonical_order(self):
        recommendations = eda.build_recommendations(_synthetic_stage_results())
        self.assertEqual(len(recommendations), len(_RECOMMENDATION_PREFIXES))
        for recommendation, prefix in zip(recommendations, _RECOMMENDATION_PREFIXES):
            self.assertTrue(
                recommendation.startswith(prefix),
                msg=f"{recommendation!r} does not start with {prefix!r}",
            )
            self.assertTrue(recommendation.endswith("."), msg=recommendation)

    def test_format_recommendations_table_shape_and_order(self):
        table = eda.format_recommendations_table(_synthetic_stage_results())
        self.assertEqual(
            list(table.columns),
            ["Pipeline Stage", "Observed Signal", "Engineering Recommendation"],
        )
        self.assertEqual(
            table["Pipeline Stage"].tolist(),
            [
                "1. Corpus Funnel",
                "2. Sourcing & Links",
                "3. Tasks & Patches",
                "4. Function Pools",
                "5. Cutoffs & Splits",
            ],
        )
        for signal, recommendation in zip(
            table["Observed Signal"], table["Engineering Recommendation"]
        ):
            self.assertTrue(signal.strip(), msg="empty observed signal")
            self.assertFalse(signal.startswith((" ", "_")), msg=signal)
            self.assertTrue(recommendation.strip(), msg="empty recommendation")

    def test_unknown_and_empty_stages_are_skipped(self):
        pool_stats, _audits = _stage45_payloads()
        recommendations = eda.build_recommendations(
            {"stage1": {}, "stageN": {"anything": 1}, "stage4": pool_stats}
        )
        self.assertEqual(len(recommendations), 1)
        self.assertTrue(recommendations[0].startswith("Pair mining:"))

    def test_wrapper_payloads_are_unwrapped(self):
        pool_stats, audits = _stage45_payloads()
        recommendations = eda.build_recommendations(
            {"stage4": {"summary": pool_stats}, "stage5": {"audits": audits}}
        )
        self.assertEqual(len(recommendations), 2)
        self.assertTrue(recommendations[0].startswith("Pair mining:"))
        self.assertTrue(recommendations[1].startswith("Quality gates:"))

    def test_empty_dataframe_stage_is_skipped(self):
        recommendations = eda.build_recommendations(
            {"stage3": pd.DataFrame(), "stage4": _stage45_payloads()[0]}
        )
        self.assertEqual(len(recommendations), 1)
        self.assertTrue(recommendations[0].startswith("Pair mining:"))

    def test_flat_stage5_count_payload_is_supported(self):
        recommendations = eda.build_recommendations({"stage5": {"contaminated_pairs": 0}})
        self.assertEqual(len(recommendations), 1)
        self.assertTrue(recommendations[0].startswith("Quality gates:"))

    def test_recommendations_are_plain_english(self):
        table = eda.format_recommendations_table(_synthetic_stage_results())
        combined = " ".join(
            list(table["Observed Signal"]) + list(table["Engineering Recommendation"])
        )
        for banned in _PLAIN_ENGLISH_BANNED_TERMS:
            self.assertNotIn(banned, combined, msg=f"leaked into recommendations: {banned!r}")


if __name__ == "__main__":
    unittest.main()
