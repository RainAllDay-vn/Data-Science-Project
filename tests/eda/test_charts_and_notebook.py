"""Chart theme/title/number formatting, stage chart smoke tests, and
notebook readability (no dev jargon, short def-free cells) plus
top-to-bottom execution over a synthetic fixture."""

import re
import sys
import tempfile
import unittest
from pathlib import Path

try:
    from .helpers import (
        EDA_DIR,
        EDA_PY,
        _synthetic_funnel_df,
        _write_corrupt_manifests,
        _write_synthetic_stage_shards,
        eda,
    )
except ImportError:  # imported as a top-level module (e.g. run as a script)
    from helpers import (
        EDA_DIR,
        EDA_PY,
        _synthetic_funnel_df,
        _write_corrupt_manifests,
        _write_synthetic_stage_shards,
        eda,
    )


class TestThemeTitleAndNumberFormat(unittest.TestCase):
    def test_apply_eda_theme_sets_expected_style(self):
        eda.apply_eda_theme()
        import matplotlib.pyplot as plt

        self.assertEqual(plt.rcParams["axes.spines.top"], False)
        self.assertEqual(plt.rcParams["axes.spines.right"], False)
        self.assertEqual(plt.rcParams["savefig.dpi"], 150)
        self.assertEqual(
            [c.upper() for c in eda.COLORBLIND_PALETTE[:3]],
            ["#4C72B0", "#DD8452", "#55A868"],
        )

    def test_set_insight_title(self):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        try:
            eda.set_insight_title(ax, "Insight title", "source: local data shards | N = 7,661 repos | filter: none")
            self.assertIn("Insight title", ax.get_title(loc="left"))
            all_text = " ".join(t.get_text() for t in ax.texts)
            self.assertIn("source: local data shards | N = 7,661 repos | filter: none", all_text)
        finally:
            plt.close(fig)

    def test_format_compact_number(self):
        cases = {
            0: "0",
            999: "999",
            1000: "1K",
            1500: "1.5K",
            878373: "878.4K",
            211863: "211.9K",
            1234567: "1.2M",
            2500000000: "2.5B",
            -1500: "-1.5K",
            None: "0",
            float("nan"): "0",
            999.96: "1K",
            999_999: "1M",
            -0.4: "0",
            float("inf"): "inf",
        }
        for value, expected in cases.items():
            self.assertEqual(eda.format_compact_number(value), expected, msg=f"value={value}")


class TestStage1ChartsSmoke(unittest.TestCase):
    def test_make_stage1_charts_writes_three_non_empty_pngs(self):
        import matplotlib.pyplot as plt

        funnel_df = _synthetic_funnel_df()
        summary = eda.summarize_corpus_funnel(funnel_df)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            paths = eda.make_stage1_charts(funnel_df, summary, out_dir)
            self.assertEqual(len(paths), 3)
            names = {p.name for p in paths}
            self.assertTrue(any("1a" in n for n in names))
            self.assertTrue(any("1b" in n for n in names))
            self.assertTrue(any("1c" in n for n in names))
            for p in paths:
                self.assertTrue(p.exists(), msg=f"missing {p}")
                self.assertGreater(p.stat().st_size, 0, msg=f"empty {p}")
        plt.close("all")

    def test_stage1_chart_titles_have_no_numbered_prefixes(self):
        import matplotlib.pyplot as plt
        from unittest import mock

        funnel_df = _synthetic_funnel_df()
        summary = eda.summarize_corpus_funnel(funnel_df)
        captured = []
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(
                plt, "close", lambda fig=None, *a, **k: captured.append(fig)
            ):
                paths = eda.make_stage1_charts(funnel_df, summary, Path(td))
            self.assertEqual(len(paths), 3)
            try:
                titles = []
                for fig in captured:
                    if fig.get_suptitle():
                        titles.append(fig.get_suptitle())
                    for ax in fig.axes:
                        for loc in ("left", "center", "right"):
                            title = ax.get_title(loc=loc)
                            if title:
                                titles.append(title)
                for title in titles:
                    self.assertNotRegex(
                        title,
                        r"^\s*(?:1a|1b|1c|2a|2b|3a|3b|4a|4b|5a|5b)\s*—",
                        msg=f"chart title still has a numbered prefix: {title!r}",
                    )
                self.assertIn("Corpus Funnel: Pairs & Distinct Instances", titles)
                self.assertIn(
                    "Repository Size Tiers (Expanded Pairs per Repo)", titles
                )
                self.assertIn(
                    "Per-Repository Pair-Count Skew Across Stages", titles
                )
            finally:
                plt.close("all")

    def test_chart_source_lines_have_no_manifest_attribution(self):
        import matplotlib.pyplot as plt

        source = eda.charts.chart_source_line(n_repos=7661)
        self.assertIn("local", source.lower())
        self.assertNotIn("manifest", source.lower())
        self.assertNotIn("parquet", source.lower())
        self.assertIn("7,661", source)
        plt.close("all")

    def test_set_insight_title_sits_strictly_above_subtitle(self):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8.8, 5.2))
        try:
            ax.bar([0, 1], [1, 2], color=eda.COLORBLIND_PALETTE[0])
            ax.set_ylim(bottom=0)
            eda.set_insight_title(
                ax,
                "Corpus Funnel: Pairs & Distinct Instances",
                "Filtering retains 24.1% of pairs (N = 7,661 repos)",
            )
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            title_text = getattr(ax, "_left_title", None)
            if title_text is None or not title_text.get_text():
                title_text = ax.title
            subtitle_text = next(
                t for t in ax.texts if t.get_text().startswith("Filtering retains")
            )
            title_bbox = title_text.get_window_extent(renderer)
            sub_bbox = subtitle_text.get_window_extent(renderer)
            self.assertGreater(
                title_bbox.y0,
                sub_bbox.y1,
                msg=(
                    f"title bbox bottom ({title_bbox.y0:.2f}) must sit strictly "
                    f"above subtitle bbox top ({sub_bbox.y1:.2f})"
                ),
            )
        finally:
            plt.close(fig)

    def test_headless_figure_smoke_with_theme_and_title(self):
        import matplotlib.pyplot as plt

        eda.apply_eda_theme()
        fig, ax = plt.subplots(figsize=(6, 4))
        try:
            ax.bar(["a", "b"], [1, 2], color=eda.COLORBLIND_PALETTE[0])
            ax.set_ylim(bottom=0)  # zero-based bar baseline
            eda.set_insight_title(ax, "Smoke chart", "headless Agg | N = 2 bars")
            with tempfile.TemporaryDirectory() as td:
                png = Path(td) / "smoke.png"
                fig.savefig(png, dpi=150, bbox_inches="tight")
                self.assertGreater(png.stat().st_size, 0)
        finally:
            plt.close(fig)


class TestNotebookReadabilityAndExecution(unittest.TestCase):
    @staticmethod
    def _parse_cells(py_text: str) -> list[dict]:
        cells, current = [], None
        for line in py_text.splitlines():
            match = re.match(r"^# %% \[(code|markdown)(?: id=[^\s\]]+)?\]", line)
            if match:
                current = {"kind": match.group(1), "lines": []}
                cells.append(current)
            elif current is not None:
                current["lines"].append(line)
        return cells

    def test_section_headings_present_and_no_dev_jargon(self):
        text = EDA_PY.read_text(encoding="utf-8")
        for heading in (
            "## 1. ",
            "## 2. ",
            "## 3. ",
            "## 4. ",
            "## 5. ",
            "## 6. ",
            "## 7. ",
            "## 8. ",
        ):
            self.assertIn(heading, text)
        for banned in (
            "Cell Group",
            "Section 1",
            "Section 2",
            "Section 3",
            "Section 4",
            "Section 5",
            "Section 6",
            "Section 7",
            "Section 8",
            "pytest",
            "Task 2",
            "Task 4",
            "Task 5",
            "Task 6",
            "compatibility helpers",
        ):
            self.assertNotIn(banned, text, msg=f"dev jargon leaked into notebook: {banned!r}")

    def test_code_cells_are_short_and_def_free(self):
        cells = self._parse_cells(EDA_PY.read_text(encoding="utf-8"))
        code_cells = [cell for cell in cells if cell["kind"] == "code"]
        self.assertGreaterEqual(len(code_cells), 5)
        for cell in code_cells:
            self.assertLessEqual(
                len(cell["lines"]), 35, msg=f"code cell too long: {cell['lines'][:3]}..."
            )
            for line in cell["lines"]:
                self.assertLessEqual(len(line), 100, msg=f"line too long: {line!r}")
                self.assertIsNone(
                    re.match(r"^\s*def\s", line), msg=f"def in notebook cell: {line!r}"
                )

    def test_no_implementation_chatter_in_notebook_or_outputs(self):
        banned = (
            "DATA_DIR",
            "EDA_CACHE_DIR",
            "CHART_DIR",
            "RAM cap",
            "RSS now",
            ".parquet",
            ".jsonl",
            "source: ",
            "source: local parquet shards",
            "/home/",
            "missing_n",
            "row_counts",
            "trimmed_mean_5pct",
            "7661.0",
            "1.4 KiB",
            "payload_json",
            "ps_chars",
            "hints_chars",
            "created_at",
            "problem_statement",
            "hints_text",
            "lines_added",
            "lines_deleted",
            "files_changed",
            "step1_output",
            "step2_output",
            "step3_output",
            "step4_output",
            "step5_output",
            "step6_output",
            "step7_output",
            "positive_code_score",
            "positive_code_rank",
            "negative_code_scores",
            "negative_code_rank",
            "negative_ids",
            "negative_codes",
            "positive_id",
            "pool_size",
            "modified_functions_per_instance",
            "code_lengths",
            "zero_task_repos_pct",
            "zero_pair_repos_pct",
            "rank_le10_pct",
            "rank_gt10_pct",
            "hard_negative_band",
            "contaminated_pairs",
            "contamination_pct",
            "score_separation",
            "query_exact_dups",
            "query_hash_dups",
            "positive_code_exact_dups",
            "positive_code_hash_dups",
            "tier_balance",
            "overlap_violations",
            "large_repo_dominance",
            "split_feasibility",
            "pairs_scanned",
            "repos_scanned",
            "score_gap_vs_hardest",
            "pairs_with_band",
            "band_negatives_per_pair",
            "positive_code_chars",
            "negative_code_chars",
        )
        notebook_text = EDA_PY.read_text(encoding="utf-8")
        for term in banned:
            self.assertNotIn(term, notebook_text, msg=f"leaked into eda.py: {term!r}")
        outputs_path = EDA_DIR / "eda.outputs.md"
        if outputs_path.exists():
            outputs_text = outputs_path.read_text(encoding="utf-8")
            for term in banned:
                self.assertNotIn(term, outputs_text, msg=f"leaked into eda.outputs.md: {term!r}")

    def test_executes_top_to_bottom_and_writes_stage_charts(self):
        import os
        import subprocess

        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "data"
            _write_synthetic_stage_shards(data_dir)
            _write_corrupt_manifests(data_dir)  # must be ignored end-to-end
            env = dict(os.environ, DATA_DIR=str(data_dir))
            result = subprocess.run(
                [sys.executable, str(EDA_PY)],
                capture_output=True,
                text=True,
                env=env,
                cwd=td,
                timeout=300,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("manifest", result.stdout.lower())
            charts_dir = data_dir / "eda_cache" / "charts"
            written = sorted(p.name for p in charts_dir.glob("*.png")) if charts_dir.exists() else []
            self.assertEqual(
                written,
                [
                    "stage1_1a_funnel.png",
                    "stage1_1b_repo_tiers.png",
                    "stage1_1c_repo_skew.png",
                    "stage4_4a_pool_and_function_breadth.png",
                    "stage5_5a_cutoff_and_leakage_audit.png",
                    "stage5_5b_split_tier_skew.png",
                ],
            )
            for name in written:
                self.assertGreater((charts_dir / name).stat().st_size, 0, msg=name)


if __name__ == "__main__":
    unittest.main()
