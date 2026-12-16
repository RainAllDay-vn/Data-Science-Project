"""Stage 3 issue-length, patch-breadth, and temporal-span metrics plus the
RAM-safe streaming task-metrics cache, presentation tables, and charts."""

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

PATCH = "--- a/f.py\n+++ b/f.py\n@@ -1,2 +1,3 @@\n a\n+b\n c\n"
PATCH2 = (
    "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n"
    "@@ -1,2 +1,2 @@\n keep\n-old\n+new\n"
    "diff --git a/y.py b/y.py\n--- a/y.py\n+++ b/y.py\n"
    "@@ -1,1 +1,2 @@\n ctx\n+extra\n"
)

RENAME_ONLY_PATCH = (
    "diff --git a/old.py b/new.py\nsimilarity index 100%\n"
    "rename from old.py\nrename to new.py\n"
)
BINARY_PATCH = (
    "diff --git a/bin.dat b/bin.dat\nindex 1234567..89abcde 100644\n"
    "Binary files a/bin.dat and b/bin.dat differ\n"
)
MODE_ONLY_PATCH = "diff --git a/run.sh b/run.sh\nold mode 100644\nnew mode 100755\n"
EMPTY_NEW_FILE_PATCH = (
    "diff --git a/empty.py b/empty.py\nnew file mode 100644\nindex 0000000..e69de29\n"
)


def _unidiff_reference_counts(text):
    """``PatchSet`` counts as ``patch_breadth_stats`` maps them (errors -> zeros)."""
    from unidiff import PatchSet

    try:
        patch_set = PatchSet(text)
    except Exception:
        return (0, 0, 0, 0)
    added = deleted = 0
    for patched_file in patch_set:
        for hunk in patched_file:
            for line in hunk:
                if line.line_type == "+":
                    added += 1
                elif line.line_type == "-":
                    deleted += 1
    return (
        len(patch_set),
        sum(len(patched_file) for patched_file in patch_set),
        added,
        deleted,
    )


class TestStage3Metrics(unittest.TestCase):
    def test_issue_length_stats_and_short_rate(self):
        df = pd.DataFrame({"problem_statement": ["word " * 60, "short"],
                           "hints_text": ["y" * 60, ""]})
        s = eda.issue_length_stats(df)
        self.assertEqual(s["problem_statement_chars"]["n"], 2)
        self.assertAlmostEqual(s["short_rates"]["problem_statement"], 50.0, places=6)
        self.assertAlmostEqual(s["short_rates"]["hints_text"], 50.0, places=6)
        self.assertAlmostEqual(s["problem_statement_words"]["median"], 30.5, places=9)
        self.assertAlmostEqual(s["hints_text_words"]["median"], 0.5, places=9)

    def test_issue_length_stats_handles_missing_values_and_columns(self):
        df = pd.DataFrame({"problem_statement": [None, float("nan"), "one"], "hints_text": [None, "two words", ""]})
        s = eda.issue_length_stats(df)
        self.assertEqual(s["problem_statement_chars"]["n"], 3)
        self.assertAlmostEqual(s["problem_statement_chars"]["median"], 0.0, places=9)
        self.assertAlmostEqual(s["short_rates"]["problem_statement"], 100.0, places=6)

        empty = eda.issue_length_stats(pd.DataFrame())
        self.assertEqual(empty["problem_statement_chars"]["n"], 0)
        self.assertIsNone(empty["hints_text_words"]["median"])
        self.assertEqual(empty["short_rates"], {"problem_statement": 0.0, "hints_text": 0.0})

    def test_patch_breadth_and_missing_test_patch(self):
        patch = "--- a/f.py\n+++ b/f.py\n@@ -1,2 +1,3 @@\n a\n+b\n c\n"
        df = pd.DataFrame({"patch": [patch], "test_patch": [None]})   # step4 shape: no test_patch
        s = eda.patch_breadth_stats(df)
        self.assertEqual(s["files_changed"]["median"], 1.0)
        self.assertEqual(s["lines_added"]["median"], 1.0)
        self.assertEqual(s["lines_deleted"]["median"], 0.0)

        # No test_patch column at all, plus a malformed diff and an empty patch.
        df2 = pd.DataFrame({"patch": [PATCH2, "not a diff", ""]})
        s2 = eda.patch_breadth_stats(df2)
        self.assertEqual(s2["files_changed"]["n"], 3)
        self.assertEqual(s2["files_changed"]["median"], 0.0)
        self.assertEqual(s2["hunks"]["median"], 0.0)
        self.assertEqual(s2["lines_added"]["median"], 0.0)
        self.assertEqual(s2["lines_deleted"]["median"], 0.0)
        first_row = eda.patch_breadth_stats(pd.DataFrame({"patch": [PATCH2]}))
        self.assertEqual(first_row["files_changed"]["median"], 2.0)
        self.assertEqual(first_row["hunks"]["median"], 2.0)
        self.assertEqual(first_row["lines_added"]["median"], 2.0)
        self.assertEqual(first_row["lines_deleted"]["median"], 1.0)

    def test_patch_breadth_empty_frame(self):
        s = eda.patch_breadth_stats(pd.DataFrame())
        for key in ("files_changed", "hunks", "lines_added", "lines_deleted"):
            self.assertEqual(s[key]["n"], 0, msg=key)
            self.assertIsNone(s[key]["median"], msg=key)

    def test_patch_counts_fast_matches_unidiff_on_tricky_diffs(self):
        cases = {
            "rename_only": (RENAME_ONLY_PATCH, (1, 0, 0, 0)),
            "binary": (BINARY_PATCH, (1, 0, 0, 0)),
            "mode_only": (MODE_ONLY_PATCH, (1, 0, 0, 0)),
            "empty_new_file_git": (EMPTY_NEW_FILE_PATCH, (1, 0, 0, 0)),
            "empty_new_file_plain": ("--- /dev/null\n+++ b/empty.py\n", (1, 0, 0, 0)),
            "plain_diff_u": (PATCH, (1, 1, 1, 0)),
            "git_two_files": (PATCH2, (2, 2, 2, 1)),
            "rename_with_change": (
                "diff --git a/old.py b/new.py\nrename from old.py\nrename to new.py\n"
                "--- a/old.py\n+++ b/new.py\n@@ -1,1 +1,1 @@\n-old\n+new\n",
                (1, 1, 1, 1),
            ),
            "truncated_hunk_eof": (
                "--- a/f.py\n+++ b/f.py\n@@ -1,5 +1,5 @@\n a\n+b\n",
                (0, 0, 0, 0),
            ),
            "truncated_hunk_interrupted": (
                "--- a/f.py\n+++ b/f.py\n@@ -1,5 +1,5 @@\n a\n"
                "diff --git a/g.py b/g.py\n--- a/g.py\n+++ b/g.py\n"
                "@@ -1,1 +1,1 @@\n-x\n+y\n",
                (0, 0, 0, 0),
            ),
            "garbage": ("not a diff\n", (0, 0, 0, 0)),
            "empty": ("", (0, 0, 0, 0)),
            # \x85 is a line boundary for str.splitlines() but not for
            # unidiff's StringIO; the added line must count exactly once.
            "unicode_break_in_added_line": (
                "--- a/f.py\n+++ b/f.py\n@@ -1,1 +1,2 @@\n ctx\n+before\x85after\n",
                (1, 1, 1, 0),
            ),
        }
        for name, (text, expected) in cases.items():
            with self.subTest(case=name):
                self.assertEqual(eda.metrics._patch_counts_fast(text), expected)
                self.assertEqual(_unidiff_reference_counts(text), expected)
                stats = eda.patch_breadth_stats(pd.DataFrame({"patch": [text]}))
                self.assertEqual(
                    tuple(int(stats[key]["median"]) for key in (
                        "files_changed", "hunks", "lines_added", "lines_deleted"
                    )),
                    expected,
                )

    def test_stage3_temporal_span_over_created_at(self):
        df = pd.DataFrame({"created_at": pd.to_datetime(["2023-01-01", "2023-01-31"])})
        s = eda.stage3_temporal_span(df)
        self.assertEqual(s["date_columns"], ["created_at"])
        self.assertEqual(s["span_days"], 30)

    def test_stage3_temporal_span_missing_safe(self):
        self.assertEqual(eda.stage3_temporal_span(pd.DataFrame()),
                         {"date_columns": [], "span_days": None})
        all_nat = pd.DataFrame({"created_at": pd.to_datetime([None, None])})
        self.assertEqual(eda.stage3_temporal_span(all_nat), {"date_columns": [], "span_days": None})
        strings = pd.DataFrame({"created_at": ["2023-01-01T00:00:00Z", "2023-01-11T00:00:00Z"]})
        self.assertEqual(eda.stage3_temporal_span(strings)["span_days"], 10)
        numeric = pd.DataFrame({"rank": [0, 100], "created_at": ["2023-01-01", "2023-01-02"]})
        self.assertEqual(eda.stage3_temporal_span(numeric)["date_columns"], ["created_at"])


class TestStage3StreamingCache(unittest.TestCase):
    def _fixtures(self, data_dir: Path) -> None:
        tasks = data_dir / "step3_output" / "tasks"
        tasks.mkdir(parents=True)
        pq.write_table(
            pa.table(
                {
                    "repo": ["a/b", "a/b"],
                    "problem_statement": ["word " * 60, "short"],
                    "hints_text": ["", "hint text"],
                    "patch": [PATCH, PATCH],
                    "test_patch": [None, None],
                    "created_at": ["2023-01-01T00:00:00Z", "2023-01-31T00:00:00Z"],
                }
            ),
            tasks / "a__b-task-instances.parquet",
        )
        dedup = data_dir / "step4_output" / "tasks" / "a" / "b"
        dedup.mkdir(parents=True)
        payload = {
            "repo": "a/b",
            "problem_statement": "one two three",
            "hints_text": "",
            "patch": PATCH2,
            "created_at": "2023-02-15T00:00:00Z",
        }
        pq.write_table(
            pa.table(
                {
                    "repo": ["a/b"],
                    "instance_id": ["a__b-1"],
                    "payload_json": [json.dumps(payload)],
                }
            ),
            dedup / "part-000000.parquet",
        )

    def test_streaming_cache_round_trip(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "data"
            cache_dir = Path(td) / "cache"
            self._fixtures(data_dir)
            df = eda.load_or_compute_stage3_task_metrics(data_dir, cache_dir=cache_dir)
            self.assertEqual(
                list(df.columns),
                [
                    "stage", "repo", "ps_chars", "ps_words", "hints_chars", "hints_words",
                    "files_changed", "hunks", "lines_added", "lines_deleted", "created_at_utc",
                ],
            )
            self.assertEqual(df["stage"].tolist(), ["raw", "raw", "deduplicated"])
            raw = df[df["stage"] == "raw"]
            self.assertEqual(raw["ps_chars"].tolist(), [300, 5])
            self.assertEqual(raw["ps_words"].tolist(), [60, 1])
            self.assertEqual(raw["files_changed"].tolist(), [1, 1])
            dedup = df[df["stage"] == "deduplicated"]
            self.assertEqual(dedup.iloc[0]["files_changed"], 2)
            self.assertEqual(dedup.iloc[0]["lines_added"], 2)
            self.assertEqual(dedup.iloc[0]["lines_deleted"], 1)
            self.assertTrue(df["created_at_utc"].notna().all())
            self.assertTrue((cache_dir / "stage3_task_metrics.parquet").exists())

            cached = eda.load_or_compute_stage3_task_metrics(data_dir, cache_dir=cache_dir)
            pd.testing.assert_frame_equal(df, cached)
            refreshed = eda.load_or_compute_stage3_task_metrics(
                data_dir, cache_dir=cache_dir, force=True
            )
            pd.testing.assert_frame_equal(df, refreshed)

    def test_streaming_bounded_reader_path(self):
        # Force every shard down the giant-shard bounded-reader path (the
        # synthetic shards are snappy-coded, so this also exercises the
        # fallback to the standard reader) and confirm identical rows.
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "data"
            self._fixtures(data_dir)
            expected = eda.load_or_compute_stage3_task_metrics(data_dir, cache_dir=None)
            with mock.patch.object(eda.loaders, "_GIANT_SHARD_BYTES", 0):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    via_bounded = eda.load_or_compute_stage3_task_metrics(data_dir, cache_dir=None)
            pd.testing.assert_frame_equal(expected, via_bounded)

    def test_bounded_column_reader_matches_arrow_on_zstd(self):
        values = ["alpha " * 300, None, "beta", "alpha " * 300, "gamma\n" * 200, ""]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "shard.parquet"
            pq.write_table(
                pa.table({"patch": pa.array(values, type=pa.string())}),
                path,
                compression="zstd",
                use_dictionary=True,
                data_page_size=1024,
            )
            got = list(eda.loaders._iter_column_values_bounded(path, "patch"))
            self.assertEqual(got, values)

    def test_streaming_cache_counts_rename_only_patch_as_one_file(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "data"
            tasks = data_dir / "step3_output" / "tasks"
            tasks.mkdir(parents=True)
            pq.write_table(
                pa.table(
                    {
                        "repo": ["a/b"],
                        "problem_statement": ["one two three"],
                        "hints_text": [""],
                        "patch": [RENAME_ONLY_PATCH],
                        "created_at": ["2023-01-01T00:00:00Z"],
                    }
                ),
                tasks / "a__b-task-instances.parquet",
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                df = eda.load_or_compute_stage3_task_metrics(data_dir, cache_dir=None)
            self.assertEqual(df.iloc[0]["files_changed"], 1)
            self.assertEqual(df.iloc[0]["hunks"], 0)
            self.assertEqual(df.iloc[0]["lines_added"], 0)
            self.assertEqual(df.iloc[0]["lines_deleted"], 0)

    def test_bounded_reader_payload_json_zstd_branch(self):
        payloads = [
            {
                "repo": "a/b",
                "problem_statement": "one two three four",
                "hints_text": "hint",
                "patch": PATCH2,
                "created_at": "2023-02-15T00:00:00Z",
            }
        ] * 4
        values = [json.dumps(payload) for payload in payloads]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "part-000000.parquet"
            pq.write_table(
                pa.table(
                    {
                        "repo": ["a/b"] * len(values),
                        "payload_json": pa.array(values, type=pa.string()),
                    }
                ),
                path,
                compression="zstd",
                use_dictionary=True,
                data_page_size=1024,
            )
            rows = eda.loaders._extract_compact_rows_bounded(
                path, "deduplicated", "a/b", True
            )
            self.assertEqual(len(rows), len(values))
            first = rows[0]
            self.assertEqual(first[0], "deduplicated")
            self.assertEqual(first[1], "a/b")
            self.assertEqual(first[2], len("one two three four"))
            self.assertEqual(first[3], 4)
            self.assertEqual(first[6], 2)  # files_changed from PATCH2
            self.assertEqual(first[8], 2)  # lines_added
            self.assertEqual(first[9], 1)  # lines_deleted
            self.assertFalse(pd.isna(first[10]))

    def test_bounded_reader_malformed_payload_single_summary_warning(self):
        good = json.dumps(
            {
                "repo": "a/b",
                "problem_statement": "one two",
                "hints_text": "",
                "patch": PATCH,
                "created_at": "2023-01-01T00:00:00Z",
            }
        )
        values = [good, "{not valid json", good]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "part-000000.parquet"
            pq.write_table(
                pa.table(
                    {
                        "repo": ["a/b"] * len(values),
                        "payload_json": pa.array(values, type=pa.string()),
                    }
                ),
                path,
                compression="zstd",
                use_dictionary=True,
                data_page_size=1024,
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                rows = eda.loaders._extract_compact_rows_bounded(
                    path, "deduplicated", "a/b", True
                )
            self.assertEqual(len(rows), 3)
            malformed = [
                w for w in caught if "malformed payload_json" in str(w.message)
            ]
            self.assertEqual(len(malformed), 1, msg=str([str(w.message) for w in caught]))
            self.assertIn("1 malformed", str(malformed[0].message))
            # The malformed row still yields a (zeroed) compact row via the repo column.
            self.assertEqual(rows[1][1], "a/b")
            self.assertEqual(rows[1][2], 0)

    def test_streaming_missing_dirs_returns_typed_empty(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "data"
            data_dir.mkdir(parents=True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                df = eda.load_or_compute_stage3_task_metrics(
                    data_dir, cache_dir=Path(td) / "cache"
                )
            self.assertTrue(df.empty)
            self.assertIn("created_at_utc", df.columns)
            self.assertEqual(str(df["created_at_utc"].dtype), "datetime64[ns, UTC]")

    def test_load_stage_data_columns_on_step3_and_step4(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "data"
            self._fixtures(data_dir)
            step3 = eda.load_stage_data(
                data_dir, "step3", columns=["repo", "problem_statement"]
            )
            self.assertIn("problem_statement", step3.columns)
            self.assertIn("repo", step3.columns)
            self.assertEqual(len(step3), 2)
            step4 = eda.load_stage_data(
                data_dir, "step4", columns=["repo", "problem_statement"]
            )
            self.assertIn("problem_statement", step4.columns)
            self.assertEqual(step4.iloc[0]["problem_statement"], "one two three")


class TestStage3PresentationAndCharts(unittest.TestCase):
    def _compact_df(self):
        return pd.DataFrame(
            {
                "stage": ["raw", "raw", "deduplicated"],
                "repo": ["a/b"] * 3,
                "ps_chars": [300, 5, 100],
                "ps_words": [60, 1, 20],
                "hints_chars": [0, 10, 30],
                "hints_words": [0, 2, 5],
                "files_changed": [1, 2, 1],
                "hunks": [1, 3, 2],
                "lines_added": [10, 40, 15],
                "lines_deleted": [5, 20, 5],
                "created_at_utc": pd.to_datetime(
                    ["2022-01-01", "2023-06-01", "2024-01-01"], utc=True
                ),
            }
        )

    def test_issue_patch_table_from_stats_and_dash_empty(self):
        df = self._compact_df()
        stats = {
            "Raw Tasks": eda.summarize_task_metric_frame(df[df["stage"] == "raw"]),
            "Deduplicated Tasks": eda.summarize_task_metric_frame(df[df["stage"] == "deduplicated"]),
        }
        table = eda.format_stage3_issue_patch_table(stats)
        self.assertEqual(table.index.name, "Measure")
        self.assertEqual(list(table.columns), ["Raw Tasks", "Deduplicated Tasks"])
        self.assertEqual(table.loc["Tasks Analysed", "Raw Tasks"], "2")
        self.assertEqual(table.loc["Problem Statement — Median Words", "Raw Tasks"], "30.5")
        self.assertEqual(table.loc["Files Changed — Median", "Deduplicated Tasks"], "1")
        self.assertEqual(table.loc["Lines Added — Median", "Raw Tasks"], "25")

        empty = eda.format_stage3_issue_patch_table({})
        self.assertEqual(list(empty.columns), ["Raw Tasks", "Deduplicated Tasks"])
        self.assertEqual(empty.loc["Tasks Analysed", "Raw Tasks"], "—")
        self.assertEqual(empty.loc["Lines Deleted — Median", "Deduplicated Tasks"], "—")

    def test_temporal_span_table_from_frame_and_empty(self):
        table = eda.format_temporal_span_table(self._compact_df())
        by_measure = table.set_index("Measure")["Value"]
        self.assertEqual(by_measure["Earliest Task Creation"], "2022-01-01")
        self.assertEqual(by_measure["Latest Task Creation"], "2024-01-01")
        self.assertIn("days", by_measure["Time Span"])

        empty = eda.format_temporal_span_table(pd.DataFrame()).set_index("Measure")["Value"]
        self.assertEqual(empty["Earliest Task Creation"], "—")
        self.assertEqual(empty["Time Span"], "—")

    def test_stage3_presentation_has_no_raw_field_names(self):
        df = self._compact_df()
        stats = {"Raw Tasks": eda.summarize_task_metric_frame(df)}
        blob = eda.format_stage3_issue_patch_table(stats).to_string().lower()
        blob += eda.format_temporal_span_table(df).to_string().lower()
        for raw in (
            "problem_statement", "hints_text", "lines_added", "lines_deleted",
            "files_changed", "created_at", "ps_chars", "hints_chars", "missing_n",
        ):
            self.assertNotIn(raw, blob)

    def test_make_stage3_charts_writes_pngs_and_skips_empty(self):
        import matplotlib.pyplot as plt

        with tempfile.TemporaryDirectory() as td:
            paths = eda.make_stage3_charts(self._compact_df(), Path(td))
            self.assertEqual(
                {p.name for p in paths},
                {"stage3_3a_issue_and_patch_breadth.png", "stage3_3b_task_timeline.png"},
            )
            for path in paths:
                self.assertGreater(path.stat().st_size, 0)
            self.assertEqual(eda.make_stage3_charts(pd.DataFrame(), Path(td) / "empty"), [])
        plt.close("all")

    def _captured_stage3_figs(self, df, out_dir):
        import matplotlib.pyplot as plt
        from unittest import mock

        captured = []
        with mock.patch.object(
            plt, "close", lambda fig=None, *a, **k: captured.append(fig)
        ):
            paths = eda.make_stage3_charts(df, Path(out_dir))
        return paths, captured

    def test_stage3a_legend_does_not_overlap_bars_or_value_labels(self):
        import matplotlib.pyplot as plt

        with tempfile.TemporaryDirectory() as td:
            _paths, figs = self._captured_stage3_figs(self._compact_df(), td)
        try:
            fig = figs[0]
            self.assertEqual(len(fig.axes), 3)
            renderer = fig.canvas.get_renderer()
            for ax in fig.axes:
                legend = ax.get_legend()
                self.assertIsNotNone(legend)
                legend_bbox = legend.get_window_extent(renderer)
                for patch in ax.patches:
                    self.assertFalse(
                        legend_bbox.overlaps(patch.get_window_extent(renderer)),
                        msg=f"legend overlaps a bar patch in panel {ax.get_title()!r}",
                    )
                for text in ax.texts:
                    self.assertFalse(
                        legend_bbox.overlaps(text.get_window_extent(renderer)),
                        msg=f"legend overlaps value label {text.get_text()!r}",
                    )
        finally:
            plt.close("all")

    def test_stage3a_ytick_labels_are_strictly_unique(self):
        import matplotlib.pyplot as plt

        with tempfile.TemporaryDirectory() as td:
            _paths, figs = self._captured_stage3_figs(self._compact_df(), td)
        try:
            fig = figs[0]
            fig.canvas.draw()
            for ax in fig.axes:
                labels = [
                    tick.get_text()
                    for tick in ax.get_yticklabels()
                    if tick.get_text()
                ]
                self.assertTrue(labels, msg=f"no y tick labels in {ax.get_title()!r}")
                self.assertEqual(
                    len(labels),
                    len(set(labels)),
                    msg=f"duplicate y tick labels {labels} in {ax.get_title()!r}",
                )
        finally:
            plt.close("all")

    def test_stage3_subtitles_state_single_stage_counts_without_double_counting(self):
        import matplotlib.pyplot as plt

        with tempfile.TemporaryDirectory() as td:
            _paths, figs = self._captured_stage3_figs(self._compact_df(), td)
        try:
            fig_3a, fig_3b = figs[0], figs[1]
            subtitle_3a = " ".join(text.get_text() for text in fig_3a.texts)
            self.assertIn("Comparing 2 raw vs 1 deduplicated tasks", subtitle_3a)
            self.assertNotIn("3 tasks", subtitle_3a)
            subtitle_3b = " ".join(
                text.get_text() for ax in fig_3b.axes for text in ax.texts
            )
            # The compact fixture's only deduplicated task is dated 2024-01-01,
            # so the timeline must show that single assembled task, not the
            # combined raw + deduplicated span.
            self.assertIn("N = 1 assembled tasks", subtitle_3b)
            self.assertIn("2024-01-01", subtitle_3b)
        finally:
            plt.close("all")

    def test_stage3_chart_titles_have_no_numbered_prefixes(self):
        import matplotlib.pyplot as plt

        with tempfile.TemporaryDirectory() as td:
            _paths, figs = self._captured_stage3_figs(self._compact_df(), td)
        try:
            fig_3a, fig_3b = figs[0], figs[1]
            self.assertEqual(
                fig_3a.get_suptitle(),
                "Issue Length & Patch Breadth: Typical Fixes Stay Focused",
            )
            self.assertEqual(
                fig_3b.axes[0].get_title(loc="left"),
                "Task Creation Timeline: Volume Builds Over Time",
            )
            titles = []
            for fig in figs:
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
                    r"^\s*(?:1a|1b|1c|2a|2b|3a|3b)\s*—",
                    msg=f"chart title still has a numbered prefix: {title!r}",
                )
        finally:
            plt.close("all")

    def test_stage3_title_sits_above_subtitle_without_overlap(self):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9.5, 5.0))
        try:
            ax.bar(["2022", "2023"], [3, 7], color=eda.COLORBLIND_PALETTE[0])
            ax.set_ylim(bottom=0)
            eda.set_insight_title(
                ax,
                "Task Creation Timeline: Volume Builds Over Time",
                "Tasks span 2022-01-01 to 2024-01-01 (731 days; N = 3 dated tasks)",
            )
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            title_text = getattr(ax, "_left_title", None)
            if title_text is None or not title_text.get_text():
                title_text = ax.title
            subtitle_text = next(t for t in ax.texts if t.get_text().startswith("Tasks span"))
            self.assertGreater(
                title_text.get_window_extent(renderer).y0,
                subtitle_text.get_window_extent(renderer).y1,
            )
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
