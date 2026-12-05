"""Unit tests for Colab notebook sync, watcher, and rclone CLI."""

import base64
import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from notebooks.nb_sync import (
    notebook_to_py,
    py_to_notebook,
    render_outputs_md,
    sync_notebook_pair,
    watch_directory,
)


def _sample_notebook() -> dict:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"provenance": [], "name": "demo.ipynb"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
        },
        "cells": [
            {
                "id": "md-1",
                "cell_type": "markdown",
                "metadata": {"id": "md-1"},
                "source": ["# Title\n", "\n", "Body"],
            },
            {
                "id": "code-1",
                "cell_type": "code",
                "metadata": {"id": "code-1", "cellView": "form"},
                "execution_count": 3,
                "outputs": [
                    {"output_type": "stream", "name": "stdout", "text": ["untouched ok\n"]}
                ],
                "source": ["x = 1  # @param {type:'integer'}\n", "print(x)"],
            },
            {
                "id": "code-2",
                "cell_type": "code",
                "metadata": {"id": "code-2"},
                "execution_count": 4,
                "outputs": [
                    {"output_type": "execute_result", "execution_count": 4, "data": {"text/plain": ["2"]}, "metadata": {}}
                ],
                "source": ["y = x + 1\n", "y"],
            },
        ],
    }


class TestNotebookCodec(unittest.TestCase):
    def test_roundtrip_preserves_metadata_outputs_and_markdown_headings(self) -> None:
        orig_nb = _sample_notebook()
        py_text = notebook_to_py(orig_nb)
        edited_py = py_text.replace("y = x + 1", "y = x + 10")

        updated = py_to_notebook(edited_py, base_nb=copy.deepcopy(orig_nb))

        self.assertEqual(updated["metadata"]["colab"], orig_nb["metadata"]["colab"])
        self.assertEqual("".join(updated["cells"][0]["source"]), "# Title\n\nBody")

        untouched = updated["cells"][1]
        self.assertEqual(untouched["id"], "code-1")
        self.assertEqual(untouched["execution_count"], 3)
        self.assertEqual(untouched["outputs"], orig_nb["cells"][1]["outputs"])
        self.assertEqual(untouched["metadata"], orig_nb["cells"][1]["metadata"])

        edited = updated["cells"][2]
        self.assertEqual(edited["id"], "code-2")
        self.assertEqual(edited["metadata"], orig_nb["cells"][2]["metadata"])
        self.assertEqual("".join(edited["source"]), "y = x + 10\ny")
        self.assertEqual(edited["outputs"], [])
        self.assertIsNone(edited["execution_count"])

    def test_add_delete_reorder_cells_in_py(self) -> None:
        orig_nb = _sample_notebook()
        py_text = (
            "# %% [code id=code-2]\n"
            "y = x + 1\n"
            "y\n\n"
            "# %%\n"
            "z = 99\n\n"
            "# %% [code id=code-1]\n"
            "x = 1  # @param {type:'integer'}\n"
            "print(x)\n"
        )

        updated = py_to_notebook(py_text, base_nb=copy.deepcopy(orig_nb))

        self.assertEqual(len(updated["cells"]), 3)
        self.assertEqual(updated["cells"][0]["id"], "code-2")
        self.assertEqual(updated["cells"][0]["outputs"], orig_nb["cells"][2]["outputs"])
        self.assertEqual(updated["cells"][1]["cell_type"], "code")
        self.assertTrue(updated["cells"][1]["id"])
        self.assertNotIn(updated["cells"][1]["id"], {"code-1", "code-2", "md-1"})
        self.assertEqual("".join(updated["cells"][1]["source"]), "z = 99")
        self.assertEqual(updated["cells"][2]["id"], "code-1")
        self.assertEqual(updated["cells"][2]["outputs"], orig_nb["cells"][1]["outputs"])

    def test_render_outputs_md_strips_ansi_truncates_and_extracts_png(self) -> None:
        png_bytes = b"\x89PNG\r\n\x1a\nfakepng"
        png_b64 = base64.b64encode(png_bytes).decode("ascii")
        long_lines = [f"line {i}\n" for i in range(200)]
        nb = {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {},
            "cells": [
                {
                    "id": "c0",
                    "cell_type": "code",
                    "metadata": {},
                    "execution_count": 1,
                    "source": ["print('hi')"],
                    "outputs": [
                        {"output_type": "stream", "name": "stdout", "text": long_lines},
                        {
                            "output_type": "error",
                            "ename": "ValueError",
                            "evalue": "bad",
                            "traceback": ["\x1b[31mValueError: bad\x1b[0m\n"],
                        },
                        {
                            "output_type": "display_data",
                            "data": {"image/png": png_b64, "text/plain": ["<Figure>"]},
                            "metadata": {},
                        },
                    ],
                }
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            assets_dir = Path(tmp) / "demo_assets"
            assets_dir.mkdir()
            stale = assets_dir / "stale.png"
            stale.write_bytes(b"old")

            md = render_outputs_md(nb, assets_dir=assets_dir, assets_rel_dir="demo_assets")

            self.assertNotIn("\x1b", md)
            self.assertIn("ValueError: bad", md)
            self.assertIn("truncated", md.lower())
            self.assertFalse(stale.exists())

            extracted = assets_dir / "cell_0_2.png"
            self.assertTrue(extracted.exists())
            self.assertEqual(extracted.read_bytes(), png_bytes)
            self.assertIn("demo_assets/cell_0_2.png", md)


class TestLocalWatcherSync(unittest.TestCase):
    def _write_sample(self, directory: Path, stem: str = "demo", nb: dict | None = None) -> Path:
        path = directory / f"{stem}.ipynb"
        path.write_text(json.dumps(nb or _sample_notebook(), indent=2), encoding="utf-8")
        return path

    def test_initial_ipynb_creates_py_and_outputs_and_no_echo_on_second_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ipynb_path = self._write_sample(root)
            state_path = root / ".nb_sync_state.json"

            first = sync_notebook_pair(ipynb_path, state_path)
            self.assertEqual(first, "ipynb_to_py")
            self.assertTrue((root / "demo.py").exists())
            self.assertTrue((root / "demo.outputs.md").exists())

            second = sync_notebook_pair(ipynb_path, state_path)
            self.assertEqual(second, "unchanged")

    def test_py_edit_patches_ipynb_without_echo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ipynb_path = self._write_sample(root)
            state_path = root / ".nb_sync_state.json"
            sync_notebook_pair(ipynb_path, state_path)

            py_path = root / "demo.py"
            py_path.write_text(
                py_path.read_text(encoding="utf-8").replace("y = x + 1", "y = x + 42"),
                encoding="utf-8",
            )

            res = sync_notebook_pair(ipynb_path, state_path)
            self.assertEqual(res, "py_to_ipynb")
            patched = json.loads(ipynb_path.read_text(encoding="utf-8"))
            self.assertEqual("".join(patched["cells"][2]["source"]), "y = x + 42\ny")
            self.assertEqual(patched["cells"][1]["outputs"], _sample_notebook()["cells"][1]["outputs"])

            again = sync_notebook_pair(ipynb_path, state_path)
            self.assertEqual(again, "unchanged")

    def test_updated_ipynb_regenerates_py_and_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ipynb_path = self._write_sample(root)
            state_path = root / ".nb_sync_state.json"
            sync_notebook_pair(ipynb_path, state_path)

            nb = json.loads(ipynb_path.read_text(encoding="utf-8"))
            nb["cells"][2]["source"] = ["y = x + 777\n", "y"]
            nb["cells"][2]["outputs"] = [
                {"output_type": "stream", "name": "stdout", "text": ["fresh colab output\n"]}
            ]
            ipynb_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")

            res = sync_notebook_pair(ipynb_path, state_path)
            self.assertEqual(res, "ipynb_to_py")
            self.assertIn("y = x + 777", (root / "demo.py").read_text(encoding="utf-8"))
            self.assertIn("fresh colab output", (root / "demo.outputs.md").read_text(encoding="utf-8"))

    def test_simultaneous_change_returns_conflict_without_clobbering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ipynb_path = self._write_sample(root)
            state_path = root / ".nb_sync_state.json"
            sync_notebook_pair(ipynb_path, state_path)

            nb = json.loads(ipynb_path.read_text(encoding="utf-8"))
            nb["cells"][2]["source"] = ["y = 'from_colab'"]
            ipynb_bytes = json.dumps(nb, indent=2).encode("utf-8")
            ipynb_path.write_bytes(ipynb_bytes)

            py_path = root / "demo.py"
            py_bytes = py_path.read_text(encoding="utf-8").replace("y = x + 1", "y = 'from_local'").encode("utf-8")
            py_path.write_bytes(py_bytes)

            res = sync_notebook_pair(ipynb_path, state_path)
            self.assertEqual(res, "conflict")
            self.assertEqual(ipynb_path.read_bytes(), ipynb_bytes)
            self.assertEqual(py_path.read_bytes(), py_bytes)

    def test_watch_directory_once_processes_all_ipynb_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_sample(root, stem="alpha")
            self._write_sample(root, stem="beta")

            counts = watch_directory(root, once=True)

            self.assertEqual(counts.get("ipynb_to_py"), 2)
            self.assertTrue((root / "alpha.py").exists())
            self.assertTrue((root / "alpha.outputs.md").exists())
            self.assertTrue((root / "beta.py").exists())
            self.assertTrue((root / "beta.outputs.md").exists())


if __name__ == "__main__":
    unittest.main()
