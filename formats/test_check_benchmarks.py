#!/usr/bin/env python3
"""Regression tests for formats/check_benchmarks.py."""
from __future__ import annotations

from pathlib import Path
import shutil
import sys
import tempfile
import unittest

FORMATS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FORMATS_DIR))

import check_benchmarks as cb  # noqa: E402


def copy_formats_tree(tmp: Path) -> Path:
    dst = tmp / "formats"
    shutil.copytree(FORMATS_DIR, dst, ignore=shutil.ignore_patterns("__pycache__"))
    return dst


class TestCheckBenchmarks(unittest.TestCase):
    def test_real_formats_dir_passes(self) -> None:
        errors = cb.check_all(FORMATS_DIR)
        self.assertEqual(errors, [], "\n".join(errors))

    def test_salient_split_partial_groups_and_aligned_width(self) -> None:
        # Three partial-group widths from Qwen3-0.6B: n_bulk = 960, 1984, 3008 (all 64 mod 128)
        cases = [
            (1024, 64, 960, 8, True, 2.44921875, 2.453125, 2.578125),
            (2048, 64, 1984, 16, True, 2.255859375, 2.2578125, 2.3203125),
            (3072, 64, 3008, 24, True, 2.19140625, 2.1927083333333335, 2.234375),
            # Exactly 128-aligned bulk width: in_dim = 5120 -> n_sal = 128, n_bulk = 4992 = 39 * 128
            (5120, 128, 4992, 39, False, 2.2140625, 2.2140625, 2.2140625),
        ]
        for in_dim, exp_sal, exp_bulk, exp_grp, exp_partial, exp_sim, exp_row, exp_pad in cases:
            info = cb.compute_salient_layer_layout(in_dim)
            self.assertEqual(info["n_sal"], exp_sal)
            self.assertEqual(info["n_bulk"], exp_bulk)
            self.assertEqual(info["n_groups"], exp_grp)
            self.assertEqual(info["partial_group"], exp_partial)
            self.assertAlmostEqual(float(info["sim_cross_row_bpw"]), exp_sim, places=9)
            self.assertAlmostEqual(float(info["row_local_scale_bpw"]), exp_row, places=9)
            self.assertAlmostEqual(float(info["row_local_padded_bpw"]), exp_pad, places=9)
            if not exp_partial:
                self.assertAlmostEqual(float(info["sim_cross_row_bpw"]), float(info["row_local_scale_bpw"]), places=9)
                self.assertAlmostEqual(float(info["row_local_scale_bpw"]), float(info["row_local_padded_bpw"]), places=9)
            else:
                self.assertGreater(float(info["row_local_scale_bpw"]), float(info["sim_cross_row_bpw"]))
                self.assertGreater(float(info["row_local_padded_bpw"]), float(info["row_local_scale_bpw"]))

        agg = cb.compute_salient_model_layout()
        self.assertAlmostEqual(agg["salient_frac_effective"], 0.05, places=9)
        self.assertAlmostEqual(agg["sim_cross_row_bpw"], 2.371875, places=9)
        self.assertAlmostEqual(round(agg["sim_cross_row_bpw"], 4), 2.3719, places=9)
        self.assertAlmostEqual(agg["row_local_scale_bpw"], 2.375, places=9)
        self.assertAlmostEqual(agg["row_local_padded_bpw"], 2.475, places=9)

    def test_swapping_phase3_ppl_pairs_in_table_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fdir = copy_formats_tree(Path(td))
            study_path = fdir / "DEEPSEEK_V41_STUDY.md"
            orig = study_path.read_text(encoding="utf-8")

            # Swap the two non-stock Phase 3 PPL pairs inside the Phase 3 table ONLY
            mutated = orig.replace(
                "| `5.4165 → 6.5423` (`65`) | `+20.78%` |",
                "| `__TMP_PPL__` | `__TMP_DPPL__` |",
                1,
            ).replace(
                "| `5.4088 → 7.7634` (`65`) | `+43.53%` |",
                "| `5.4165 → 6.5423` (`65`) | `+20.78%` |",
                1,
            ).replace(
                "| `__TMP_PPL__` | `__TMP_DPPL__` |",
                "| `5.4088 → 7.7634` (`65`) | `+43.53%` |",
                1,
            )
            self.assertNotEqual(mutated, orig)
            study_path.write_text(mutated, encoding="utf-8")
            errs = cb.check_all(fdir)
            self.assertTrue(errs, "expected swapped Phase 3 table PPL pairs to fail validation")
            self.assertTrue(any("Phase 3[l0_13_sprig150]" in e for e in errs), errs)
            self.assertTrue(any("Phase 3[full40_sprig_mix]" in e for e in errs), errs)

            # Restoring the document passes
            study_path.write_text(orig, encoding="utf-8")
            self.assertEqual(cb.check_all(fdir), [])

    def test_swapping_phase3_ppl_pairs_in_narrative_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fdir = copy_formats_tree(Path(td))
            study_path = fdir / "DEEPSEEK_V41_STUDY.md"
            orig = study_path.read_text(encoding="utf-8")

            # Swap the two non-stock Phase 3 PPL pairs in the narrative ONLY (table untouched)
            mutated = orig.replace(
                "(`5.4165 → 6.5423`, `n = 65`",
                "(`__TMP_NARR__`, `n = 65`",
                1,
            ).replace(
                "(`5.4088 → 7.7634`, `n = 65`",
                "(`5.4165 → 6.5423`, `n = 65`",
                1,
            ).replace(
                "(`__TMP_NARR__`, `n = 65`",
                "(`5.4088 → 7.7634`, `n = 65`",
                1,
            )
            self.assertNotEqual(mutated, orig)
            study_path.write_text(mutated, encoding="utf-8")
            errs = cb.check_all(fdir)
            self.assertTrue(errs, "expected swapped Phase 3 narrative PPL pairs to fail validation")
            self.assertTrue(any("narrative[l0_13_sprig150]" in e for e in errs), errs)
            self.assertTrue(any("narrative[full40_sprig_mix]" in e for e in errs), errs)

    def test_swapping_d0_decode_values_between_arms_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fdir = copy_formats_tree(Path(td))
            study_path = fdir / "DEEPSEEK_V41_STUDY.md"
            orig = study_path.read_text(encoding="utf-8")

            # Swap d=0 decode values between l0_13_sprig150 (27.81) and full40_sprig_mix (28.96)
            mutated = orig.replace(
                "| `27.81` (`36.48 ms/t`) |",
                "| `__TMP_D0__` (`36.48 ms/t`) |",
                1,
            ).replace(
                "| **`28.96`** (`+3.2%`, `34.54 ms/t`) |",
                "| **`27.81`** (`+3.2%`, `34.54 ms/t`) |",
                1,
            ).replace(
                "| `__TMP_D0__` (`36.48 ms/t`) |",
                "| `28.96` (`36.48 ms/t`) |",
                1,
            )
            self.assertNotEqual(mutated, orig)
            study_path.write_text(mutated, encoding="utf-8")
            errs = cb.check_all(fdir)
            self.assertTrue(errs, "expected swapped Phase 3 d=0 decode values to fail validation")
            self.assertTrue(any("d=0 tok/s" in e for e in errs), errs)

            # Also test Phase 2 d=0 swap between sprig125_v2 (28.75) and sprig150_125_v2 (28.42)
            mutated_p2 = orig.replace("`28.75`", "`__TMP_P2__`", 1).replace("`28.42`", "`28.75`", 1).replace("`__TMP_P2__`", "`28.42`", 1)
            self.assertNotEqual(mutated_p2, orig)
            study_path.write_text(mutated_p2, encoding="utf-8")
            errs_p2 = cb.check_all(fdir)
            self.assertTrue(errs_p2, "expected swapped Phase 2 d=0 decode values to fail validation")
            self.assertTrue(any("Phase 2[sprig125_v2]" in e for e in errs_p2), errs_p2)

            study_path.write_text(orig, encoding="utf-8")
            self.assertEqual(cb.check_all(fdir), [])

    def test_removing_required_row_while_retaining_numbers_elsewhere_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fdir = copy_formats_tree(Path(td))
            study_path = fdir / "DEEPSEEK_V41_STUDY.md"
            orig = study_path.read_text(encoding="utf-8")

            lines = orig.splitlines()
            removed_line = None
            kept_lines: list[str] = []
            for line in lines:
                if line.startswith("| **`l0_13_sprig150`**"):
                    removed_line = line
                else:
                    kept_lines.append(line)
            self.assertIsNotNone(removed_line)
            # Retain every number from the removed row elsewhere in the document (as a trailing note)
            kept_lines.append("")
            kept_lines.append(f"<!-- retained numbers: {removed_line} -->")
            study_path.write_text("\n".join(kept_lines) + "\n", encoding="utf-8")

            errs = cb.check_all(fdir)
            self.assertTrue(errs, "expected missing Phase 3 row to fail validation even when numbers remain elsewhere")
            self.assertTrue(any("missing arm row(s): l0_13_sprig150" in e for e in errs), errs)

            study_path.write_text(orig, encoding="utf-8")
            self.assertEqual(cb.check_all(fdir), [])

    def test_duplicate_row_in_phase3_table_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fdir = copy_formats_tree(Path(td))
            study_path = fdir / "DEEPSEEK_V41_STUDY.md"
            orig = study_path.read_text(encoding="utf-8")

            lines = orig.splitlines()
            out_lines: list[str] = []
            for line in lines:
                out_lines.append(line)
                if line.startswith("| **`l0_13_sprig150`**"):
                    out_lines.append(line)
            study_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

            errs = cb.check_all(fdir)
            self.assertTrue(errs, "expected duplicate Phase 3 row to fail validation")
            self.assertTrue(any("duplicate arm row 'l0_13_sprig150'" in e for e in errs), errs)

    def test_swapping_phase3_narrative_d0_decode_speeds_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fdir = copy_formats_tree(Path(td))
            study_path = fdir / "DEEPSEEK_V41_STUDY.md"
            orig = study_path.read_text(encoding="utf-8")

            # Swap ONLY full40_sprig_mix (28.96 tok/s) and stock_0250 (28.06 tok/s) in Phase 3 narrative
            mutated = orig.replace(
                "**`28.96 tok/s` (`34.54 ms/tok`) `d=0` decode** (`+3.2%` faster than `stock_0250` `28.06 tok/s` / `36.01 ms/tok`)",
                "**`28.06 tok/s` (`34.54 ms/tok`) `d=0` decode** (`+3.2%` faster than `stock_0250` `28.96 tok/s` / `36.01 ms/tok`)",
                1,
            )
            self.assertNotEqual(mutated, orig)
            study_path.write_text(mutated, encoding="utf-8")
            errs = cb.check_all(fdir)
            self.assertTrue(errs, "expected swapped Phase 3 narrative d=0 decode speeds to fail validation")

            study_path.write_text(orig, encoding="utf-8")
            self.assertEqual(cb.check_all(fdir), [])

    def test_swapping_phase3_narrative_d5_decode_speeds_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fdir = copy_formats_tree(Path(td))
            study_path = fdir / "DEEPSEEK_V41_STUDY.md"
            orig = study_path.read_text(encoding="utf-8")

            mutated = orig.replace(
                "`d=5` speculative decode measured **`26.15 tok/s`**",
                "`d=5` speculative decode measured **`27.07 tok/s`**",
                1,
            ).replace(
                "vs `stock_0250` `27.07 tok/s`",
                "vs `stock_0250` `26.15 tok/s`",
                1,
            )
            self.assertNotEqual(mutated, orig)
            study_path.write_text(mutated, encoding="utf-8")
            errs = cb.check_all(fdir)
            self.assertTrue(errs, "expected swapped Phase 3 narrative d=5 decode speeds to fail validation")

    def test_changing_phase3_narrative_ms_per_tok_without_changing_table_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fdir = copy_formats_tree(Path(td))
            study_path = fdir / "DEEPSEEK_V41_STUDY.md"
            orig = study_path.read_text(encoding="utf-8")

            for old, new in (("34.54 ms/tok", "35.54 ms/tok"), ("36.01 ms/tok", "35.01 ms/tok")):
                mutated = orig.replace(old, new, 1)
                self.assertNotEqual(mutated, orig)
                study_path.write_text(mutated, encoding="utf-8")
                errs = cb.check_all(fdir)
                self.assertTrue(errs, f"expected narrative ms/tok mutation {old!r} -> {new!r} to fail validation")

    def test_changing_phase3_narrative_percentage_sign_or_magnitude_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fdir = copy_formats_tree(Path(td))
            study_path = fdir / "DEEPSEEK_V41_STUDY.md"
            orig = study_path.read_text(encoding="utf-8")

            for old, new in (
                ("(`+3.2%` faster than `stock_0250`", "(`-3.2%` faster than `stock_0250`"),
                ("(`+3.2%` faster than `stock_0250`", "(`+4.9%` faster than `stock_0250`"),
                ("(`-3.4%` vs `stock_0250`", "(`+3.4%` vs `stock_0250`"),
                ("(`-3.4%` vs `stock_0250`", "(`-5.0%` vs `stock_0250`"),
            ):
                mutated = orig.replace(old, new, 1)
                self.assertNotEqual(mutated, orig)
                study_path.write_text(mutated, encoding="utf-8")
                errs = cb.check_all(fdir)
                self.assertTrue(errs, f"expected percentage mutation {old!r} -> {new!r} to fail validation")

            study_path.write_text(orig, encoding="utf-8")
            self.assertEqual(cb.check_all(fdir), [])

    def test_changing_phase3_narrative_prefill_and_l0_13_perf_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fdir = copy_formats_tree(Path(td))
            study_path = fdir / "DEEPSEEK_V41_STUDY.md"
            orig = study_path.read_text(encoding="utf-8")

            mutated_pf = orig.replace(
                "1K prefill measured **`611.0 tok/s`** (`vs 684.7 tok/s` stock)",
                "1K prefill measured **`684.7 tok/s`** (`vs 611.0 tok/s` stock)",
                1,
            )
            self.assertNotEqual(mutated_pf, orig)
            study_path.write_text(mutated_pf, encoding="utf-8")
            self.assertTrue(cb.check_all(fdir), "expected swapped Phase 3 narrative prefill to fail validation")

            mutated_l0 = orig.replace("beating stock `d=5` at `27.84 tok/s`", "beating stock `d=5` at `27.07 tok/s`", 1)
            self.assertNotEqual(mutated_l0, orig)
            study_path.write_text(mutated_l0, encoding="utf-8")
            self.assertTrue(cb.check_all(fdir), "expected wrong l0_13_sprig150 narrative d=5 tok/s to fail validation")

    def test_leftover_conflict_marker_fails(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fdir = copy_formats_tree(Path(td))
            bench_path = fdir / "BENCHMARKS.md"
            orig = bench_path.read_text(encoding="utf-8")
            bench_path.write_text(orig + "\n>>>>>>> deadbee (conflict)\n", encoding="utf-8")
            errs = cb.check_all(fdir)
            self.assertTrue(
                any("conflict marker" in e.lower() for e in errs),
                f"expected conflict marker error, got {errs}",
            )


if __name__ == "__main__":
    unittest.main()
