#!/usr/bin/env python3
"""Unit tests for tools/sync-kernels.py."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
SYNC_SCRIPT = REPO_ROOT / "tools" / "sync-kernels.py"


def run_sync(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SYNC_SCRIPT), *args],
        capture_output=True,
        text=True,
    )


def make_fixture(tmp: Path) -> Path:
    root = tmp / "repo"
    (root / "kernels" / "motif").mkdir(parents=True)
    (root / "kernels" / "linear").mkdir(parents=True)
    (root / "kernels" / "motif" / "rmsnorm.loom").write_text("// rmsnorm v1\n", encoding="utf-8")
    (root / "kernels" / "motif" / "rotary.loom").write_text("// rotary v1\n", encoding="utf-8")
    (root / "kernels" / "linear" / "bf16.loom").write_text("// bf16 apache v1\n", encoding="utf-8")
    (root / "kernels" / "MIT-LICENSE").write_text("MIT License\n", encoding="utf-8")

    registry = {
        "schema": 1,
        "loom_version": "0.3.0",
        "modules": {
            "motif/rmsnorm": {
                "family": "norm_rope",
                "status": "ready",
                "source": "kernels/motif/rmsnorm.loom",
                "dest": "motif/rmsnorm.loom",
                "license": "MIT",
                "license_file": "kernels/MIT-LICENSE",
                "license_dest": "MIT-LICENSE",
                "targets": ["device"],
                "requires": [],
                "templates": ["@normalization.rms_row_f32"],
                "summary": "RMSNorm",
            },
            "motif/rotary": {
                "family": "norm_rope",
                "status": "ready",
                "source": "kernels/motif/rotary.loom",
                "dest": "motif/rotary.loom",
                "license": "MIT",
                "license_file": "kernels/MIT-LICENSE",
                "license_dest": "MIT-LICENSE",
                "targets": ["device"],
                "requires": ["motif/rmsnorm"],
                "templates": ["@attention.half_rotary_bf16"],
                "summary": "Rotary",
            },
            "linear/bf16": {
                "family": "linear",
                "status": "ready",
                "source": "kernels/linear/bf16.loom",
                "dest": "motif/bf16.loom",
                "license": "Apache-2.0",
                "targets": ["gfx11-generic:wave32"],
                "requires": [],
                "templates": ["@linear.bf16"],
                "summary": "BF16 linear",
            },
        },
    }
    (root / "kernels" / "registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")

    prog = root / "programs" / "tester" / "demo"
    (prog / "program").mkdir(parents=True)
    (prog / "program" / "llm.loom").write_text("// program llm\n", encoding="utf-8")
    card = {
        "schema_version": 1,
        "model": {"id": "tester/demo", "name": "Demo"},
        "programs": {"source": {"inputs": ["program/service.loom"], "libraries": ["program/llm.loom"]}},
        "presets": {"chat": {"execution": {"rows": 2, "max_sessions": 2}}},
    }
    (prog / "model.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    prov = {
        "schema": 1,
        "program": "tester/demo",
        "authors": [{"github": "tester"}],
        "license": "Apache-2.0",
        "derived_from": [],
        "weights": [],
        "third_party_files": [
            {"path": "MIT-LICENSE", "source": "https://example.org/LICENSE", "license": "MIT"},
            {"path": "motif/rmsnorm.loom", "source": "https://example.org/rmsnorm.loom", "license": "MIT"},
            {"path": "motif/rotary.loom", "source": "https://example.org/rotary.loom", "license": "MIT"},
        ],
        "loom_version": "0.3.0",
        "tested_with": "test",
    }
    (prog / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    return root


def snapshot_tree(root: Path) -> dict[str, bytes]:
    snap: dict[str, bytes] = {}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        if path.is_symlink():
            snap[rel] = b"SYMLINK:" + str(path.readlink()).encode("utf-8")
        elif path.is_dir():
            snap[rel] = b"DIR"
        elif path.is_file():
            snap[rel] = path.read_bytes()
    return snap


class TestSyncKernels(unittest.TestCase):
    def test_real_repo_passes_check_and_list(self) -> None:
        res = run_sync("--check", str(REPO_ROOT))
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        lst = run_sync("--list", str(REPO_ROOT))
        self.assertEqual(lst.returncode, 0, lst.stderr)
        self.assertIn("motif/linear_tiled", lst.stdout)

    def test_init_resolves_dependencies_and_registers_libraries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            res = run_sync("--init", "tester/demo", "motif/rotary", "linear/bf16", "--root", str(root))
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)

            prog = root / "programs" / "tester" / "demo"
            manifest = json.loads((prog / "kernels.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["modules"], ["motif/rmsnorm", "motif/rotary", "linear/bf16"])
            self.assertTrue((prog / "motif" / "rmsnorm.loom").is_file())
            self.assertTrue((prog / "motif" / "rotary.loom").is_file())
            self.assertTrue((prog / "motif" / "bf16.loom").is_file())
            self.assertTrue((prog / "MIT-LICENSE").is_file())

            card = json.loads((prog / "model.json").read_text(encoding="utf-8"))
            libs = card["programs"]["source"]["libraries"]
            self.assertIn("motif/rmsnorm.loom", libs)
            self.assertIn("motif/rotary.loom", libs)
            self.assertIn("motif/bf16.loom", libs)
            self.assertIn("program/llm.loom", libs)

            chk = run_sync("--check", str(root))
            self.assertEqual(chk.returncode, 0, chk.stderr + chk.stdout)

    def test_drift_detection_and_resync(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            run_sync("--init", "tester/demo", "linear/bf16", "--root", str(root))
            prog_file = root / "programs" / "tester" / "demo" / "motif" / "bf16.loom"
            prog_file.write_text("// tampered\n", encoding="utf-8")

            bad = run_sync("--check", str(root))
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("out of sync", bad.stderr)

            fix = run_sync("--sync", "--root", str(root))
            self.assertEqual(fix.returncode, 0, fix.stderr + fix.stdout)
            self.assertEqual(prog_file.read_text(encoding="utf-8"), "// bf16 apache v1\n")

    def test_missing_dependency_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            run_sync("--init", "tester/demo", "motif/rotary", "--root", str(root))
            manifest_path = root / "programs" / "tester" / "demo" / "kernels.json"
            manifest_path.write_text(json.dumps({"schema": 1, "modules": ["motif/rotary"]}), encoding="utf-8")
            bad = run_sync("--check", str(root))
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("requires 'motif/rmsnorm'", bad.stderr)

    def test_path_traversal_and_symlink_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            run_sync("--init", "tester/demo", "linear/bf16", "--root", str(root))
            prog = root / "programs" / "tester" / "demo"

            # Path traversal in kernels.json
            (prog / "kernels.json").write_text(
                json.dumps({"schema": 1, "modules": [{"id": "linear/bf16", "dest": "../escape.loom"}]}),
                encoding="utf-8",
            )
            bad_path = run_sync("--check", str(root))
            self.assertNotEqual(bad_path.returncode, 0)
            self.assertIn("unsafe dest", bad_path.stderr)

            # Symlink instead of vendored copy
            (prog / "kernels.json").write_text(
                json.dumps({"schema": 1, "modules": ["linear/bf16"]}), encoding="utf-8"
            )
            dst = prog / "motif" / "bf16.loom"
            dst.unlink()
            dst.symlink_to(root / "kernels" / "linear" / "bf16.loom")
            bad_link = run_sync("--check", str(root))
            self.assertNotEqual(bad_link.returncode, 0)
            self.assertIn("not a symlink", bad_link.stderr)

    def test_missing_third_party_attribution_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            prog = root / "programs" / "tester" / "demo"
            prov = json.loads((prog / "provenance.json").read_text(encoding="utf-8"))
            prov["third_party_files"] = []
            (prog / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")

            run_sync("--init", "tester/demo", "motif/rmsnorm", "--root", str(root))
            bad = run_sync("--check", str(root))
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("third_party_files must list", bad.stderr)

    def test_presets_listing_and_init_with_preset(self) -> None:
        listed = run_sync("--presets", str(REPO_ROOT))
        self.assertEqual(listed.returncode, 0, listed.stderr)
        for name in ("dense-gguf", "mla-moe-engram", "hybrid-gdn-moe", "dit-media"):
            self.assertIn(name, listed.stdout)
        # Validate every preset references only real registered modules
        reg = json.loads((REPO_ROOT / "kernels" / "registry.json").read_text(encoding="utf-8"))
        for pname, pdata in reg.get("presets", {}).items():
            for mid in pdata["modules"]:
                self.assertIn(mid, reg["modules"], f"preset {pname} references unknown module {mid}")

    def test_init_preserves_existing_subscriptions_and_program_key(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            prog = root / "programs" / "tester" / "demo"
            # Switch card to custom program_key 'custom'
            card = json.loads((prog / "model.json").read_text(encoding="utf-8"))
            card["programs"]["custom"] = card["programs"].pop("source")
            (prog / "model.json").write_text(json.dumps(card, indent=2), encoding="utf-8")

            r1 = run_sync("--init", "tester/demo", "linear/bf16", "--program-key", "custom", "--root", str(root))
            self.assertEqual(r1.returncode, 0, r1.stderr + r1.stdout)

            # Second --init adds motif/rotary without dropping linear/bf16 or resetting program_key
            r2 = run_sync("--init", "tester/demo", "motif/rotary", "--root", str(root))
            self.assertEqual(r2.returncode, 0, r2.stderr + r2.stdout)

            manifest = json.loads((prog / "kernels.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["program_key"], "custom")
            self.assertEqual(manifest["modules"], ["linear/bf16", "motif/rmsnorm", "motif/rotary"])

            chk = run_sync("--check", str(root))
            self.assertEqual(chk.returncode, 0, chk.stderr + chk.stdout)

    def test_sync_removes_stale_library_registrations_on_dest_change(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            prog = root / "programs" / "tester" / "demo"
            r1 = run_sync("--init", "tester/demo", "linear/bf16", "--root", str(root))
            self.assertEqual(r1.returncode, 0, r1.stderr + r1.stdout)
            self.assertTrue((prog / "motif" / "bf16.loom").is_file())

            # Change destination in registry.json AND update source content simultaneously
            reg_path = root / "kernels" / "registry.json"
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
            reg["modules"]["linear/bf16"]["dest"] = "motif/bf16_v2.loom"
            reg_path.write_text(json.dumps(reg, indent=2), encoding="utf-8")
            (root / "kernels" / "linear" / "bf16.loom").write_text("// bf16 apache v2\n", encoding="utf-8")

            r2 = run_sync("--sync", "tester/demo", "--root", str(root))
            self.assertEqual(r2.returncode, 0, r2.stderr + r2.stdout)

            card = json.loads((prog / "model.json").read_text(encoding="utf-8"))
            libs = card["programs"]["source"]["libraries"]
            self.assertIn("motif/bf16_v2.loom", libs)
            self.assertNotIn("motif/bf16.loom", libs)
            self.assertIn("program/llm.loom", libs)
            self.assertTrue((prog / "motif" / "bf16_v2.loom").is_file())
            self.assertFalse((prog / "motif" / "bf16.loom").exists())

            chk = run_sync("--check", str(root))
            self.assertEqual(chk.returncode, 0, chk.stderr + chk.stdout)

    def test_init_preserves_unmanaged_library_matching_registry_dest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            prog = root / "programs" / "tester" / "demo"
            custom_path = prog / "motif" / "rmsnorm.loom"
            custom_path.parent.mkdir(parents=True, exist_ok=True)
            custom_content = "// custom unmanaged rmsnorm implementation\n"
            custom_path.write_text(custom_content, encoding="utf-8")

            card_path = prog / "model.json"
            card = json.loads(card_path.read_text(encoding="utf-8"))
            card["programs"]["source"]["libraries"].append("motif/rmsnorm.loom")
            card_path.write_text(json.dumps(card, indent=2), encoding="utf-8")

            res = run_sync("--init", "tester/demo", "linear/bf16", "--root", str(root))
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)

            # Custom unmanaged file and its model.json registration must survive intact
            self.assertTrue(custom_path.is_file(), "unmanaged motif/rmsnorm.loom was deleted")
            self.assertEqual(custom_path.read_text(encoding="utf-8"), custom_content)
            card_after = json.loads(card_path.read_text(encoding="utf-8"))
            libs = card_after["programs"]["source"]["libraries"]
            self.assertIn("motif/rmsnorm.loom", libs)
            self.assertIn("motif/bf16.loom", libs)
            self.assertIn("program/llm.loom", libs)

            # Re-running --sync must also keep unmanaged files and registrations intact
            res2 = run_sync("--sync", "tester/demo", "--root", str(root))
            self.assertEqual(res2.returncode, 0, res2.stderr + res2.stdout)
            self.assertEqual(custom_path.read_text(encoding="utf-8"), custom_content)
            libs2 = json.loads(card_path.read_text(encoding="utf-8"))["programs"]["source"]["libraries"]
            self.assertIn("motif/rmsnorm.loom", libs2)

            chk = run_sync("--check", str(root))
            self.assertEqual(chk.returncode, 0, chk.stderr + chk.stdout)

    def test_sync_rejects_expanded_destination_collision_without_writes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            prog = root / "programs" / "tester" / "demo"
            manifest = {
                "schema": 1,
                "program_key": "source",
                "modules": [
                    {"id": "motif/rotary", "dest": "motif/rmsnorm.loom"},
                ],
            }
            (prog / "kernels.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

            before = snapshot_tree(root)
            res = run_sync("--sync", "tester/demo", "--root", str(root))
            self.assertNotEqual(res.returncode, 0, "expected destination collision to fail")
            self.assertIn("collision", res.stderr.lower())
            self.assertEqual(
                snapshot_tree(root),
                before,
                "failed --sync modified the fixture on disk",
            )

    def test_init_rejects_expanded_destination_collision_without_writes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            prog = root / "programs" / "tester" / "demo"
            manifest = {
                "schema": 1,
                "program_key": "source",
                "modules": [
                    {"id": "linear/bf16", "dest": "motif/rmsnorm.loom"},
                ],
            }
            (prog / "kernels.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            r1 = run_sync("--sync", "tester/demo", "--root", str(root))
            self.assertEqual(r1.returncode, 0, r1.stderr + r1.stdout)

            before = snapshot_tree(root)
            r2 = run_sync("--init", "tester/demo", "motif/rotary", "--root", str(root))
            self.assertNotEqual(r2.returncode, 0, "expected --init destination collision to fail")
            self.assertIn("collision", r2.stderr.lower())
            self.assertEqual(
                snapshot_tree(root),
                before,
                "failed --init modified the fixture on disk",
            )

    def test_sync_rejects_non_loom_and_malformed_synced_libraries_without_deletions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            prog = root / "programs" / "tester" / "demo"
            r1 = run_sync("--init", "tester/demo", "linear/bf16", "--root", str(root))
            self.assertEqual(r1.returncode, 0, r1.stderr + r1.stdout)

            manifest_path = prog / "kernels.json"
            for bad_entry in ("provenance.json", "model.json", "../escape.loom", "motif/./bf16.loom", "motif//bf16.loom", 123):
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest["synced_libraries"] = ["motif/bf16.loom", bad_entry]
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

                before = snapshot_tree(root)
                res_sync = run_sync("--sync", "tester/demo", "--root", str(root))
                self.assertNotEqual(res_sync.returncode, 0, f"expected --sync to reject synced_libraries entry {bad_entry!r}")
                self.assertTrue((prog / "provenance.json").is_file(), "provenance.json was deleted")
                self.assertEqual(snapshot_tree(root), before, f"failed --sync mutated fixture for {bad_entry!r}")

                res_chk = run_sync("--check", str(root))
                self.assertNotEqual(res_chk.returncode, 0, f"expected --check to reject synced_libraries entry {bad_entry!r}")

                res_init = run_sync("--init", "tester/demo", "motif/rmsnorm", "--root", str(root))
                self.assertNotEqual(res_init.returncode, 0, f"expected --init to reject synced_libraries entry {bad_entry!r}")
                self.assertEqual(snapshot_tree(root), before, f"failed --init mutated fixture for {bad_entry!r}")

    def test_sync_rejects_noncanonical_dest_spellings_without_deleting_file(self) -> None:
        for bad_dest in ("motif/./bf16.loom", "motif//bf16.loom", "./motif/bf16.loom", "motif/bf16.loom/"):
            with tempfile.TemporaryDirectory() as td:
                root = make_fixture(Path(td))
                prog = root / "programs" / "tester" / "demo"
                r1 = run_sync("--init", "tester/demo", "linear/bf16", "--root", str(root))
                self.assertEqual(r1.returncode, 0, r1.stderr + r1.stdout)

                manifest_path = prog / "kernels.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest["modules"] = [{"id": "linear/bf16", "dest": bad_dest}]
                manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

                before = snapshot_tree(root)
                res_sync = run_sync("--sync", "tester/demo", "--root", str(root))
                self.assertNotEqual(res_sync.returncode, 0, f"expected --sync to reject noncanonical dest {bad_dest!r}")
                self.assertTrue((prog / "motif" / "bf16.loom").is_file(), f"motif/bf16.loom deleted for {bad_dest!r}")
                self.assertEqual(snapshot_tree(root), before, f"failed --sync mutated fixture for {bad_dest!r}")

                res_chk = run_sync("--check", str(root))
                self.assertNotEqual(res_chk.returncode, 0, f"expected --check to reject noncanonical dest {bad_dest!r}")

                res_init = run_sync("--init", "tester/demo", "motif/rmsnorm", "--root", str(root))
                self.assertNotEqual(res_init.returncode, 0, f"expected --init to reject noncanonical dest {bad_dest!r}")
                self.assertEqual(snapshot_tree(root), before, f"failed --init mutated fixture for {bad_dest!r}")

    def test_sync_rejects_noncanonical_expanded_collision_without_writes(self) -> None:
        for bad_dest in ("motif/./rmsnorm.loom", "motif//rmsnorm.loom"):
            with tempfile.TemporaryDirectory() as td:
                root = make_fixture(Path(td))
                prog = root / "programs" / "tester" / "demo"
                manifest = {
                    "schema": 1,
                    "program_key": "source",
                    "modules": [{"id": "motif/rotary", "dest": bad_dest}],
                }
                (prog / "kernels.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

                before = snapshot_tree(root)
                res_sync = run_sync("--sync", "tester/demo", "--root", str(root))
                self.assertNotEqual(res_sync.returncode, 0, f"expected --sync to reject {bad_dest!r}")
                self.assertEqual(snapshot_tree(root), before, f"failed --sync mutated fixture for {bad_dest!r}")

                res_chk = run_sync("--check", str(root))
                self.assertNotEqual(res_chk.returncode, 0, f"expected --check to reject {bad_dest!r}")

    def test_sync_and_check_reject_noncanonical_model_json_library_without_writes(self) -> None:
        for bad_lib in ("motif/./bf16.loom", "motif//bf16.loom"):
            with tempfile.TemporaryDirectory() as td:
                root = make_fixture(Path(td))
                prog = root / "programs" / "tester" / "demo"
                r1 = run_sync("--init", "tester/demo", "linear/bf16", "--root", str(root))
                self.assertEqual(r1.returncode, 0, r1.stderr + r1.stdout)

                card_path = prog / "model.json"
                card = json.loads(card_path.read_text(encoding="utf-8"))
                card["programs"]["source"]["libraries"] = [
                    bad_lib if lib == "motif/bf16.loom" else lib
                    for lib in card["programs"]["source"]["libraries"]
                ]
                card_path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")

                before = snapshot_tree(root)
                res_sync = run_sync("--sync", "tester/demo", "--root", str(root))
                self.assertNotEqual(res_sync.returncode, 0, f"expected --sync to reject model.json lib {bad_lib!r}")
                self.assertEqual(snapshot_tree(root), before, f"failed --sync mutated fixture for {bad_lib!r}")

                res_chk = run_sync("--check", str(root))
                self.assertNotEqual(res_chk.returncode, 0, f"expected --check to reject model.json lib {bad_lib!r}")

    def test_multi_program_sync_failure_leaves_all_programs_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            good = root / "programs" / "tester" / "good"
            (good / "program").mkdir(parents=True)
            (good / "program" / "llm.loom").write_text("// good llm\n", encoding="utf-8")
            (good / "model.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "model": {"id": "tester/good", "name": "Good"},
                        "programs": {"source": {"inputs": ["program/service.loom"], "libraries": ["program/llm.loom"]}},
                        "presets": {"chat": {"execution": {"rows": 2, "max_sessions": 2}}},
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            (good / "provenance.json").write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "program": "tester/good",
                        "authors": [{"github": "tester"}],
                        "license": "Apache-2.0",
                        "derived_from": [],
                        "weights": [],
                        "third_party_files": [],
                        "loom_version": "0.3.0",
                        "tested_with": "test",
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            self.assertEqual(run_sync("--init", "tester/good", "linear/bf16", "--root", str(root)).returncode, 0)
            self.assertEqual(run_sync("--init", "tester/demo", "linear/bf16", "--root", str(root)).returncode, 0)

            # Introduce drift in tester/good and an invalid synced_libraries entry in tester/demo
            (good / "motif" / "bf16.loom").write_text("// drifted\n", encoding="utf-8")
            bad_manifest = root / "programs" / "tester" / "demo" / "kernels.json"
            mdata = json.loads(bad_manifest.read_text(encoding="utf-8"))
            mdata["synced_libraries"].append("provenance.json")
            bad_manifest.write_text(json.dumps(mdata, indent=2) + "\n", encoding="utf-8")

            before = snapshot_tree(root)
            res = run_sync("--sync", "--root", str(root))
            self.assertNotEqual(res.returncode, 0)
            self.assertEqual(
                snapshot_tree(root),
                before,
                "failed multi-program --sync modified another program",
            )

    def test_sync_rejects_explicit_dest_colliding_with_string_program_input(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            prog = root / "programs" / "tester" / "demo"
            service_path = prog / "program" / "service.loom"
            service_path.write_text("// custom original service entrypoint\n", encoding="utf-8")

            manifest = {
                "schema": 1,
                "program_key": "source",
                "modules": [{"id": "linear/bf16", "dest": "program/service.loom"}],
            }
            (prog / "kernels.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

            before = snapshot_tree(root)
            res_sync = run_sync("--sync", "tester/demo", "--root", str(root))
            self.assertNotEqual(res_sync.returncode, 0, "expected --sync to reject dest overwriting program input")
            self.assertEqual(snapshot_tree(root), before, "failed --sync overwrote program/service.loom or mutated fixture")

            res_chk = run_sync("--check", str(root))
            self.assertNotEqual(res_chk.returncode, 0, "expected --check to reject dest colliding with program input")

            res_init = run_sync("--init", "tester/demo", "motif/rmsnorm", "--root", str(root))
            self.assertNotEqual(res_init.returncode, 0, "expected --init to reject existing dest colliding with program input")
            self.assertEqual(snapshot_tree(root), before, "failed --init mutated fixture")

    def test_sync_rejects_dest_and_stale_cleanup_targeting_structured_input_and_data(self) -> None:
        for target_path in ("program/service.loom", "program/weights.loom"):
            with tempfile.TemporaryDirectory() as td:
                root = make_fixture(Path(td))
                prog = root / "programs" / "tester" / "demo"
                (prog / "program" / "service.loom").write_text("// original structured service\n", encoding="utf-8")
                (prog / "program" / "weights.loom").write_text("// original weights declaration\n", encoding="utf-8")

                card_path = prog / "model.json"
                card = json.loads(card_path.read_text(encoding="utf-8"))
                card["programs"]["source"]["inputs"] = [
                    {"path": "program/service.loom", "data": ["program/weights.loom"]}
                ]
                card_path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")

                # Case A: explicit destination collides with structured input or its data dependency
                manifest_dest = {
                    "schema": 1,
                    "program_key": "source",
                    "modules": [{"id": "linear/bf16", "dest": target_path}],
                }
                (prog / "kernels.json").write_text(json.dumps(manifest_dest, indent=2) + "\n", encoding="utf-8")
                before_dest = snapshot_tree(root)
                res_dest = run_sync("--sync", "tester/demo", "--root", str(root))
                self.assertNotEqual(res_dest.returncode, 0, f"expected --sync to reject dest {target_path!r}")
                self.assertEqual(snapshot_tree(root), before_dest, f"failed --sync mutated fixture for dest {target_path!r}")
                self.assertNotEqual(run_sync("--check", str(root)).returncode, 0)

                # Case B: stale cleanup via synced_libraries targets structured input or its data dependency
                manifest_stale = {
                    "schema": 1,
                    "program_key": "source",
                    "modules": ["linear/bf16"],
                    "synced_libraries": [target_path],
                }
                (prog / "kernels.json").write_text(json.dumps(manifest_stale, indent=2) + "\n", encoding="utf-8")
                before_stale = snapshot_tree(root)
                res_stale = run_sync("--sync", "tester/demo", "--root", str(root))
                self.assertNotEqual(res_stale.returncode, 0, f"expected --sync to reject synced_libraries {target_path!r}")
                self.assertTrue((prog / target_path).is_file(), f"protected file {target_path!r} was deleted")
                self.assertEqual(snapshot_tree(root), before_stale, f"failed --sync mutated fixture for stale {target_path!r}")
                self.assertNotEqual(run_sync("--check", str(root)).returncode, 0)

                res_init = run_sync("--init", "tester/demo", "motif/rmsnorm", "--root", str(root))
                self.assertNotEqual(res_init.returncode, 0, f"expected --init to reject synced_libraries {target_path!r}")
                self.assertEqual(snapshot_tree(root), before_stale, f"failed --init mutated fixture for {target_path!r}")

    def test_sync_and_init_reject_expanded_dependency_colliding_with_protected_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            prog = root / "programs" / "tester" / "demo"
            (prog / "motif").mkdir(parents=True, exist_ok=True)
            (prog / "motif" / "rmsnorm.loom").write_text("// protected package rmsnorm input\n", encoding="utf-8")

            card_path = prog / "model.json"
            card = json.loads(card_path.read_text(encoding="utf-8"))
            card["programs"]["source"]["inputs"] = [
                {"path": "program/service.loom", "data": ["motif/rmsnorm.loom"]}
            ]
            card_path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")

            # --init motif/rotary expands motif/rmsnorm -> motif/rmsnorm.loom (protected!)
            before_init = snapshot_tree(root)
            res_init = run_sync("--init", "tester/demo", "motif/rotary", "--root", str(root))
            self.assertNotEqual(res_init.returncode, 0, "expected --init to reject expanded dep colliding with protected data")
            self.assertEqual(snapshot_tree(root), before_init, "failed --init mutated fixture")

            # --sync on manifest omitting implicit motif/rmsnorm dependency must also reject before any writes
            (prog / "kernels.json").write_text(
                json.dumps({"schema": 1, "program_key": "source", "modules": ["motif/rotary"]}, indent=2) + "\n",
                encoding="utf-8",
            )
            before_sync = snapshot_tree(root)
            res_sync = run_sync("--sync", "tester/demo", "--root", str(root))
            self.assertNotEqual(res_sync.returncode, 0, "expected --sync to reject expanded dep colliding with protected data")
            self.assertEqual(snapshot_tree(root), before_sync, "failed --sync mutated fixture")

    def test_sync_rejects_overlap_with_other_program_block_inputs_and_license_dest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            prog = root / "programs" / "tester" / "demo"
            (prog / "program" / "alt_entry.loom").write_text("// alt preset entrypoint\n", encoding="utf-8")
            (prog / "program" / "alt_weights.loom").write_text("// alt preset weights\n", encoding="utf-8")
            (prog / "MIT-LICENSE").write_text("// custom protected license data\n", encoding="utf-8")

            card_path = prog / "model.json"
            card = json.loads(card_path.read_text(encoding="utf-8"))
            card["programs"]["alt"] = {
                "inputs": [
                    {"path": "program/alt_entry.loom", "data": ["program/alt_weights.loom", "MIT-LICENSE"]}
                ],
                "libraries": [],
            }
            card_path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")

            # Overlap with another program block's structured input and data via dest and synced_libraries
            for manifest in (
                {"schema": 1, "program_key": "source", "modules": [{"id": "linear/bf16", "dest": "program/alt_entry.loom"}]},
                {"schema": 1, "program_key": "source", "modules": [{"id": "linear/bf16", "dest": "program/alt_weights.loom"}]},
                {"schema": 1, "program_key": "source", "modules": ["linear/bf16"], "synced_libraries": ["program/alt_weights.loom"]},
                # License destination MIT-LICENSE collides with protected data in programs.alt
                {"schema": 1, "program_key": "source", "modules": ["motif/rmsnorm"]},
            ):
                (prog / "kernels.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
                before = snapshot_tree(root)
                res_sync = run_sync("--sync", "tester/demo", "--root", str(root))
                self.assertNotEqual(res_sync.returncode, 0, f"expected --sync to reject conflict with programs.alt: {manifest}")
                self.assertEqual(snapshot_tree(root), before, f"failed --sync mutated fixture for {manifest}")
                self.assertNotEqual(run_sync("--check", str(root)).returncode, 0)

    def test_multi_program_sync_rejects_when_later_program_conflicts_with_structured_input(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            # Create tester/a_good (sorts before tester/demo) and drift it
            good = root / "programs" / "tester" / "a_good"
            (good / "program").mkdir(parents=True)
            (good / "program" / "llm.loom").write_text("// good llm\n", encoding="utf-8")
            (good / "model.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "model": {"id": "tester/a_good", "name": "Good"},
                        "programs": {"source": {"inputs": ["program/service.loom"], "libraries": ["program/llm.loom"]}},
                        "presets": {"chat": {"execution": {"rows": 2, "max_sessions": 2}}},
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            (good / "provenance.json").write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "program": "tester/a_good",
                        "authors": [{"github": "tester"}],
                        "license": "Apache-2.0",
                        "derived_from": [],
                        "weights": [],
                        "third_party_files": [],
                        "loom_version": "0.3.0",
                        "tested_with": "test",
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            self.assertEqual(run_sync("--init", "tester/a_good", "linear/bf16", "--root", str(root)).returncode, 0)
            (good / "motif" / "bf16.loom").write_text("// drifted good\n", encoding="utf-8")

            # Later program tester/demo conflicts with a structured input data dependency
            demo = root / "programs" / "tester" / "demo"
            (demo / "program" / "service.loom").write_text("// demo service\n", encoding="utf-8")
            (demo / "program" / "weights.loom").write_text("// demo weights\n", encoding="utf-8")
            card = json.loads((demo / "model.json").read_text(encoding="utf-8"))
            card["programs"]["source"]["inputs"] = [{"path": "program/service.loom", "data": ["program/weights.loom"]}]
            (demo / "model.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
            (demo / "kernels.json").write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "program_key": "source",
                        "modules": ["linear/bf16"],
                        "synced_libraries": ["program/weights.loom"],
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

            before = snapshot_tree(root)
            res = run_sync("--sync", "--root", str(root))
            self.assertNotEqual(res.returncode, 0, "expected multi-program --sync to reject protected input conflict")
            self.assertEqual(snapshot_tree(root), before, "failed multi-program --sync modified tester/a_good or tester/demo")

    def assert_rejected_cleanly(
        self,
        res: subprocess.CompletedProcess[str],
        root: Path,
        before: dict[str, bytes],
        expected_substring: str,
        context: str,
    ) -> None:
        self.assertNotEqual(res.returncode, 0, f"{context}: expected nonzero exit")
        self.assertNotIn("Traceback", res.stderr + res.stdout, f"{context}: uncaught traceback in output")
        self.assertIn(expected_substring, res.stderr, f"{context}: missing diagnostic {expected_substring!r} in {res.stderr!r}")
        self.assertEqual(snapshot_tree(root), before, f"{context}: filesystem mutated on rejected operation")

    def test_sync_rejects_dest_beneath_protected_program_input(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            prog = root / "programs" / "tester" / "demo"
            (prog / "program" / "service.loom").write_text("// original service\n", encoding="utf-8")
            manifest = {
                "schema": 1,
                "program_key": "source",
                "modules": [{"id": "linear/bf16", "dest": "program/service.loom/kernel.loom"}],
            }
            (prog / "kernels.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

            before = snapshot_tree(root)
            res_sync = run_sync("--sync", "tester/demo", "--root", str(root))
            self.assert_rejected_cleanly(res_sync, root, before, "program/service.loom", "--sync dest beneath protected input")

            res_chk = run_sync("--check", str(root))
            self.assert_rejected_cleanly(res_chk, root, before, "program/service.loom", "--check dest beneath protected input")

            res_init = run_sync("--init", "tester/demo", "motif/rmsnorm", "--root", str(root))
            self.assert_rejected_cleanly(res_init, root, before, "program/service.loom", "--init dest beneath protected input")

    def test_sync_rejects_dest_ancestor_of_protected_input(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            prog = root / "programs" / "tester" / "demo"
            nested_dir = prog / "program" / "nested.loom"
            nested_dir.mkdir(parents=True, exist_ok=True)
            (nested_dir / "entry.loom").write_text("// nested protected entrypoint\n", encoding="utf-8")

            card_path = prog / "model.json"
            card = json.loads(card_path.read_text(encoding="utf-8"))
            card["programs"]["source"]["inputs"] = ["program/nested.loom/entry.loom"]
            card_path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")

            manifest = {
                "schema": 1,
                "program_key": "source",
                "modules": [{"id": "linear/bf16", "dest": "program/nested.loom"}],
            }
            (prog / "kernels.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

            before = snapshot_tree(root)
            res_sync = run_sync("--sync", "tester/demo", "--root", str(root))
            self.assert_rejected_cleanly(res_sync, root, before, "program/nested.loom", "--sync dest ancestor of protected input")

            res_chk = run_sync("--check", str(root))
            self.assert_rejected_cleanly(res_chk, root, before, "program/nested.loom", "--check dest ancestor of protected input")

    def test_sync_rejects_ancestor_descendant_between_resolved_module_dests(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            prog = root / "programs" / "tester" / "demo"
            manifest = {
                "schema": 1,
                "program_key": "source",
                "modules": [
                    {"id": "linear/bf16", "dest": "motif/shared.loom"},
                    {"id": "motif/rmsnorm", "dest": "motif/shared.loom/child.loom"},
                ],
            }
            (prog / "kernels.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

            before = snapshot_tree(root)
            res_sync = run_sync("--sync", "tester/demo", "--root", str(root))
            self.assert_rejected_cleanly(res_sync, root, before, "motif/shared.loom", "--sync module ancestor/descendant")

            res_chk = run_sync("--check", str(root))
            self.assert_rejected_cleanly(res_chk, root, before, "motif/shared.loom", "--check module ancestor/descendant")

            res_init = run_sync("--init", "tester/demo", "motif/rotary", "--root", str(root))
            self.assert_rejected_cleanly(res_init, root, before, "motif/shared.loom", "--init module ancestor/descendant")

    def test_sync_and_init_reject_expanded_dependency_parent_path_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            prog = root / "programs" / "tester" / "demo"
            # motif/rotary implicitly expands motif/rmsnorm -> motif/rmsnorm.loom, which is a parent of rotary's dest
            manifest = {
                "schema": 1,
                "program_key": "source",
                "modules": [
                    {"id": "motif/rotary", "dest": "motif/rmsnorm.loom/rotary.loom"},
                ],
            }
            (prog / "kernels.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

            before = snapshot_tree(root)
            res_sync = run_sync("--sync", "tester/demo", "--root", str(root))
            self.assert_rejected_cleanly(res_sync, root, before, "motif/rmsnorm.loom", "--sync expanded dep parent conflict")

            res_init = run_sync("--init", "tester/demo", "linear/bf16", "--root", str(root))
            self.assert_rejected_cleanly(res_init, root, before, "motif/rmsnorm.loom", "--init expanded dep parent conflict")

    def test_sync_rejects_license_dest_beneath_existing_regular_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            reg_path = root / "kernels" / "registry.json"
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
            reg["modules"]["motif/rmsnorm"]["license_dest"] = "program/llm.loom/MIT-LICENSE"
            reg_path.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")

            prog = root / "programs" / "tester" / "demo"
            before_init = snapshot_tree(root)
            res_init = run_sync("--init", "tester/demo", "motif/rmsnorm", "--root", str(root))
            self.assert_rejected_cleanly(res_init, root, before_init, "program/llm.loom", "--init license beneath existing file")

            (prog / "kernels.json").write_text(
                json.dumps({"schema": 1, "program_key": "source", "modules": ["motif/rmsnorm"]}, indent=2) + "\n",
                encoding="utf-8",
            )
            before_sync = snapshot_tree(root)
            res_sync = run_sync("--sync", "tester/demo", "--root", str(root))
            self.assert_rejected_cleanly(res_sync, root, before_sync, "program/llm.loom", "--sync license beneath existing file")

            res_chk = run_sync("--check", str(root))
            self.assert_rejected_cleanly(res_chk, root, before_sync, "program/llm.loom", "--check license beneath existing file")

    def test_sync_rejects_existing_directory_at_destination(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            prog = root / "programs" / "tester" / "demo"
            (prog / "motif" / "bf16.loom").mkdir(parents=True, exist_ok=True)
            (prog / "motif" / "bf16.loom" / "keep.txt").write_text("keep\n", encoding="utf-8")

            before_init = snapshot_tree(root)
            res_init = run_sync("--init", "tester/demo", "linear/bf16", "--root", str(root))
            self.assert_rejected_cleanly(res_init, root, before_init, "motif/bf16.loom", "--init existing dir at dest")

            (prog / "kernels.json").write_text(
                json.dumps({"schema": 1, "program_key": "source", "modules": ["linear/bf16"]}, indent=2) + "\n",
                encoding="utf-8",
            )
            before_sync = snapshot_tree(root)
            res_sync = run_sync("--sync", "tester/demo", "--root", str(root))
            self.assert_rejected_cleanly(res_sync, root, before_sync, "motif/bf16.loom", "--sync existing dir at dest")

            res_chk = run_sync("--check", str(root))
            self.assert_rejected_cleanly(res_chk, root, before_sync, "motif/bf16.loom", "--check existing dir at dest")

    def test_multi_program_sync_rejects_when_later_program_has_path_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            good = root / "programs" / "tester" / "a_good"
            (good / "program").mkdir(parents=True)
            (good / "program" / "llm.loom").write_text("// good llm\n", encoding="utf-8")
            (good / "model.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "model": {"id": "tester/a_good", "name": "Good"},
                        "programs": {"source": {"inputs": ["program/service.loom"], "libraries": ["program/llm.loom"]}},
                        "presets": {"chat": {"execution": {"rows": 2, "max_sessions": 2}}},
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            (good / "provenance.json").write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "program": "tester/a_good",
                        "authors": [{"github": "tester"}],
                        "license": "Apache-2.0",
                        "derived_from": [],
                        "weights": [],
                        "third_party_files": [],
                        "loom_version": "0.3.0",
                        "tested_with": "test",
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            self.assertEqual(run_sync("--init", "tester/a_good", "linear/bf16", "--root", str(root)).returncode, 0)
            (good / "motif" / "bf16.loom").write_text("// drifted good\n", encoding="utf-8")

            demo = root / "programs" / "tester" / "demo"
            (demo / "program" / "service.loom").write_text("// original service\n", encoding="utf-8")
            (demo / "kernels.json").write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "program_key": "source",
                        "modules": [{"id": "linear/bf16", "dest": "program/service.loom/kernel.loom"}],
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

            before = snapshot_tree(root)
            res = run_sync("--sync", "--root", str(root))
            self.assert_rejected_cleanly(res, root, before, "program/service.loom", "multi-program --sync path conflict")

    def test_sibling_paths_sharing_textual_prefix_are_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            prog = root / "programs" / "tester" / "demo"
            (prog / "program" / "service.loom").write_text("// original service\n", encoding="utf-8")

            prov_path = prog / "provenance.json"
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            prov["third_party_files"].append(
                {"path": "motif/bf16.loom.extra.loom", "source": "https://example.org/rmsnorm.loom", "license": "MIT"}
            )
            prov_path.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")

            manifest = {
                "schema": 1,
                "program_key": "source",
                "modules": [
                    {"id": "linear/bf16", "dest": "program/service.loom.extra.loom"},
                    {"id": "motif/rmsnorm", "dest": "motif/bf16.loom.extra.loom"},
                ],
            }
            (prog / "kernels.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

            res_sync = run_sync("--sync", "tester/demo", "--root", str(root))
            self.assertEqual(res_sync.returncode, 0, res_sync.stderr + res_sync.stdout)
            self.assertTrue((prog / "program" / "service.loom.extra.loom").is_file())
            self.assertTrue((prog / "motif" / "bf16.loom.extra.loom").is_file())
            self.assertEqual((prog / "program" / "service.loom").read_text(encoding="utf-8"), "// original service\n")

            res_chk = run_sync("--check", str(root))
            self.assertEqual(res_chk.returncode, 0, res_chk.stderr + res_chk.stdout)

    def test_init_rejects_traversal_and_symlink_program_id(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            outside = root / "outside"
            outside.mkdir()
            (root / "programs" / "tester" / "linkprog").symlink_to(outside)

            before = snapshot_tree(root)
            for bad_id in ("../outside", "tester/demo/sub", "onlyone", "tester/linkprog"):
                res = run_sync("--init", bad_id, "linear/bf16", "--root", str(root))
                self.assert_rejected_cleanly(res, root, before, "sync-kernels:", f"--init bad prog_id {bad_id}")

    def test_check_rejects_missing_or_stale_synced_libraries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            self.assertEqual(run_sync("--init", "tester/demo", "linear/bf16", "--root", str(root)).returncode, 0)
            manifest_path = root / "programs" / "tester" / "demo" / "kernels.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest.pop("synced_libraries", None)
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

            res = run_sync("--check", str(root))
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("synced_libraries", res.stderr)

            # Re-syncing restores synced_libraries and makes --check pass.
            res_sync = run_sync("--sync", "tester/demo", "--root", str(root))
            self.assertEqual(res_sync.returncode, 0, res_sync.stderr + res_sync.stdout)
            res_ok = run_sync("--check", str(root))
            self.assertEqual(res_ok.returncode, 0, res_ok.stderr + res_ok.stdout)

    def test_registry_rejects_unsafe_or_symlink_license_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            outside_lic = root / "OUTSIDE-LICENSE"
            outside_lic.write_text("MIT\n", encoding="utf-8")
            reg_path = root / "kernels" / "registry.json"
            reg = json.loads(reg_path.read_text(encoding="utf-8"))

            # Non-kernels/ license_file must fail --check.
            reg["modules"]["motif/rmsnorm"]["license_file"] = "OUTSIDE-LICENSE"
            reg_path.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")
            res1 = run_sync("--check", str(root))
            self.assertNotEqual(res1.returncode, 0)
            self.assertIn("license_file", res1.stderr)

            # Symlink license_file under kernels/ must also fail --check.
            sym_lic = root / "kernels" / "SYM-LICENSE"
            sym_lic.symlink_to(outside_lic)
            reg["modules"]["motif/rmsnorm"]["license_file"] = "kernels/SYM-LICENSE"
            reg_path.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")
            res2 = run_sync("--check", str(root))
            self.assertNotEqual(res2.returncode, 0)
            self.assertIn("license_file", res2.stderr)

    def test_registry_rejects_invalid_preset_module(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            reg_path = root / "kernels" / "registry.json"
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
            reg.setdefault("presets", {})["broken"] = {"description": "bad", "modules": ["does/not_exist"]}
            reg_path.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")
            res = run_sync("--check", str(root))
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("presets.broken", res.stderr)

    def test_sync_and_check_reject_symlink_metadata_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = make_fixture(Path(td))
            self.assertEqual(run_sync("--init", "tester/demo", "linear/bf16", "--root", str(root)).returncode, 0)
            prog = root / "programs" / "tester" / "demo"
            target_card = root / "outside_model.json"
            target_card.write_text((prog / "model.json").read_text(encoding="utf-8"), encoding="utf-8")
            (prog / "model.json").unlink()
            (prog / "model.json").symlink_to(target_card)

            before = snapshot_tree(root)
            res_sync = run_sync("--sync", "tester/demo", "--root", str(root))
            self.assert_rejected_cleanly(res_sync, root, before, "model.json", "--sync symlink model.json")
            res_chk = run_sync("--check", str(root))
            self.assert_rejected_cleanly(res_chk, root, before, "model.json", "--check symlink model.json")


if __name__ == "__main__":
    unittest.main()
