#!/usr/bin/env python3
"""Manage and verify vendored Loom kernel modules from kernels/registry.json.

Usage:
  python3 tools/sync-kernels.py --list [repo_root]
  python3 tools/sync-kernels.py --check [repo_root]
  python3 tools/sync-kernels.py --sync [program_id ...] [--root repo_root]
  python3 tools/sync-kernels.py --init <author/program> <module_id ...> [--root repo_root]

Each program folder in textiles must remain self-contained (no symlinks and no
references outside programs/<author>/<program>/). Programs opt into shared
kernels by declaring them in programs/<author>/<program>/kernels.json; this
tool vendors exact copies into the program folder, keeps model.json "libraries"
registered, checks required license notices, and catches drift in CI.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ALLOWED_LICENSES = {
    "Apache-2.0",
    "Apache-2.0 WITH LLVM-exception",
    "MIT",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_safe_relpath(rel: object) -> bool:
    """Return True iff rel is a canonical relative POSIX path without traversal."""
    if not isinstance(rel, str) or not rel:
        return False
    if rel.startswith("/") or rel.endswith("/") or "\\" in rel or "\x00" in rel:
        return False
    parts = rel.split("/")
    return all(p not in ("", ".", "..") for p in parts)


def is_valid_loom_dest(rel: object) -> bool:
    """Return True iff rel is a canonical relative path to a .loom library file."""
    return is_safe_relpath(rel) and isinstance(rel, str) and rel.endswith(".loom") and rel.split("/")[-1] != ".loom"


def load_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected JSON object")
    return data


def load_registry(root: Path) -> tuple[dict, list[str]]:
    reg_path = root / "kernels" / "registry.json"
    errors: list[str] = []
    if not reg_path.is_file():
        return {}, [f"missing {reg_path.relative_to(root)}"]
    try:
        reg = load_json(reg_path)
    except ValueError as exc:
        return {}, [str(exc)]

    if reg.get("schema") != 1:
        errors.append("kernels/registry.json: schema must be 1")
    modules = reg.get("modules")
    if not isinstance(modules, dict) or not modules:
        errors.append("kernels/registry.json: modules must be a non-empty object")
        return reg, errors

    for mod_id, meta in modules.items():
        prefix = f"kernels/registry.json[{mod_id}]"
        if not isinstance(meta, dict):
            errors.append(f"{prefix}: entry must be an object")
            continue
        src = meta.get("source")
        dest = meta.get("dest")
        lic = meta.get("license")
        if not is_safe_relpath(src) or not src.startswith("kernels/"):
            errors.append(f"{prefix}: source must be a safe path under kernels/")
        elif not (root / src).is_file() or (root / src).is_symlink():
            errors.append(f"{prefix}: source file {src} does not exist or is a symlink")
        if not is_valid_loom_dest(dest):
            errors.append(f"{prefix}: dest must be a canonical relative .loom path")
        if lic not in ALLOWED_LICENSES:
            errors.append(f"{prefix}: license {lic!r} is not in allowed SPDX list")
        lic_file = meta.get("license_file")
        lic_dest = meta.get("license_dest")
        if lic_file is not None or lic_dest is not None:
            if (
                not is_safe_relpath(lic_file)
                or not lic_file.startswith("kernels/")
                or not (root / lic_file).is_file()
                or (root / lic_file).is_symlink()
            ):
                errors.append(
                    f"{prefix}: license_file {lic_file!r} must be an existing non-symlink file under kernels/"
                )
            if not is_safe_relpath(lic_dest):
                errors.append(f"{prefix}: license_dest {lic_dest!r} is unsafe")
        elif lic != "Apache-2.0":
            errors.append(f"{prefix}: non-Apache-2.0 module must declare license_file and license_dest")
        reqs = meta.get("requires", [])
        if not isinstance(reqs, list) or any(not isinstance(r, str) for r in reqs):
            errors.append(f"{prefix}: requires must be an array of module ids")
        else:
            for r in reqs:
                if r not in modules:
                    errors.append(f"{prefix}: unknown dependency {r!r}")

    if "presets" in reg:
        presets = reg["presets"]
        if not isinstance(presets, dict):
            errors.append("kernels/registry.json: presets must be an object")
        else:
            for pname, pmeta in presets.items():
                if not isinstance(pmeta, dict):
                    errors.append(f"kernels/registry.json[presets.{pname}]: entry must be an object")
                    continue
                pmods = pmeta.get("modules")
                if not isinstance(pmods, list) or not pmods or any(not isinstance(m, str) for m in pmods):
                    errors.append(
                        f"kernels/registry.json[presets.{pname}]: modules must be a non-empty array of module ids"
                    )
                    continue
                for m in pmods:
                    if m not in modules:
                        errors.append(f"kernels/registry.json[presets.{pname}]: unknown module {m!r}")

    # Detect dependency cycles
    visiting: set[str] = set()
    visited: set[str] = set()

    def dfs(mid: str) -> None:
        if mid in visited:
            return
        if mid in visiting:
            errors.append(f"kernels/registry.json: dependency cycle involving {mid!r}")
            return
        visiting.add(mid)
        meta = modules.get(mid, {})
        for dep in meta.get("requires", []) if isinstance(meta, dict) else []:
            if dep in modules:
                dfs(dep)
        visiting.remove(mid)
        visited.add(mid)

    for mid in modules:
        dfs(mid)

    return reg, errors


def resolve_closure(module_ids: list[str], modules: dict) -> list[str]:
    """Return dependency-closed module IDs in topological order, preserving order."""
    ordered: list[str] = []
    seen: set[str] = set()

    def visit(mid: str) -> None:
        if mid in seen:
            return
        seen.add(mid)
        for dep in modules[mid].get("requires", []):
            visit(dep)
        ordered.append(mid)

    for mid in module_ids:
        visit(mid)
    return ordered


def parse_manifest_data(
    data: dict,
    label: str,
    modules: dict,
) -> tuple[str, list[tuple[str, str]], list[str], list[str]]:
    errors: list[str] = []
    if data.get("schema") != 1:
        errors.append(f"{label}: schema must be 1")
    prog_key = data.get("program_key", "source")
    if not isinstance(prog_key, str) or not prog_key:
        errors.append(f"{label}: program_key must be a non-empty string")
        prog_key = "source"
    raw_mods = data.get("modules")
    if not isinstance(raw_mods, list) or not raw_mods:
        errors.append(f"{label}: modules must be a non-empty array")
        return prog_key, [], [], errors

    entries: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    seen_dests: set[str] = set()
    for item in raw_mods:
        if isinstance(item, str):
            mid = item
            custom_dest = None
        elif isinstance(item, dict) and isinstance(item.get("id"), str):
            mid = item["id"]
            custom_dest = item.get("dest")
        else:
            errors.append(f"{label}: invalid module entry {item!r}")
            continue

        if mid not in modules:
            errors.append(f"{label}: unknown module {mid!r}")
            continue
        if mid in seen_ids:
            errors.append(f"{label}: duplicate module {mid!r}")
            continue
        seen_ids.add(mid)

        dest = custom_dest if custom_dest is not None else modules[mid]["dest"]
        if not is_valid_loom_dest(dest):
            errors.append(f"{label}: unsafe dest {dest!r} for {mid!r} (must be a canonical relative .loom path)")
            continue
        if dest in seen_dests:
            errors.append(f"{label}: duplicate destination {dest!r}")
            continue
        seen_dests.add(dest)
        entries.append((mid, dest))

    prev_synced: list[str] = []
    if "synced_libraries" in data:
        raw_synced = data["synced_libraries"]
        if not isinstance(raw_synced, list):
            errors.append(f"{label}: synced_libraries must be an array of canonical .loom paths")
        else:
            seen_synced: set[str] = set()
            for item in raw_synced:
                if not is_valid_loom_dest(item):
                    errors.append(
                        f"{label}: invalid synced_libraries entry {item!r} (must be a canonical relative .loom path)"
                    )
                    continue
                if item in seen_synced:
                    errors.append(f"{label}: duplicate synced_libraries entry {item!r}")
                    continue
                seen_synced.add(item)
                prev_synced.append(item)

    return prog_key, entries, prev_synced, errors


def parse_manifest(manifest_path: Path, modules: dict) -> tuple[str, list[tuple[str, str]], list[str], list[str]]:
    try:
        data = load_json(manifest_path)
    except ValueError as exc:
        return "source", [], [], [str(exc)]
    return parse_manifest_data(data, str(manifest_path), modules)


PACKAGE_METADATA_FILES = ("model.json", "provenance.json", "kernels.json")


def collect_protected_paths(card: dict, prog_id: str) -> tuple[dict[str, list[str]], list[str]]:
    """Collect package-owned paths from model.json that kernel sync must never overwrite or delete."""
    protected: dict[str, list[str]] = {name: ["package metadata"] for name in PACKAGE_METADATA_FILES}
    errors: list[str] = []

    programs = card.get("programs")
    if programs is None:
        return protected, errors
    if not isinstance(programs, dict):
        errors.append(f"programs/{prog_id}/model.json: programs must be an object")
        return protected, errors

    def add_protected(path: str, owner: str) -> None:
        protected.setdefault(path, []).append(owner)

    for blk_key in sorted(programs):
        blk = programs[blk_key]
        if not isinstance(blk, dict):
            errors.append(f"programs/{prog_id}/model.json: programs.{blk_key} must be an object")
            continue
        if "inputs" not in blk:
            continue
        inputs = blk["inputs"]
        if not isinstance(inputs, list):
            errors.append(f"programs/{prog_id}/model.json: programs.{blk_key}.inputs must be an array")
            continue
        for item in inputs:
            if isinstance(item, str):
                if not is_safe_relpath(item):
                    errors.append(
                        f"programs/{prog_id}/model.json: invalid or noncanonical input path {item!r} in programs.{blk_key}.inputs"
                    )
                    continue
                add_protected(item, f"programs.{blk_key}.inputs")
            elif isinstance(item, dict):
                path = item.get("path")
                if not is_safe_relpath(path):
                    errors.append(
                        f"programs/{prog_id}/model.json: invalid or noncanonical input path {path!r} in programs.{blk_key}.inputs"
                    )
                    continue
                add_protected(path, f"programs.{blk_key}.inputs")
                if "data" in item:
                    data_deps = item["data"]
                    if not isinstance(data_deps, list):
                        errors.append(
                            f"programs/{prog_id}/model.json: programs.{blk_key}.inputs[{path}].data must be an array"
                        )
                        continue
                    for dep in data_deps:
                        if not is_safe_relpath(dep):
                            errors.append(
                                f"programs/{prog_id}/model.json: invalid or noncanonical data dependency {dep!r} in programs.{blk_key}.inputs[{path}].data"
                            )
                            continue
                        add_protected(dep, f"programs.{blk_key}.inputs[{path}].data")
            else:
                errors.append(
                    f"programs/{prog_id}/model.json: invalid input entry {item!r} in programs.{blk_key}.inputs"
                )

    return protected, errors


def path_ancestors(rel: str) -> list[str]:
    """Return strict ancestor directory paths of a canonical relative POSIX path."""
    parts = rel.split("/")
    return ["/".join(parts[:i]) for i in range(1, len(parts))]


def paths_conflict(a: str, b: str) -> str | None:
    """Return 'exact', 'descendant', or 'ancestor' if canonical paths a and b cannot coexist as files."""
    if a == b:
        return "exact"
    ap = a.split("/")
    bp = b.split("/")
    if len(ap) > len(bp) and ap[: len(bp)] == bp:
        return "descendant"
    if len(bp) > len(ap) and bp[: len(ap)] == ap:
        return "ancestor"
    return None


def check_protected_conflicts(
    prog_id: str,
    protected: dict[str, list[str]],
    resolved_entries: list[tuple[str, str]],
    lic_owners: dict[str, tuple[str, str]],
    prev_synced: list[str],
) -> list[str]:
    errors: list[str] = []
    targets: list[tuple[str, str]] = []
    for mid, dest in resolved_entries:
        targets.append((f"module {mid!r} destination", dest))
    for lic_dest, (_, mid) in sorted(lic_owners.items()):
        targets.append((f"license destination for {mid!r}", lic_dest))
    for p in prev_synced:
        targets.append(("kernels.json synced_libraries entry", p))

    for label, path in targets:
        for prot_path, owner_list in sorted(protected.items()):
            kind = paths_conflict(path, prot_path)
            if kind is None:
                continue
            owners = ", ".join(owner_list)
            if kind == "exact":
                errors.append(
                    f"programs/{prog_id}: {label} {path!r} conflicts with protected path ({owners})"
                )
            elif kind == "descendant":
                errors.append(
                    f"programs/{prog_id}: {label} {path!r} lies beneath protected path {prot_path!r} ({owners})"
                )
            else:
                errors.append(
                    f"programs/{prog_id}: {label} {path!r} is an ancestor of protected path {prot_path!r} ({owners})"
                )
    return errors


def check_filesystem_and_layout_conflicts(
    prog_id: str,
    prog_dir: Path,
    resolved_entries: list[tuple[str, str]],
    lic_owners: dict[str, tuple[str, str]],
    prev_synced: list[str],
) -> list[str]:
    """Validate component-level ancestor/descendant and on-disk type conflicts before writes."""
    errors: list[str] = []
    planned_files: list[tuple[str, str]] = []
    for mid, dest in resolved_entries:
        planned_files.append((f"module {mid!r}", dest))
    for lic_dest, (_, mid) in sorted(lic_owners.items()):
        planned_files.append((f"license for {mid!r}", lic_dest))

    # Pairwise ancestor/descendant conflicts between planned destinations (modules & licenses)
    for i in range(len(planned_files)):
        label_a, path_a = planned_files[i]
        for j in range(i + 1, len(planned_files)):
            label_b, path_b = planned_files[j]
            kind = paths_conflict(path_a, path_b)
            if kind in ("ancestor", "descendant"):
                errors.append(
                    f"programs/{prog_id}: path conflict between {label_a} ({path_a!r}) and "
                    f"{label_b} ({path_b!r}) (cannot coexist as file and parent directory)"
                )

    # On-disk filesystem type conflicts for planned destination files and their required parent dirs
    for label, target in planned_files:
        for anc in path_ancestors(target):
            anc_fs = prog_dir / anc
            if anc_fs.is_symlink():
                errors.append(
                    f"programs/{prog_id}: parent path {anc!r} for {label} ({target!r}) is a symlink"
                )
                break
            if anc_fs.exists() and not anc_fs.is_dir():
                errors.append(
                    f"programs/{prog_id}: parent path {anc!r} for {label} ({target!r}) is an existing file"
                )
                break
        dst_fs = prog_dir / target
        if dst_fs.is_dir() and not dst_fs.is_symlink():
            errors.append(
                f"programs/{prog_id}: destination {target!r} for {label} is an existing directory"
            )

    # On-disk type checks for package metadata files written during sync
    for meta_name in ("kernels.json", "model.json"):
        meta_fs = prog_dir / meta_name
        if meta_fs.is_symlink():
            errors.append(f"programs/{prog_id}/{meta_name}: must not be a symlink")
        elif meta_fs.is_dir():
            errors.append(f"programs/{prog_id}/{meta_name}: must be a regular file, not a directory")

    # On-disk type checks for proposed stale-file removals
    resolved_dest_set = {dest for _, dest in resolved_entries}
    for stale in sorted(set(prev_synced) - resolved_dest_set):
        for anc in path_ancestors(stale):
            anc_fs = prog_dir / anc
            if anc_fs.is_symlink():
                errors.append(
                    f"programs/{prog_id}: parent path {anc!r} for stale synced_libraries entry {stale!r} is a symlink"
                )
                break
        stale_fs = prog_dir / stale
        if stale_fs.is_dir() and not stale_fs.is_symlink():
            errors.append(
                f"programs/{prog_id}: stale synced_libraries entry {stale!r} is an existing directory"
            )

    return errors


def validate_card_libraries(
    card: dict,
    prog_id: str,
    prog_key: str,
    resolved_entries: list[tuple[str, str]],
    lic_owners: dict[str, tuple[str, str]],
    prev_synced: list[str],
    require_program_block: bool,
) -> tuple[list[str] | None, dict[str, list[str]], list[str]]:
    protected, errors = collect_protected_paths(card, prog_id)
    errors.extend(check_protected_conflicts(prog_id, protected, resolved_entries, lic_owners, prev_synced))

    programs = card.get("programs")
    prog_block = programs.get(prog_key) if isinstance(programs, dict) else None
    if not isinstance(prog_block, dict):
        if require_program_block:
            errors.append(f"programs/{prog_id}/model.json: missing programs.{prog_key}")
        return None, protected, errors

    libs = prog_block.get("libraries", [])
    if not isinstance(libs, list):
        errors.append(f"programs/{prog_id}/model.json: programs.{prog_key}.libraries must be an array")
        return None, protected, errors

    for lib in libs:
        if not is_valid_loom_dest(lib):
            errors.append(
                f"programs/{prog_id}/model.json: invalid or noncanonical library registration {lib!r}"
            )
    return libs, protected, errors


def discover_manifests(root: Path, filter_programs: list[str] | None = None) -> list[tuple[str, Path]]:
    programs_dir = root / "programs"
    found: list[tuple[str, Path]] = []
    if not programs_dir.is_dir():
        return found
    for manifest in sorted(programs_dir.glob("*/*/kernels.json")):
        prog_dir = manifest.parent
        prog_id = f"{prog_dir.parent.name}/{prog_dir.name}"
        if filter_programs and prog_id not in filter_programs:
            continue
        found.append((prog_id, manifest))
    return found


def check_program(root: Path, prog_id: str, manifest_path: Path, modules: dict) -> list[str]:
    prog_dir = manifest_path.parent
    prog_key, entries, prev_synced, errors = parse_manifest(manifest_path, modules)
    if errors:
        return errors

    declared_ids = {mid for mid, _ in entries}
    for mid, _ in entries:
        for dep in modules[mid].get("requires", []):
            if dep not in declared_ids:
                errors.append(
                    f"programs/{prog_id}/kernels.json: module {mid!r} requires {dep!r}, which is not listed"
                )

    expected_synced = [dest for _, dest in entries]
    if prev_synced != expected_synced:
        errors.append(
            f"programs/{prog_id}/kernels.json: synced_libraries must match resolved module destinations "
            f"(run tools/sync-kernels.py --sync)"
        )

    dest_owners = {dest: mid for mid, dest in entries}
    lic_owners: dict[str, tuple[str, str]] = {}
    for mid, _ in entries:
        meta = modules[mid]
        lic_file = meta.get("license_file")
        lic_dest = meta.get("license_dest")
        if lic_file and lic_dest:
            if lic_dest in dest_owners:
                errors.append(
                    f"programs/{prog_id}/kernels.json: destination collision on {lic_dest!r} between license for {mid!r} and module {dest_owners[lic_dest]!r}"
                )
            elif lic_dest in lic_owners and lic_owners[lic_dest][0] != lic_file:
                errors.append(
                    f"programs/{prog_id}/kernels.json: license destination collision on {lic_dest!r} between {lic_owners[lic_dest][1]!r} and {mid!r}"
                )
            else:
                lic_owners[lic_dest] = (lic_file, mid)

    # Check model.json libraries registration and protected package paths
    card_path = prog_dir / "model.json"
    libraries: list[str] | None = None
    if not card_path.is_file():
        errors.append(f"programs/{prog_id}: missing model.json")
    else:
        try:
            card = load_json(card_path)
            libraries, _, card_errs = validate_card_libraries(
                card, prog_id, prog_key, entries, lic_owners, prev_synced, require_program_block=True
            )
            errors.extend(card_errs)
        except ValueError as exc:
            errors.append(str(exc))

    errors.extend(
        check_filesystem_and_layout_conflicts(prog_id, prog_dir, entries, lic_owners, prev_synced)
    )

    # Load provenance.json third_party_files for non-Apache-2.0 attribution verification
    prov_path = prog_dir / "provenance.json"
    third_party_by_path: dict[str, str] = {}
    if prov_path.is_file():
        try:
            prov = load_json(prov_path)
            for item in prov.get("third_party_files", []):
                if isinstance(item, dict) and isinstance(item.get("path"), str):
                    third_party_by_path[item["path"]] = str(item.get("license", ""))
        except ValueError as exc:
            errors.append(str(exc))

    checked_licenses: set[tuple[str, str, str]] = set()
    for mid, dest in entries:
        meta = modules[mid]
        src_path = root / meta["source"]
        dst_path = prog_dir / dest

        if dst_path.is_symlink():
            errors.append(f"programs/{prog_id}/{dest}: must be a copied file, not a symlink")
        elif not dst_path.is_file():
            errors.append(f"programs/{prog_id}/{dest}: missing vendored copy of {mid} (run tools/sync-kernels.py --sync)")
        elif sha256_file(src_path) != sha256_file(dst_path):
            errors.append(
                f"programs/{prog_id}/{dest}: out of sync with {meta['source']} (run tools/sync-kernels.py --sync)"
            )

        if libraries is not None and dest not in libraries:
            errors.append(
                f"programs/{prog_id}/model.json: programs.{prog_key}.libraries is missing {dest!r}"
            )

        lic = meta["license"]
        if lic != "Apache-2.0":
            if third_party_by_path.get(dest) != lic:
                errors.append(
                    f"programs/{prog_id}/provenance.json: third_party_files must list {dest!r} with license {lic!r}"
                )
            lic_file = meta.get("license_file")
            lic_dest = meta.get("license_dest")
            if lic_file and lic_dest:
                checked_licenses.add((lic_file, lic_dest, lic))

    for lic_file, lic_dest, lic in sorted(checked_licenses):
        src_lic = root / lic_file
        dst_lic = prog_dir / lic_dest
        if dst_lic.is_symlink() or not dst_lic.is_file():
            errors.append(f"programs/{prog_id}/{lic_dest}: missing required license file from {lic_file}")
        elif sha256_file(src_lic) != sha256_file(dst_lic):
            errors.append(f"programs/{prog_id}/{lic_dest}: out of sync with {lic_file}")
        if third_party_by_path.get(lic_dest) != lic:
            errors.append(
                f"programs/{prog_id}/provenance.json: third_party_files must list {lic_dest!r} with license {lic!r}"
            )

    return errors


def plan_sync_program(
    root: Path,
    prog_id: str,
    manifest_path: Path,
    modules: dict,
    manifest_override: dict | None = None,
) -> tuple[dict | None, list[str]]:
    prog_dir = manifest_path.parent
    if manifest_override is not None:
        manifest_data = dict(manifest_override)
        prog_key, entries, prev_synced, errors = parse_manifest_data(manifest_data, str(manifest_path), modules)
    else:
        try:
            manifest_data = load_json(manifest_path)
        except ValueError as exc:
            return None, [str(exc)]
        prog_key, entries, prev_synced, errors = parse_manifest_data(manifest_data, str(manifest_path), modules)
    if errors:
        return None, errors

    # Expand transitive dependencies while preserving custom destinations
    custom_dests = {mid: dest for mid, dest in entries}
    ordered_ids = resolve_closure([mid for mid, _ in entries], modules)
    resolved_entries = [(mid, custom_dests.get(mid, modules[mid]["dest"])) for mid in ordered_ids]

    # Validate the complete resolved dependency graph and destination set before any writes
    plan_errors: list[str] = []
    dest_owners: dict[str, str] = {}
    for mid, dest in resolved_entries:
        if not is_valid_loom_dest(dest):
            plan_errors.append(
                f"{manifest_path}: unsafe dest {dest!r} for {mid!r} (must be a canonical relative .loom path)"
            )
            continue
        if dest in dest_owners:
            plan_errors.append(
                f"{manifest_path}: destination collision on {dest!r} between {dest_owners[dest]!r} and {mid!r}"
            )
        else:
            dest_owners[dest] = mid

    lic_owners: dict[str, tuple[str, str]] = {}
    for mid, _ in resolved_entries:
        meta = modules[mid]
        lic_file = meta.get("license_file")
        lic_dest = meta.get("license_dest")
        if lic_file and lic_dest:
            if not is_safe_relpath(lic_dest):
                plan_errors.append(f"{manifest_path}: unsafe or noncanonical license_dest {lic_dest!r} for {mid!r}")
            elif lic_dest in dest_owners:
                plan_errors.append(
                    f"{manifest_path}: destination collision on {lic_dest!r} between license for {mid!r} and module {dest_owners[lic_dest]!r}"
                )
            elif lic_dest in lic_owners and lic_owners[lic_dest][0] != lic_file:
                plan_errors.append(
                    f"{manifest_path}: license destination collision on {lic_dest!r} between {lic_owners[lic_dest][1]!r} and {mid!r}"
                )
            else:
                lic_owners[lic_dest] = (lic_file, mid)

    card_path = prog_dir / "model.json"
    card_data: dict | None = None
    protected_paths: dict[str, list[str]] = {name: ["package metadata"] for name in PACKAGE_METADATA_FILES}
    if card_path.is_file():
        try:
            card_data = load_json(card_path)
        except ValueError as exc:
            plan_errors.append(str(exc))
        else:
            _, protected_paths, card_errs = validate_card_libraries(
                card_data,
                prog_id,
                prog_key,
                resolved_entries,
                lic_owners,
                prev_synced,
                require_program_block=False,
            )
            plan_errors.extend(card_errs)
    else:
        plan_errors.extend(
            check_protected_conflicts(prog_id, protected_paths, resolved_entries, lic_owners, prev_synced)
        )

    plan_errors.extend(
        check_filesystem_and_layout_conflicts(prog_id, prog_dir, resolved_entries, lic_owners, prev_synced)
    )

    if plan_errors:
        return None, plan_errors

    resolved_dests = [dest for _, dest in resolved_entries]
    copied_licenses = sorted({(lic_file, lic_dest) for lic_dest, (lic_file, _) in lic_owners.items()})
    new_mods = [
        mid if dest == modules[mid]["dest"] else {"id": mid, "dest": dest}
        for mid, dest in resolved_entries
    ]
    return {
        "root": root,
        "prog_id": prog_id,
        "prog_dir": prog_dir,
        "prog_key": prog_key,
        "manifest_path": manifest_path,
        "manifest_data": manifest_data,
        "force_write_manifest": manifest_override is not None,
        "prev_synced": prev_synced,
        "protected_paths": protected_paths,
        "resolved_entries": resolved_entries,
        "resolved_dests": resolved_dests,
        "new_mods": new_mods,
        "copied_licenses": copied_licenses,
        "card_path": card_path,
        "card_data": card_data,
    }, []


def apply_sync_plan(plan: dict, modules: dict) -> None:
    root: Path = plan["root"]
    prog_id: str = plan["prog_id"]
    prog_dir: Path = plan["prog_dir"]
    prog_key: str = plan["prog_key"]
    manifest_path: Path = plan["manifest_path"]
    manifest_data: dict = plan["manifest_data"]
    prev_synced: list[str] = plan["prev_synced"]
    resolved_entries: list[tuple[str, str]] = plan["resolved_entries"]
    resolved_dests: list[str] = plan["resolved_dests"]
    resolved_dest_set = set(resolved_dests)
    new_mods: list = plan["new_mods"]
    copied_licenses: list[tuple[str, str]] = plan["copied_licenses"]

    # Persist expanded dependencies and managed library destinations in kernels.json
    if (
        plan["force_write_manifest"]
        or manifest_data.get("modules") != new_mods
        or manifest_data.get("synced_libraries") != resolved_dests
    ):
        manifest_data["modules"] = new_mods
        manifest_data["synced_libraries"] = resolved_dests
        manifest_path.write_text(json.dumps(manifest_data, indent=2) + "\n", encoding="utf-8")

    for mid, dest in resolved_entries:
        meta = modules[mid]
        src_path = root / meta["source"]
        src_hash = sha256_file(src_path)
        dst_path = prog_dir / dest
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        if dst_path.is_symlink():
            dst_path.unlink()
        if not dst_path.is_file() or src_hash != sha256_file(dst_path):
            shutil.copyfile(src_path, dst_path)
            print(f"sync: {prog_id}: updated {dest} <- {meta['source']}")

    for lic_file, lic_dest in copied_licenses:
        src_lic = root / lic_file
        dst_lic = prog_dir / lic_dest
        dst_lic.parent.mkdir(parents=True, exist_ok=True)
        if dst_lic.is_symlink():
            dst_lic.unlink()
        if not dst_lic.is_file() or sha256_file(src_lic) != sha256_file(dst_lic):
            shutil.copyfile(src_lic, dst_lic)
            print(f"sync: {prog_id}: updated {lic_dest} <- {lic_file}")

    # Restrict automatic cleanup strictly to non-protected paths previously managed by this manifest
    protected_paths: dict[str, list[str]] = plan.get("protected_paths", {})
    stale_managed = set(prev_synced) - resolved_dest_set
    for stale in sorted(stale_managed):
        if stale in protected_paths or not is_valid_loom_dest(stale):
            raise RuntimeError(f"refusing to delete protected or invalid path {stale!r}")
        stale_path = prog_dir / stale
        if stale_path.is_file() or stale_path.is_symlink():
            stale_path.unlink()

    # Update model.json libraries: remove only stale managed registrations and add missing ones
    card_path: Path = plan["card_path"]
    card: dict | None = plan["card_data"]
    if card is not None:
        prog_block = (card.get("programs") or {}).get(prog_key)
        if isinstance(prog_block, dict):
            libs = list(prog_block.get("libraries", []))
            kept_libs: list[str] = []
            removed: list[str] = []
            for lib in libs:
                if lib in stale_managed:
                    removed.append(lib)
                else:
                    kept_libs.append(lib)
            added = [dest for dest in resolved_dests if dest not in kept_libs]
            new_libs = added + kept_libs
            if new_libs != libs:
                prog_block["libraries"] = new_libs
                card_path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
                if removed:
                    print(f"sync: {prog_id}: removed {len(removed)} stale library path(s) from model.json")
                if added:
                    print(f"sync: {prog_id}: registered {len(added)} library path(s) in model.json")


def sync_program(root: Path, prog_id: str, manifest_path: Path, modules: dict) -> list[str]:
    plan, errors = plan_sync_program(root, prog_id, manifest_path, modules)
    if errors or plan is None:
        return errors
    apply_sync_plan(plan, modules)
    return []


def cmd_list(root: Path, modules: dict) -> int:
    consumers: dict[str, list[str]] = {mid: [] for mid in modules}
    for prog_id, manifest_path in discover_manifests(root):
        _, entries, _, errs = parse_manifest(manifest_path, modules)
        if not errs:
            for mid, _ in entries:
                consumers[mid].append(prog_id)

    print(f"Registered kernel modules ({len(modules)}):")
    for mid in sorted(modules):
        m = modules[mid]
        used_by = ", ".join(consumers[mid]) if consumers[mid] else "(none yet)"
        targets = ",".join(m.get("targets", []))
        print(f"  {mid:26s} [{m['status']:7s}] [{m['license']:10s}] targets={targets:22s} used_by={used_by}")
        print(f"    {m['summary']}")
    return 0


def cmd_check(root: Path, modules: dict, reg_errors: list[str]) -> int:
    errors = list(reg_errors)
    manifests = discover_manifests(root)
    for prog_id, manifest_path in manifests:
        errors.extend(check_program(root, prog_id, manifest_path, modules))
    if errors:
        for err in errors:
            print(f"sync-kernels: {err}", file=sys.stderr)
        print(f"sync-kernels: FAILED ({len(errors)} problem(s))", file=sys.stderr)
        return 1
    print(
        f"sync-kernels: OK ({len(modules)} module(s), {len(manifests)} subscribed program(s))"
    )
    return 0


def cmd_sync(root: Path, modules: dict, targets: list[str]) -> int:
    manifests = discover_manifests(root, targets or None)
    if targets:
        found_ids = {pid for pid, _ in manifests}
        missing = [t for t in targets if t not in found_ids]
        if missing:
            print(f"sync-kernels: no kernels.json found for: {', '.join(missing)}", file=sys.stderr)
            return 1
    plans: list[dict] = []
    errors: list[str] = []
    for prog_id, manifest_path in manifests:
        plan, prog_errors = plan_sync_program(root, prog_id, manifest_path, modules)
        if prog_errors or plan is None:
            errors.extend(prog_errors)
        else:
            plans.append(plan)
    if errors:
        for err in errors:
            print(f"sync-kernels: {err}", file=sys.stderr)
        return 1
    for plan in plans:
        apply_sync_plan(plan, modules)
    return cmd_check(root, modules, [])


def is_valid_program_id(prog_id: object) -> bool:
    """Return True iff prog_id is a canonical two-segment <author>/<program> path."""
    return is_safe_relpath(prog_id) and isinstance(prog_id, str) and len(prog_id.split("/")) == 2


def cmd_init(root: Path, modules: dict, prog_id: str, requested: list[str], program_key: str | None) -> int:
    if not is_valid_program_id(prog_id):
        print(
            f"sync-kernels: invalid program id {prog_id!r} (expected canonical <author>/<program>)",
            file=sys.stderr,
        )
        return 1
    author, prog_name = prog_id.split("/")
    programs_root = root / "programs"
    author_dir = programs_root / author
    prog_dir = author_dir / prog_name
    if (
        programs_root.is_symlink()
        or author_dir.is_symlink()
        or prog_dir.is_symlink()
        or not prog_dir.is_dir()
    ):
        print(
            f"sync-kernels: program directory programs/{prog_id} does not exist or traverses a symlink",
            file=sys.stderr,
        )
        return 1
    if prog_dir.resolve().parent.parent != programs_root.resolve():
        print(
            f"sync-kernels: program directory programs/{prog_id} escapes programs/",
            file=sys.stderr,
        )
        return 1
    unknown = [m for m in requested if m not in modules]
    if unknown:
        print(f"sync-kernels: unknown module(s): {', '.join(unknown)}", file=sys.stderr)
        return 1

    manifest_path = prog_dir / "kernels.json"
    existing_entries: list[tuple[str, str]] = []
    existing_synced: list[str] = []
    effective_key = program_key or "source"
    if manifest_path.is_file():
        existing_key, existing_entries, existing_synced, errs = parse_manifest(manifest_path, modules)
        if errs:
            for err in errs:
                print(f"sync-kernels: {err}", file=sys.stderr)
            return 1
        if program_key is None:
            effective_key = existing_key

    merged_ids: list[str] = []
    custom_dests: dict[str, str] = {}
    seen_ids: set[str] = set()
    for mid, dest in existing_entries:
        merged_ids.append(mid)
        seen_ids.add(mid)
        if dest != modules[mid]["dest"]:
            custom_dests[mid] = dest
    for mid in requested:
        if mid not in seen_ids:
            merged_ids.append(mid)
            seen_ids.add(mid)

    merged_mods = [
        mid if mid not in custom_dests else {"id": mid, "dest": custom_dests[mid]}
        for mid in merged_ids
    ]
    proposed_manifest: dict = {
        "schema": 1,
        "program_key": effective_key,
        "modules": merged_mods,
    }
    if existing_synced:
        proposed_manifest["synced_libraries"] = existing_synced

    plan, errs = plan_sync_program(
        root, prog_id, manifest_path, modules, manifest_override=proposed_manifest
    )
    if errs or plan is None:
        for err in errs:
            print(f"sync-kernels: {err}", file=sys.stderr)
        return 1

    apply_sync_plan(plan, modules)
    print(f"init: wrote programs/{prog_id}/kernels.json with {len(plan['resolved_entries'])} module(s)")
    # Check remaining provenance reminders
    post_errs = check_program(root, prog_id, manifest_path, modules)
    if post_errs:
        print("init: files vendored; complete these provenance.json / model.json items:", file=sys.stderr)
        for err in post_errs:
            print(f"  - {err}", file=sys.stderr)
        return 0
    print(f"init: programs/{prog_id} is synced and passes all kernel checks")
    return 0


def main(argv: list[str] | None = None) -> int:
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="List registered kernel modules and consumers")
    mode.add_argument("--presets", action="store_true", help="List plug-and-play architecture presets")
    mode.add_argument("--check", action="store_true", help="Verify registry and vendored program parity")
    mode.add_argument("--sync", nargs="*", metavar="PROGRAM", help="Sync vendored kernels to subscribed programs")
    mode.add_argument("--init", nargs="+", metavar="ARG", help="Init <author/program> [module_id ...] (use with --preset or explicit IDs)")
    parser.add_argument("--preset", action="append", default=[], metavar="NAME", help="Architecture preset(s) to include with --init")
    parser.add_argument("--program-key", default=None, help="model.json programs key (default: preserve existing or 'source')")
    parser.add_argument("--root", type=Path, default=None, help="Repository root directory")
    parser.add_argument("positional_root", nargs="?", type=Path, help="Optional repo root for --list/--check")
    args = parser.parse_args(argv)

    root = (args.root or args.positional_root or default_root).resolve()
    reg, reg_errors = load_registry(root)
    modules = reg.get("modules", {}) if isinstance(reg, dict) else {}
    presets = reg.get("presets", {}) if isinstance(reg, dict) and isinstance(reg.get("presets"), dict) else {}

    if args.check:
        return cmd_check(root, modules, reg_errors)
    if reg_errors:
        for err in reg_errors:
            print(f"sync-kernels: {err}", file=sys.stderr)
        return 1
    if args.list:
        return cmd_list(root, modules)
    if args.presets:
        print(f"Architecture presets ({len(presets)}):")
        for name in sorted(presets):
            p = presets[name]
            mods = ", ".join(p.get("modules", []))
            print(f"  {name:18s}: {p.get('description', '')}")
            print(f"    modules: {mods}")
        return 0
    if args.sync is not None:
        return cmd_sync(root, modules, args.sync)
    if args.init:
        requested = list(args.init[1:])
        for pname in args.preset:
            if pname not in presets:
                print(f"sync-kernels: unknown preset {pname!r} (available: {', '.join(sorted(presets))})", file=sys.stderr)
                return 1
            for mid in presets[pname].get("modules", []):
                if mid not in requested:
                    requested.append(mid)
        if not requested:
            parser.error("--init requires <author/program> followed by at least one <module_id> or --preset <name>")
        return cmd_init(root, modules, args.init[0], requested, args.program_key)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
