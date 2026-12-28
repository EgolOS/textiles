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


def is_safe_relpath(rel: str) -> bool:
    if not isinstance(rel, str) or not rel or rel.startswith("/") or "\\" in rel:
        return False
    parts = Path(rel).parts
    return bool(parts) and all(p not in ("", ".", "..") for p in parts)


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
        if not is_safe_relpath(dest) or not dest.endswith(".loom"):
            errors.append(f"{prefix}: dest must be a safe relative .loom path")
        if lic not in ALLOWED_LICENSES:
            errors.append(f"{prefix}: license {lic!r} is not in allowed SPDX list")
        lic_file = meta.get("license_file")
        lic_dest = meta.get("license_dest")
        if lic_file is not None or lic_dest is not None:
            if not is_safe_relpath(lic_file) or not (root / lic_file).is_file():
                errors.append(f"{prefix}: license_file {lic_file!r} is missing or unsafe")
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


def parse_manifest(manifest_path: Path, modules: dict) -> tuple[str, list[tuple[str, str]], list[str]]:
    errors: list[str] = []
    try:
        data = load_json(manifest_path)
    except ValueError as exc:
        return "source", [], [str(exc)]

    if data.get("schema") != 1:
        errors.append(f"{manifest_path}: schema must be 1")
    prog_key = data.get("program_key", "source")
    if not isinstance(prog_key, str) or not prog_key:
        errors.append(f"{manifest_path}: program_key must be a non-empty string")
        prog_key = "source"
    raw_mods = data.get("modules")
    if not isinstance(raw_mods, list) or not raw_mods:
        errors.append(f"{manifest_path}: modules must be a non-empty array")
        return prog_key, [], errors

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
            errors.append(f"{manifest_path}: invalid module entry {item!r}")
            continue

        if mid not in modules:
            errors.append(f"{manifest_path}: unknown module {mid!r}")
            continue
        if mid in seen_ids:
            errors.append(f"{manifest_path}: duplicate module {mid!r}")
            continue
        seen_ids.add(mid)

        dest = custom_dest if custom_dest is not None else modules[mid]["dest"]
        if not is_safe_relpath(dest) or not dest.endswith(".loom"):
            errors.append(f"{manifest_path}: unsafe dest {dest!r} for {mid!r}")
            continue
        if dest in seen_dests:
            errors.append(f"{manifest_path}: duplicate destination {dest!r}")
            continue
        seen_dests.add(dest)
        entries.append((mid, dest))

    return prog_key, entries, errors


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
    prog_key, entries, errors = parse_manifest(manifest_path, modules)
    if errors:
        return errors

    declared_ids = {mid for mid, _ in entries}
    for mid, _ in entries:
        for dep in modules[mid].get("requires", []):
            if dep not in declared_ids:
                errors.append(
                    f"programs/{prog_id}/kernels.json: module {mid!r} requires {dep!r}, which is not listed"
                )

    # Check model.json libraries registration
    card_path = prog_dir / "model.json"
    libraries: list[str] | None = None
    if not card_path.is_file():
        errors.append(f"programs/{prog_id}: missing model.json")
    else:
        try:
            card = load_json(card_path)
            prog_block = (card.get("programs") or {}).get(prog_key)
            if not isinstance(prog_block, dict):
                errors.append(f"programs/{prog_id}/model.json: missing programs.{prog_key}")
            else:
                libs = prog_block.get("libraries", [])
                if not isinstance(libs, list):
                    errors.append(f"programs/{prog_id}/model.json: programs.{prog_key}.libraries must be an array")
                else:
                    libraries = libs
        except ValueError as exc:
            errors.append(str(exc))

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


def sync_program(root: Path, prog_id: str, manifest_path: Path, modules: dict) -> list[str]:
    prog_dir = manifest_path.parent
    prog_key, entries, errors = parse_manifest(manifest_path, modules)
    if errors:
        return errors

    manifest_data = load_json(manifest_path)
    prev_synced = [
        p for p in manifest_data.get("synced_libraries", [])
        if isinstance(p, str) and is_safe_relpath(p)
    ]

    # Expand transitive dependencies while preserving custom destinations
    custom_dests = {mid: dest for mid, dest in entries}
    ordered_ids = resolve_closure([mid for mid, _ in entries], modules)
    resolved_entries = [(mid, custom_dests.get(mid, modules[mid]["dest"])) for mid in ordered_ids]
    resolved_dests = [dest for _, dest in resolved_entries]
    resolved_dest_set = set(resolved_dests)

    # Persist expanded dependencies and managed library destinations in kernels.json
    new_mods = [
        mid if dest == modules[mid]["dest"] else {"id": mid, "dest": dest}
        for mid, dest in resolved_entries
    ]
    if manifest_data.get("modules") != new_mods or manifest_data.get("synced_libraries") != resolved_dests:
        manifest_data["modules"] = new_mods
        manifest_data["synced_libraries"] = resolved_dests
        manifest_path.write_text(json.dumps(manifest_data, indent=2) + "\n", encoding="utf-8")

    copied_licenses: set[tuple[str, str]] = set()
    subscribed_hashes: set[str] = set()
    for mid, dest in resolved_entries:
        meta = modules[mid]
        src_path = root / meta["source"]
        src_hash = sha256_file(src_path)
        subscribed_hashes.add(src_hash)
        dst_path = prog_dir / dest
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        if dst_path.is_symlink():
            dst_path.unlink()
        if not dst_path.is_file() or src_hash != sha256_file(dst_path):
            shutil.copyfile(src_path, dst_path)
            print(f"sync: {prog_id}: updated {dest} <- {meta['source']}")

        if meta.get("license_file") and meta.get("license_dest"):
            copied_licenses.add((meta["license_file"], meta["license_dest"]))

    for lic_file, lic_dest in sorted(copied_licenses):
        src_lic = root / lic_file
        dst_lic = prog_dir / lic_dest
        dst_lic.parent.mkdir(parents=True, exist_ok=True)
        if dst_lic.is_symlink():
            dst_lic.unlink()
        if not dst_lic.is_file() or sha256_file(src_lic) != sha256_file(dst_lic):
            shutil.copyfile(src_lic, dst_lic)
            print(f"sync: {prog_id}: updated {lic_dest} <- {lic_file}")

    # Update model.json libraries: remove stale managed registrations and add missing ones
    all_registry_dests = {meta["dest"] for meta in modules.values()}
    prev_synced_set = set(prev_synced)
    card_path = prog_dir / "model.json"
    if card_path.is_file():
        card = load_json(card_path)
        prog_block = (card.get("programs") or {}).get(prog_key)
        if isinstance(prog_block, dict):
            libs = list(prog_block.get("libraries", []))
            kept_libs: list[str] = []
            removed: list[str] = []
            for lib in libs:
                if lib in resolved_dest_set:
                    kept_libs.append(lib)
                    continue
                lib_path = prog_dir / lib if is_safe_relpath(lib) else None
                is_stale = (
                    lib in prev_synced_set
                    or lib in all_registry_dests
                    or (lib_path is not None and not lib_path.exists())
                    or (
                        lib_path is not None
                        and lib_path.is_file()
                        and not lib_path.is_symlink()
                        and sha256_file(lib_path) in subscribed_hashes
                    )
                )
                if is_stale:
                    removed.append(lib)
                    if lib_path is not None and (lib_path.is_file() or lib_path.is_symlink()):
                        if lib in prev_synced_set or lib in all_registry_dests or (
                            lib_path.is_file() and sha256_file(lib_path) in subscribed_hashes
                        ):
                            lib_path.unlink()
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

    return []


def cmd_list(root: Path, modules: dict) -> int:
    consumers: dict[str, list[str]] = {mid: [] for mid in modules}
    for prog_id, manifest_path in discover_manifests(root):
        _, entries, errs = parse_manifest(manifest_path, modules)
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
    errors: list[str] = []
    for prog_id, manifest_path in manifests:
        errors.extend(sync_program(root, prog_id, manifest_path, modules))
    if errors:
        for err in errors:
            print(f"sync-kernels: {err}", file=sys.stderr)
        return 1
    return cmd_check(root, modules, [])


def cmd_init(root: Path, modules: dict, prog_id: str, requested: list[str], program_key: str | None) -> int:
    prog_dir = root / "programs" / prog_id
    if not prog_dir.is_dir():
        print(f"sync-kernels: program directory programs/{prog_id} does not exist", file=sys.stderr)
        return 1
    unknown = [m for m in requested if m not in modules]
    if unknown:
        print(f"sync-kernels: unknown module(s): {', '.join(unknown)}", file=sys.stderr)
        return 1

    manifest_path = prog_dir / "kernels.json"
    existing_ids: list[str] = []
    custom_dests: dict[str, str] = {}
    existing_synced: list[str] = []
    effective_key = program_key or "source"
    if manifest_path.is_file():
        existing_key, existing_entries, errs = parse_manifest(manifest_path, modules)
        if errs:
            for err in errs:
                print(f"sync-kernels: {err}", file=sys.stderr)
            return 1
        if program_key is None:
            effective_key = existing_key
        existing_ids = [mid for mid, _ in existing_entries]
        custom_dests = {
            mid: dest for mid, dest in existing_entries if dest != modules[mid]["dest"]
        }
        existing_data = load_json(manifest_path)
        existing_synced = [
            p for p in existing_data.get("synced_libraries", [])
            if isinstance(p, str) and is_safe_relpath(p)
        ]

    ordered = resolve_closure(existing_ids + requested, modules)
    new_mods = [
        mid if mid not in custom_dests else {"id": mid, "dest": custom_dests[mid]}
        for mid in ordered
    ]
    manifest: dict = {
        "schema": 1,
        "program_key": effective_key,
        "modules": new_mods,
    }
    if existing_synced:
        manifest["synced_libraries"] = existing_synced
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"init: wrote programs/{prog_id}/kernels.json with {len(ordered)} module(s)")
    errs = sync_program(root, prog_id, manifest_path, modules)
    if errs:
        for err in errs:
            print(f"sync-kernels: {err}", file=sys.stderr)
        return 1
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
