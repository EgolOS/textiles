# Shared Loom Kernel Kit (`kernels/`)

Reusable, target-aware Loom 0.3.0 `template.decl` / `template.def` kernel
libraries for `peonist-ai/textiles`.

See [docs/kernel-kit.md](../docs/kernel-kit.md) for the full cross-model
inventory, hardware design boundaries, and phased migration roadmap, and
[kernels/BENCHMARKS.md](BENCHMARKS.md) for measured `gfx1151` cold-DRAM and
warm-MALL throughput/latency lookup tables across all shared kernels.

## Quickstart

List available modules and their current consumers:

```bash
python3 tools/sync-kernels.py --list
```

Plug canonical modules into a program (resolves `requires`, copies `.loom` and
any required license files into the program folder, writes `kernels.json`, and
registers paths in `model.json` `"libraries"`):

```bash
python3 tools/sync-kernels.py --init <author>/<program> motif/linear_tiled motif/rmsnorm motif/rotary
```

Sync updated kernels across all subscribed programs:

```bash
python3 tools/sync-kernels.py --sync
```

Verify zero drift (also run by `tools/check.sh`):

```bash
python3 tools/sync-kernels.py --check
```

## Authoring Rules for New Modules

1. **No model configuration baked in:** Parameterize dimensions via `index`
   arguments (`view<[%width]xbf16>`), `index.assume` specialization facts,
   `i1` feature flags, and `encoding<layout>`.
2. **Document the exact contract at the top of the file:** alignment, non-alias
   requirements, workgroup size, subgroup size (`wave32` / `wave64`), LDS byte
   budget, numerical/rounding boundaries, and supported targets.
3. **Prefer composable register-level bricks for fusible ops:** Expose inner
   `template.def` helpers that return vectors/scalars in registers (see
   `motif/rmsnorm.loom` `@normalization.rms_row_f32.values`) so callers can
   fuse epilogues without extra DRAM round-trips.
4. **Preserve multi-target dispatch:** Use `target(@rdna3)` / `target(@rdna4)`
   (or generic `device` when portable) with explicit
   `requires [#target.subgroup.size<...>]`.
5. **Pair quantized kernels with a packer and hardware test:** Any quantized
   weight format added in Phase 2+ must ship with a matching layout packer in
   `kernels/packers/` and a standalone `loom-test` / `loom-benchmark` harness
   in `kernels/tests/`.
6. **Provenance & license compliance:** Original community modules are
   `Apache-2.0`. Adapted/upstream modules must use an allowed SPDX license
   (`CONTRIBUTING.md`), carry their upstream license file, and record `upstream`
   metadata in `kernels/registry.json`.
