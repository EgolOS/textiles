# Verification, Benchmarking & Release Hygiene

Operational verification and release checklist for Loom programs submitted to
`peonist-ai/textiles`. Read alongside [docs/program-guide.md](program-guide.md)
(package setup and basic Halogen tests) and [CONTRIBUTING.md](../CONTRIBUTING.md)
(submission rules and performance PR policy).

## 1. Offline IR & Kernel Checks (`loom-opt`, `loom-test`, `loom-benchmark`)

- **IR compile check:**
  ```bash
  loom-opt program/llm.loom --output=/dev/null
  ```
  Always pass `--output=` (not `-o`).
- **Offline VGPR spill check (CPU, no GPU required):**
  Pipe two invocations (do not combine `--pipeline` and `--pass` in one call):
  ```bash
  loom-opt kernel.loom --pipeline=default \
    | loom-opt --pass=low-materialize-allocation \
    | grep -c scratch_
  ```
- **Hardware `check.case` kernel tests (`loom-test --device=amdgpu`):**
  - Always pass `--device=amdgpu` with `=`.
  - Launch kernels directly inside `check.case` (do not wrap in `command.def ... -> (...)`).
  - Load inputs via `check.file.read.npy` (save `np.int8` for `i8` buffers — not `uint8`, `np.int32` for `i32`, `np.float32` for `f32`).
  - Use `check.literal value(N) : index|offset` instead of `index.constant`, and assert outputs with `check.expect.bitwise`.
- **Microbenchmarks (`loom-benchmark`):**
  - Declare `check.benchmark<@case> @b {}` outside `check.case` and do not pass `--print-summary`.
  - Always specify `--measure=dispatch_complete` (cases using `check.file.read.npy` silently fall back to `case_end_to_end` under `auto`).
  - Use `--input-ring-count=3` for cold-DRAM measurements (`1` for hot-cache reuse):
    ```bash
    loom-benchmark test.loom --device=amdgpu --target=amdgpu:gfx1151 \
      --measure=dispatch_complete --batch-size=16 --input-ring-count=3 \
      --output=results.json
    ```
  - Read per-dispatch median latency from `data["work_items"][i]["measurement"]["batch_timing_ns"]["p50"] / 1000.0 / batch_size`.
- **Check CPU/PPT contention before recording Strix Halo throughput.** Unified LPDDR5X bandwidth and APU PPT power are shared between CPU and GPU; a concurrent multi-core CPU workload (such as a weight packer) can silently throttle GPU benchmarks by 20–25%. Verify idle CPU load and PPT headroom before logging official numbers.

## 2. Stock Halogen Admission & Preset Defaults

- **Target stock `halogen-flash-server:0.27.0` without memory wrappers.** Shipped packages must run under `tools/install.py` and stock `ghcr.io/peonist-ai/halogen-flash-server:0.27.0` without a custom `--memory_bytes` launcher.
- **Fit inside the default `110,000,000,000`-byte pool with elastic KV headroom.** Leave ~2.0–2.5 GB below `110 GB` for working set and elastic KV pages (models that pass startup residency checks can still fail completion admission with HTTP 400 if elastic KV headroom is exhausted). Stream tail weights via `experimental.hal.file.read_indirect` into `host_storage` if needed, and verify real completion requests — not just `/v1/models` startup. Note that `loom-opt` DCE strips unused `command.parameter` bindings, so admission probes must reference bound tensors.
- **Package-native mode:** omit `tokenizer_config.json` from the staged Loom package directory (keep only `tokenizer.json`) so Halogen delegates chat, reasoning, and tool parsing to `control.loom`, and set `rows >= 2`.
- **Keep 64 GB memory-saving tiers opt-in.** Aggressive or sub-4-bit MoE tiers may be published as separate 64 GB options when quality-gated, but 128 GB default/recommended presets must keep full-precision or 4-bit flagship quality and throughput.
- **Keep speculative vocabulary shortlists and full logits readback opt-in (`false` by default).** Default `chat` presets must evaluate the full model vocabulary and leave `llm.logits = false` unless explicitly requested.
- **Schema-typed XML tool parsing (`control.loom`):** translate model-specific XML calls into Qwen3 XML in a pure-IR helper (testable offline via `loom-test`) and delegate `@parse_tools` to host `import("tools") @parse_xml(%schemas, %xml, %truncated)`. Do not hard-quote all arguments as strings; verify a live mixed-type round-trip (`int`, `float`, `bool`, `array`, `object`, and leading-zero numeric `string` such as `"01234"`).

## 3. Prefix & Disk Cache Verification

Before opening a PR for any program that supports prefix caching, verify end-to-end RAM and disk caching:

1. Confirm `prefix_cache_capacity >= 2` in `model.json` and exact cache geometry in `storage.loom`.
2. Mount a private `0700` host directory read-write (`-v "$CACHE:/cache:rw" -e HALOGEN_CACHE_DIR=/cache -e HALOGEN_CACHE_DISK_GIB=16`) and query cache counters via `GET http://127.0.0.1:<port>/cache`.
3. Run an automated sequence with prompts exceeding `prefill_capacity` (e.g., `8,192` tokens on 8K-prefill programs, `4,096` on 4K-prefill programs):
   - **Cold prompt:** `/cache` reports `disk.on: true`, `disk.persisted > 0`, and expected record size (`recurrent + carry + paged_kv_bytes_per_tok * tokens`).
   - **Repeated prompt:** RAM hit (`cached_tokens >= prefill_capacity`), exact SHA-256 response parity, `disk.hits` unchanged.
   - **Full container restart on the same `$CACHE`:** `disk.hits > 0`, `disk.restore_failed == 0`, exact bitwise SHA-256 response parity against the cold run.
   - **Multi-lane concurrent replay:** verify concurrent lanes (`initial`, `follow`, mixed with dropped reasoning, `intact`) plus a `HALOGEN_KV_SLOTS=2` check.
4. **Fork invariant for pre-stage recurrent writes:** if a stage before `@llm_advance`/`@llm_verify` commits updated recurrent state to `writer`, `@*_fork` (`reader -> writer` copy) must skip that byte sub-range on non-speculative spans (`(flags & 4) == 0`) while copying it on speculative spans (`(flags & 4) != 0`).
5. **Graph invariants for `llm.loom`:** recurrent-state kernels must index `%arena` via `@recurrent_base(%row_origins, %row_id)` (never raw lane index), warmup/prefill embed kernels must preserve vision embed paths for multimodal models, and every `command.concurrent` block must have disjoint write targets.

## 4. Benchmarking, Quality Gating & Scoped Re-Tests

- **Paired baselines on identical weights and Halogen image.** Always benchmark and evaluate against `origin/main` using identical weights and the same Halogen image tag (never compare abliterated runs against stock baselines).
- **Split independently measurable optimization tiers into distinct commits.** Mark Class C target-logit changes for explicit owner acceptance, and update `provenance.json` `reported.commit` to the actual measured code commit in a final metadata commit.
- **Gate every weight quantization change with live quality metrics.** Measure end-to-end live GPU decode-path perplexity delta (`ΔPPL`), Top-1/Top-5 agreement, and top-k KL divergence (median / mean / p95) against the stock checkpoint before adopting any bitwidth or format change.
- **Scope follow-up re-tests to affected paths.** After a rebase or targeted fix, map which kernels or execution paths changed and re-run only the tests and benchmarks covering those paths, carrying forward paired measurements for untouched paths instead of repeating full unaffected suites.
- **Prefill needle retrieval on reasoning models:** use `max_tokens >= 96` so reasoning boilerplate does not truncate the passkey.
- **BetterBench concurrency sweeps:** configure `rows >= 4`, `max_sessions >= 4`, and `HALOGEN_KV_SLOTS=4` (`HALOGEN_KV_SLOTS=2` causes queue timeouts at C4/C8 on ~30 tok/s models). Note that `--quick` reduces single-stream passes but still runs full prefill and concurrency sweeps.

## 5. Hugging Face Prepared Weights & PR Release Checklist

- **Keep Hugging Face prepared-weight repos weights-only.** Upload only `parameter/*.safetensors`, `LICENSE`, and `README.md` (linking directly to `https://github.com/peonist-ai/textiles/tree/main/programs/<author>/<program>`). Do not upload `program/*.loom`, `model.json`, `provenance.json`, `weights.loom`, `llm_config.json`, or `tokenizer*.json` to Hugging Face.
- **HF YAML frontmatter:** set `license_link` to a full `https://...` URL (relative filenames fail Hub commit validation).
- **Fresh-destination repack docs (`README.md`):** show `cp -a programs/<author>/<program> /path/to/served` before running any local packer so `model.json`, `llm_config.json`, `weights.loom`, `tokenizer.json`, and `program/` are present, and verify startup from a fresh copy.
- **Publicly verifiable provenance and MIT notices:** never cite private or non-public repository URLs in `provenance.json` `derived_from` (pin the public upstream commit instead). Copy required upstream MIT `LICENSE` files into the program folder and declare them plus adapted starter files in `third_party_files`.
- **Installer and CI checks:**
  - Before creating a PR or pushing new work, run `git fetch origin main` and cut a fresh branch from `origin/main` rather than stacking onto a merged branch.
  - If adding a program supported by `tools/install.py`, register it in `tools/install.py`, add coverage in `tools/test-install.sh`, and run `bash tools/test-install.sh`.
  - Run `bash tools/check.sh` and `python3 tools/test-index.py` (plus any program-specific offline unit tests under `tools/`) before opening the PR.
  - `peonist-ai/textiles` uses merge commits (`gh pr merge <num> --merge`) so measured `reported.commit` SHAs remain in `main`.
