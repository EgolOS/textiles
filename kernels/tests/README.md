# Standalone Kernel Verification & Microbench Harness (`kernels/tests/`)

Phase 2+ workspace for per-module hardware parity (`loom-test`) and isolated
kernel timing (`loom-benchmark`) suites.

## Standard Verification Contract (`gfx1151`)

Every shared kernel module added under `kernels/` should provide:

1. **Bitwise / tolerance parity (`loom-test --device=amdgpu`):**
   - Standalone `check.case` launching the template wrapper directly with
     NumPy `.npy` inputs (`np.int8` for `i8`, `np.int32` for `i32`,
     `np.float32` for `f32`) and `check.expect.bitwise` / tolerance assertions.
   - Multi-regime coverage when applicable (`T=1`, `T=2..4` `_mt`, `T=5..16`
     WMMA16, `T>=32` prefill).
2. **Isolated latency & bandwidth (`loom-benchmark`):**
   - `check.benchmark<@case>` run with:
     ```bash
     loom-benchmark <test>.loom --device=amdgpu --target=amdgpu:gfx1151 \
       --measure=dispatch_complete --batch-size=16 --input-ring-count=3 \
       --output=results.json
     ```
   - Cold-DRAM measurements use `--input-ring-count=3`; MALL-hot reuse checks
     use `--input-ring-count=1`.
3. **Live Halogen gate for promoted changes:**
   - Isolated microbench wins must still be validated live in
     `halogen-flash-server` on at least one consuming program before updating a
     shared kernel, scoping re-tests to the execution paths actually touched.
