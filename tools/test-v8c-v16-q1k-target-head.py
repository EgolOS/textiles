#!/usr/bin/env python3
"""Static and gfx1151 GPU parity + overflow-fallback tests for the v8c & v16
0-extra-RAM Q1K-screened 262K target LM head in Quat3rnion/nemochonk.

Offline mode (default):
  Verifies kernel definitions, LDS bounds, overflow-to-exact-fallback wiring
  (Pass A nchk > 384 and Pass B nc > 1536 -> atomic ctrl[0] |= 1, ccnt[tok] = 0),
  and @llm_verify call sites for both v8c and v16.

GPU mode (--gpu, requires LOOM_BIN with loom-test on amdgpu:gfx1151):
  1) Pass A overflow fixture (>384 chunks tied at global max) on v8c and v16:
     verifies ctrl[0] == 1, ccnt[tok] == 0, deterministic across repeated runs.
  2) Pass B overflow fixture (384 chunks x 5 qualifying tokens = 1,920 > 1,536)
     on v8c and v16: verifies ctrl[0] == 1, ccnt[tok] == 0, deterministic.
  3) Normal non-overflow fixture (32 qualifying chunks x 4 tokens = 128 <= 1,536)
     on v8c and v16: verifies ctrl[0] == 0 and exact candidate collection.
"""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LLM = ROOT / "programs/Quat3rnion/nemochonk/program/llm.loom"


def extract_kernel(src: str, name: str) -> str:
    m = re.search(rf'kernel\.def export\("{re.escape(name)}"\)[\s\S]*?\n\}}\n', src)
    assert m, f"missing kernel {name}"
    return m.group(0)


def check_static(src: str):
    required = [
        "v8c_q1k_pack_x", "v8c_q1k_screen_rm", "v8c_q1k_pick_cands",
        "v8c_q1k_rescore_exact", "v8c_q4_linear_262144x3072_wmma_fb",
        "v16_q1k_pack_x", "v16_q1k_screen_rm", "v16_q1k_pick_cands",
        "v16_q1k_rescore_exact", "v16_q4_linear_262144x3072_fb",
        "v32_q1k_pack_x", "v32_q1k_screen_rm", "v32_q1k_pick_cands",
        "v32_q1k_rescore_exact", "v32_q4_linear_262144x3072_fb",
    ]
    for name in required:
        k = extract_kernel(src, name)
        m = re.search(r"%lds_sz = index\.constant (\d+) : offset", k)
        if m:
            limit = 12304 if "_q1k_" in name else 24576
            assert int(m.group(1)) <= limit, f"{name} LDS too large: {m.group(1)} > {limit}"

    for name in ("v8c_q1k_pick_cands", "v16_q1k_pick_cands", "v32_q1k_pick_cands"):
        k = extract_kernel(src, name)
        assert "%ov_a = scalar.cmpi sgt, %nchk_raw, %cap_chk : i32" in k, f"{name}: missing Pass A overflow check"
        assert "%ov_b = scalar.cmpi sgt, %nc_raw, %cap_cand : i32" in k, f"{name}: missing Pass B overflow check"
        assert "view.atomic.rmw<ori> %i1, %ctrl_v[0] {ordering = relaxed, scope = device}" in k, f"{name}: missing atomic fallback trigger"

    s_ver = src.index("command.def public @llm_verify()")
    e_ver = src.index("\ncommand.def ", s_ver + 10)
    ver = src[s_ver:e_ver]
    for call in (
        "kernel.launch @v8c_q1k_pack_x(",
        "kernel.launch @v8c_q1k_screen_rm[%v8_q1k_ctrl](",
        "kernel.launch @v8c_q1k_pick_cands[%v8_q1k_ctrl](",
        "kernel.launch @v8c_q1k_rescore_exact[%v8_q1k_ctrl](",
        "kernel.launch @v8c_q4_linear_262144x3072_wmma_fb[%v8_q1k_ctrl](",
        "kernel.launch @v16_q1k_pack_x(",
        "kernel.launch @v16_q1k_screen_rm[%v16_q1k_ctrl](",
        "kernel.launch @v16_q1k_pick_cands[%v16_q1k_ctrl](",
        "kernel.launch @v16_q1k_rescore_exact[%v16_q1k_ctrl](",
        "kernel.launch @v16_q4_linear_262144x3072_fb[%v16_q1k_ctrl](",
        "kernel.launch @v32_q1k_pack_x(",
        "kernel.launch @v32_q1k_screen_rm[%v32_q1k_ctrl](",
        "kernel.launch @v32_q1k_pick_cands[%v32_q1k_ctrl](",
        "kernel.launch @v32_q1k_rescore_exact[%v32_q1k_ctrl](",
        "kernel.launch @v32_q4_linear_262144x3072_fb[%v32_q1k_ctrl](",
        "kernel.launch @v16_q1k_screen_rm[%vpf_q1k_ctrl](",
        "kernel.launch @v16_q4_linear_262144x3072_fb[%vpf_q1k_ctrl](",
    ):
        assert call in ver, f"missing @llm_verify launch: {call}"
    print("OK: static v8c + v16 + v32 + vpf Q1K target head & overflow-fallback checks passed")


def _specialize_indirect(k: str, gx: int, gy: int, nt: int) -> str:
    """Replace indirect (%lc_ctrl: buffer) launch header with fixed grid for loom-test."""
    m = re.match(r"^(kernel\.def[^\n]*)\(%lc_ctrl: buffer\) \{.*?\n\} launch\(", k, re.S)
    assert m, "Expected indirect (%lc_ctrl: buffer) kernel"
    new_hdr = (
        f"{m.group(1)}() {{\n"
        f"  %nx = index.constant {gx} : index\n"
        f"  %ny = index.constant {gy} : index\n"
        f"  %nz = index.constant 1 : index\n"
        f"  %nt = index.constant {nt} : index\n"
        f"  kernel.launch.config workgroups(%nx, %ny, %nz) workgroup_size(%nt, %nz, %nz) : index\n"
        f"}} launch("
    )
    return new_hdr + k[m.end():]


def run_gpu(src: str):
    import numpy as np

    loom_test = str(Path(os.environ["LOOM_BIN"]) / "loom-test") if "LOOM_BIN" in os.environ else "loom-test"
    tmp = Path(tempfile.mkdtemp(prefix="test-q1k-ov-"))
    try:
        kernels = (
            _specialize_indirect(extract_kernel(src, "v8c_q1k_pick_cands"), 8, 1, 256)
            + "\n"
            + _specialize_indirect(extract_kernel(src, "v16_q1k_pick_cands"), 16, 1, 256)
            + "\n"
            + _specialize_indirect(extract_kernel(src, "v32_q1k_pick_cands"), 32, 1, 256)
        )
        cases = []
        for tag, nrows, kname in (("v8", 8, "v8c_q1k_pick_cands"), ("v16", 16, "v16_q1k_pick_cands"), ("v32", 32, "v32_q1k_pick_cands")):
            # Case 1: Pass A overflow (400 chunks tied at 1.0, rest 0.0)
            cmax_a = np.zeros((nrows, 2048), dtype=np.float32)
            cmax_a[:, :400] = 1.0
            cid_a = np.broadcast_to(np.arange(2048, dtype=np.int32) * 128, (nrows, 2048)).copy()
            out_a = np.full((nrows, 2048, 128), -32.0, dtype=np.float32)
            out_a[:, :400, 0] = -31.0  # 1.0 - 32.0

            # Case 2: Pass B overflow (384 chunks x 5 tokens at 1.0 -> 1920 > 1536)
            cmax_b = np.zeros((nrows, 2048), dtype=np.float32)
            cmax_b[:, :384] = 1.0
            cid_b = np.broadcast_to(np.arange(2048, dtype=np.int32) * 128, (nrows, 2048)).copy()
            out_b = np.full((nrows, 2048, 128), -32.0, dtype=np.float32)
            out_b[:, :384, :5] = -31.0  # 5 tokens per chunk = 1920 tokens

            # Case 3: Normal (32 chunks x 4 tokens at 1.0 -> 128 <= 1536)
            cmax_n = np.zeros((nrows, 2048), dtype=np.float32)
            cmax_n[:, :32] = 1.0
            cid_n = np.broadcast_to(np.arange(2048, dtype=np.int32) * 128, (nrows, 2048)).copy()
            out_n = np.full((nrows, 2048, 128), -32.0, dtype=np.float32)
            out_n[:, :32, :4] = -31.0  # 4 tokens per chunk = 128 tokens

            ctrl = np.array([0, 1, nrows, 0], dtype=np.int32)
            np.save(tmp / f"{tag}_ctrl.npy", ctrl)
            for cname, cm, ci, oo in (
                ("ova", cmax_a, cid_a, out_a),
                ("ovb", cmax_b, cid_b, out_b),
                ("ok", cmax_n, cid_n, out_n),
            ):
                np.save(tmp / f"{tag}_{cname}_cmax.npy", cm)
                np.save(tmp / f"{tag}_{cname}_cid.npy", ci)
                np.save(tmp / f"{tag}_{cname}_out.npy", oo)
                cases.append(f'''
check.case public @{tag}_{cname} {{
  %cmax = check.file.read.npy path("{tag}_{cname}_cmax.npy") : tensor<{nrows}x2048xf32>
  %cid = check.file.read.npy path("{tag}_{cname}_cid.npy") : tensor<{nrows}x2048xi32>
  %out = check.file.read.npy path("{tag}_{cname}_out.npy") : tensor<{nrows}x2048x128xf32>
  %ctrl = check.file.read.npy path("{tag}_ctrl.npy") : tensor<4xi32>
  %cids = check.generate.fill value(0) : tensor<{nrows}x1536xi32>
  %ccnt = check.generate.fill value(-1) : tensor<{nrows}xi32>
  kernel.launch @{kname}(%cmax, %cid, %out, %cids, %ccnt, %ctrl) : (tensor<{nrows}x2048xf32>, tensor<{nrows}x2048xi32>, tensor<{nrows}x2048x128xf32>, tensor<{nrows}x1536xi32>, tensor<{nrows}xi32>, tensor<4xi32>)
  check.file.write.npy value(%ctrl) path("{tag}_{cname}_ctrl_out.npy") mode(always) : tensor<4xi32>
  check.file.write.npy value(%ccnt) path("{tag}_{cname}_ccnt_out.npy") mode(always) : tensor<{nrows}xi32>
  check.file.write.npy value(%cids) path("{tag}_{cname}_cids_out.npy") mode(always) : tensor<{nrows}x1536xi32>
  check.return
}}
''')

        ir_path = tmp / "test_q1k_ov.loom"
        ir_path.write_text(kernels + "\n".join(cases))
        # Run twice to verify deterministic repeatability!
        prev = {}
        for rep in range(2):
            subprocess.run(
                [loom_test, str(ir_path), "--device=amdgpu", "--target=amdgpu:gfx1151", f"--file-output-root={tmp}"],
                cwd=tmp, check=True, stdout=subprocess.PIPE,
            )
            for tag, nrows in (("v8", 8), ("v16", 16), ("v32", 32)):
                for cname in ("ova", "ovb", "ok"):
                    ctrl_o = np.load(tmp / f"{tag}_{cname}_ctrl_out.npy")
                    ccnt_o = np.load(tmp / f"{tag}_{cname}_ccnt_out.npy")
                    if cname in ("ova", "ovb"):
                        assert int(ctrl_o[0]) == 1, f"{tag}_{cname} rep={rep}: expected ctrl[0]=1, got {ctrl_o}"
                        assert np.all(ccnt_o == 0), f"{tag}_{cname} rep={rep}: expected all ccnt=0, got {ccnt_o}"
                    else:
                        assert int(ctrl_o[0]) == 0, f"{tag}_{cname} rep={rep}: expected ctrl[0]=0, got {ctrl_o}"
                        assert np.all(ccnt_o == 128), f"{tag}_{cname} rep={rep}: expected all ccnt=128, got {ccnt_o}"
                        cids_o = np.load(tmp / f"{tag}_{cname}_cids_out.npy")
                        want = sorted([c * 128 + j for c in range(32) for j in range(4)])
                        for r in range(nrows):
                            got = sorted(int(x) for x in cids_o[r, :128])
                            assert got == want, f"{tag}_{cname} row {r} mismatch"
                    key = f"{tag}_{cname}"
                    if rep == 0:
                        prev[key] = (ctrl_o.copy(), ccnt_o.copy())
                    else:
                        assert np.array_equal(prev[key][0], ctrl_o) and np.array_equal(prev[key][1], ccnt_o)
        print("OK: gfx1151 GPU Pass A overflow, Pass B overflow, and normal selection checks passed (2x deterministic) on v8c + v16 + v32!")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=LLM)
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args()
    src = args.source.read_text()
    check_static(src)
    if args.gpu:
        run_gpu(src)


if __name__ == "__main__":
    main()
