#!/usr/bin/env python3
"""StrideKV (arXiv:2612.35527v1) patcher for NemoChonk Loom IR.

Implements two complementary tiers on top of origin/main:
  - Tier 1 (100% lossless on target): Reuses Step 0's top-2048 drafter indices
    across chained MTP steps 1..4 in `@llm_mtp_propose` (p1 path), moving the
    4 lowest-scoring entries to slots [2044..2047] in Step 0 and patching each
    newly drafted position into the tail on Steps 1..4 (skipping iw2/qnorm/q/w
    and full-context `dsa1_carry_score_r_g` + `dsa1_select_k_g`).
  - Tier 2 (batch-synchronized periodic target reuse): Caches per-row top-2048
    indices for all 8 target DSA layers inside the recurrent slot tail
    (+65,792 B/slot -> 40,108,288 B), placing the 8 lowest-scoring indices at
    [2040..2047] so attention sinks, local context, and high-score needles are
    never evicted. On synchronized reuse epochs (`stride` >= 2), `dsa*c_score`
    and `dsa*c_select_k` early-exit across all active spans and `@stridekv_post_*`
    reuses the cached indices while appending the newly generated recent tokens
    `[anchor_pos + 1 .. pos_k]`. Validated by a 128-bit content fingerprint of
    Layer 0's Q8_0 index key at `anchor_pos` + `max_lag` guard for 100% safety
    across checkpoint forks, slot reuse, and speculative rollbacks.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re

OLD_RECURRENT_BYTES = 40042496
STRIDE_EXTRA_BYTES = 65792  # 256 B header + 8 * 8192 B indices
NEW_RECURRENT_BYTES = OLD_RECURRENT_BYTES + STRIDE_EXTRA_BYTES  # 40108288
OLD_FORK_VECS = OLD_RECURRENT_BYTES // 16  # 2502656
NEW_FORK_VECS = NEW_RECURRENT_BYTES // 16  # 2506768

# @recurrent_base returns (writer - 8704), so biased offset of byte 0 of our
# tail region is 8704 + 40042496 = 40051200 (256-byte aligned).
HDR_BIASED = 8704 + OLD_RECURRENT_BYTES       # 40051200
CACHE_BIASED = HDR_BIASED + 256               # 40051456
MAGIC = 1398034980                            # "STRD"

LAYER_TUPLES = [
    (0, "90o", "93", "94"),
    (1, "102o", "105", "106"),
    (2, "114o", "117", "118"),
    (3, "126o", "129", "130"),
    (4, "138o", "141", "142"),
    (5, "150o", "153", "154"),
    (6, "162o", "165", "166"),
    (7, "174o", "177", "178"),
]


def gen_tier1_kernels() -> str:
    """Emit @stridekv_mtp_prep_1 and @stridekv_mtp_patch_1."""
    return """
// [stridekv-tier1] Move the 4 lowest-scoring entries of Step 0's top-2048
// drafter indices into slots [2044..2047] so Steps 1..4 can patch newly
// drafted positions without evicting attention sinks, local context, or needles.
kernel.def export("stridekv_mtp_prep_1") @stridekv_mtp_prep_1() {
  %c1 = index.constant 1 : index
  %wg = index.constant 256 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%wg, %c1, %c1) : index
} launch(%pos: buffer, %scores: buffer, %indices: buffer, %gate: buffer) {
  %o0 = index.constant 0 : offset
  %gv = buffer.view %gate[%o0] : buffer -> view<1xi32>
  %g = view.load %gv[0] : view<1xi32> -> i32
  %z32 = scalar.constant 0 : i32
  %go0 = scalar.cmpi ne, %g, %z32 : i32
  %pv = buffer.view %pos[%o0] : buffer -> view<1xi32>
  %p = view.load %pv[0] : view<1xi32> -> i32
  %c2048_32 = scalar.constant 2048 : i32
  %is_sp = scalar.cmpi sge, %p, %c2048_32 : i32
  %run = scalar.andi %go0, %is_sp : i1
  scf.if %run {
    %lds_b = index.constant 16384 : offset
    %lds = buffer.alloca<workgroup> align(16) %lds_b : buffer
    %o_sc = index.constant 8192 : offset
    %lds_id = buffer.view %lds[%o0] : buffer -> view<2048xi32>
    %lds_sc = buffer.view %lds[%o_sc] : buffer -> view<2048xf32>
    %iv = buffer.view %indices[%o0] : buffer -> view<1x2048xi32>
    %sv = buffer.view %scores[%o0] : buffer -> view<1x1048576xf32>
    %tid = kernel.workitem.id<x> : index
    %i0 = index.constant 0 : index
    %i1 = index.constant 1 : index
    %i4 = index.constant 4 : index
    %i8 = index.constant 8 : index
    %i256 = index.constant 256 : index
    %i2048 = index.constant 2048 : index
    %c0_32 = scalar.constant 0 : i32
    %max_id = scalar.constant 1048575 : i32
    %big_f = scalar.constant 3.4028234e38 : f32
    %ninf_f = scalar.constant -3.4028234e38 : f32
    scf.for %t = [%i0 to %i8 step %i1] {
      %off_j = index.mul %t, %i256 : index
      %j = index.add %tid, %off_j : index
      %jb = index.assume %j [range(%j, 0, 2047)] : index
      %id = view.load %iv[0, %jb] : view<1x2048xi32> -> i32
      %valid = scalar.cmpi sge, %id, %c0_32 : i32
      %cl0 = scalar.maxsi %id, %c0_32 : i32
      %cl1 = scalar.minsi %cl0, %max_id : i32
      %clb = scalar.assume %cl1 [range(%cl1, 0, 1048575)] : i32
      %idi = index.cast %clb : i32 to index
      %raw_sc = view.load %sv[0, %idi] : view<1x1048576xf32> -> f32
      %sc = scf.select %valid, %raw_sc, %big_f : f32
      view.store %id, %lds_id[%jb] : i32, view<2048xi32>
      view.store %sc, %lds_sc[%jb] : f32, view<2048xf32>
    }
    kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    %is_t0 = index.cmp eq, %tid, %i0 : index
    scf.for %it = [%i0 to %i4 step %i1] {
      %lim = index.sub %i2048, %it : index
      %last = index.sub %lim, %i1 : index
      %lastb = index.assume %last [range(%last, 2040, 2047)] : index
      %loc_neg, %loc_j = scf.for %t = [%i0 to %i8 step %i1](%best_n = %ninf_f : f32, %best_j = %c2048_32 : i32) -> (f32, i32) {
        %off_j = index.mul %t, %i256 : index
        %j = index.add %tid, %off_j : index
        %in_l = index.cmp ult, %j, %lim : index
        %nb, %nj = scf.if %in_l -> (f32, i32) {
          %jb = index.assume %j [range(%j, 0, 2047)] : index
          %sc = view.load %lds_sc[%jb] : view<2048xf32> -> f32
          %nsc = scalar.negf %sc : f32
          %better = scalar.cmpf ogt, %nsc, %best_n : f32
          %j32 = index.cast %jb : index to i32
          %r_n = scf.select %better, %nsc, %best_n : f32
          %r_j = scf.select %better, %j32, %best_j : i32
          scf.yield %r_n, %r_j : f32, i32
        } else {
          scf.yield %best_n, %best_j : f32, i32
        }
        scf.yield %nb, %nj : f32, i32
      }
      %gmax = kernel.workgroup.reduce<maxnumf> %loc_neg : f32
      %eq_g = scalar.cmpf oeq, %loc_neg, %gmax : f32
      %cand = scf.select %eq_g, %loc_j, %c2048_32 : i32
      %win32 = kernel.workgroup.reduce<minsi> %cand : i32
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      scf.if %is_t0 {
        %ok_w = scalar.cmpi slt, %win32, %c2048_32 : i32
        scf.if %ok_w {
          %wcl = scalar.maxsi %win32, %c0_32 : i32
          %wb = scalar.assume %wcl [range(%wcl, 0, 2047)] : i32
          %wi = index.cast %wb : i32 to index
          %id_w = view.load %lds_id[%wi] : view<2048xi32> -> i32
          %sc_w = view.load %lds_sc[%wi] : view<2048xf32> -> f32
          %id_l = view.load %lds_id[%lastb] : view<2048xi32> -> i32
          %sc_l = view.load %lds_sc[%lastb] : view<2048xf32> -> f32
          view.store %id_l, %lds_id[%wi] : i32, view<2048xi32>
          view.store %sc_l, %lds_sc[%wi] : f32, view<2048xf32>
          view.store %id_w, %lds_id[%lastb] : i32, view<2048xi32>
          view.store %sc_w, %lds_sc[%lastb] : f32, view<2048xf32>
        }
      }
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
    }
    scf.for %t = [%i0 to %i8 step %i1] {
      %off_j = index.mul %t, %i256 : index
      %j = index.add %tid, %off_j : index
      %jb = index.assume %j [range(%j, 0, 2047)] : index
      %id = view.load %lds_id[%jb] : view<2048xi32> -> i32
      view.store %id, %iv[0, %jb] : i32, view<1x2048xi32>
    }
  }
  kernel.return
}

// [stridekv-tier1] Detect draft chains crossing position 2048 (Step 0 started at 2044..2047).
// When crossing (p >= 2048 && p - step_k < 2048), cross_go = 1 runs exact full indexer refresh
// (preserving recent positions 2044..2047) and patch_go = 0 skips tail patching.
// Otherwise cross_go = 0 skips qnorm/q/weights/score/select_k and patch_go = 1 appends/patches.
kernel.def export("stridekv_mtp_cross_gate_1") @stridekv_mtp_cross_gate_1() {
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
} launch(%pos: buffer, %gate: buffer, %step_k: index, %cross_go: buffer, %patch_go: buffer) {
  %o0 = index.constant 0 : offset
  %gv = buffer.view %gate[%o0] : buffer -> view<1xi32>
  %cgv = buffer.view %cross_go[%o0] : buffer -> view<1xi32>
  %pgv = buffer.view %patch_go[%o0] : buffer -> view<1xi32>
  %g = view.load %gv[0] : view<1xi32> -> i32
  %z32 = scalar.constant 0 : i32
  %c1_32 = scalar.constant 1 : i32
  %go = scalar.cmpi ne, %g, %z32 : i32
  scf.if %go {
    %pv = buffer.view %pos[%o0] : buffer -> view<1xi32>
    %p = view.load %pv[0] : view<1xi32> -> i32
    %k32 = index.cast %step_k : index to i32
    %p0 = scalar.subi %p, %k32 : i32
    %c2048 = scalar.constant 2048 : i32
    %p_ge = scalar.cmpi sge, %p, %c2048 : i32
    %p0_lt = scalar.cmpi slt, %p0, %c2048 : i32
    %cross = scalar.andi %p_ge, %p0_lt : i1
    %cv = scf.select %cross, %c1_32, %z32 : i32
    %pv_o = scf.select %cross, %z32, %c1_32 : i32
    view.store %cv, %cgv[0] : i32, view<1xi32>
    view.store %pv_o, %pgv[0] : i32, view<1xi32>
  } else {
    view.store %z32, %cgv[0] : i32, view<1xi32>
    view.store %z32, %pgv[0] : i32, view<1xi32>
  }
  kernel.return
}

// [stridekv-tier1] Patch newly drafted position into %p1_idx on MTP Steps 1..4.
kernel.def export("stridekv_mtp_patch_1") @stridekv_mtp_patch_1() {
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
} launch(%pos: buffer, %indices: buffer, %gate: buffer, %step_k: index) {
  %o0 = index.constant 0 : offset
  %gv = buffer.view %gate[%o0] : buffer -> view<1xi32>
  %g = view.load %gv[0] : view<1xi32> -> i32
  %z32 = scalar.constant 0 : i32
  %go = scalar.cmpi ne, %g, %z32 : i32
  scf.if %go {
    %pv = buffer.view %pos[%o0] : buffer -> view<1xi32>
    %p = view.load %pv[0] : view<1xi32> -> i32
    %ok = scalar.cmpi sge, %p, %z32 : i32
    scf.if %ok {
      %iv = buffer.view %indices[%o0] : buffer -> view<1x2048xi32>
      %c2048_32 = scalar.constant 2048 : i32
      %small = scalar.cmpi slt, %p, %c2048_32 : i32
      %i2048 = index.constant 2048 : index
      %tail = index.sub %i2048, %step_k : index
      %pb = scalar.assume %p [range(%p, 0, 1048575)] : i32
      %pi = index.cast %pb : i32 to index
      %slot_raw = scf.select %small, %pi, %tail : index
      %slot = index.assume %slot_raw [range(%slot_raw, 0, 2047)] : index
      view.store %p, %iv[0, %slot] : i32, view<1x2048xi32>
    }
  }
  kernel.return
}
"""


def gen_tier2_batched_kernels(tag: str, max_tok: int, max_sp: int, pm_len: int, stride: int, max_lag: int) -> str:
    """Emit @stridekv_plan_{tag} and @stridekv_post_{tag} for v8c / v16c / v32c."""
    ll_base = 2 + max_sp
    pc_hi = 2 + max_sp - 1
    ll_hi = ll_base + max_sp - 1
    return f"""
// [stridekv-tier2] Batch-synchronized periodic reuse planner for v{tag} (stride={stride}, max_lag={max_lag}).
kernel.def export("stridekv_plan_{tag}") @stridekv_plan_{tag}() {{
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
}} launch(%origins: buffer, %meta: buffer, %pm_in: buffer, %pos_in: buffer, %arena: buffer, %l0_io: offset, %dsa_pm: buffer, %dsa_pos: buffer, %skv_flags: buffer) {{
  %o0 = index.constant 0 : offset
  %o16 = index.constant 16 : offset
  %pm = buffer.view %pm_in[%o0] : buffer -> view<{pm_len}xi32>
  %dpm = buffer.view %dsa_pm[%o0] : buffer -> view<{pm_len}xi32>
  %pin = buffer.view %pos_in[%o0] : buffer -> view<{max_tok}xi32>
  %dpos = buffer.view %dsa_pos[%o0] : buffer -> view<{max_tok}xi32>
  %recs = buffer.view %meta[%o16] : buffer -> view<{max_sp}x9xi32>
  %fl = buffer.view %skv_flags[%o0] : buffer -> view<{max_sp}x2xi32>
  %k_i32 = buffer.view %arena[%l0_io] : buffer -> view<33554432x32xi32>

  %i0 = index.constant 0 : index
  %i1 = index.constant 1 : index
  %i2 = index.constant 2 : index
  %i_ll = index.constant {ll_base} : index
  %i_sp = index.constant {max_sp} : index
  %i_tok = index.constant {max_tok} : index
  %i_pm = index.constant {pm_len} : index
  %z32 = scalar.constant 0 : i32
  %c1_32 = scalar.constant 1 : i32
  %c2_32 = scalar.constant 2 : i32
  %neg1 = scalar.constant -1 : i32
  %c2048 = scalar.constant 2048 : i32
  %c_maxsp = scalar.constant {max_sp} : i32
  %c_stride_lim = scalar.constant {stride - 1} : i32
  %c_maxlag = scalar.constant {max_lag} : i32
  %c_magic = scalar.constant {MAGIC} : i32
  %hdr_biased = index.constant {HDR_BIASED} : offset

  // Initialize outputs
  scf.for %j = [%i0 to %i_pm step %i1] {{
    view.store %z32, %dpm[%j] : i32, view<{pm_len}xi32>
  }}
  scf.for %j = [%i0 to %i_tok step %i1] {{
    view.store %neg1, %dpos[%j] : i32, view<{max_tok}xi32>
  }}
  scf.for %s = [%i0 to %i_sp step %i1] {{
    view.store %z32, %fl[%s, 0] : i32, view<{max_sp}x2xi32>
    view.store %z32, %fl[%s, 1] : i32, view<{max_sp}x2xi32>
  }}

  %nlive = view.load %pm[0] : view<{pm_len}xi32> -> i32
  %sc_raw = view.load %pm[1] : view<{pm_len}xi32> -> i32
  %sc_cl0 = scalar.maxsi %sc_raw, %z32 : i32
  %sc32 = scalar.minsi %sc_cl0, %c_maxsp : i32
  view.store %sc32, %dpm[1] : i32, view<{pm_len}xi32>
  %scb = scalar.assume %sc32 [range(%sc32, 0, {max_sp})] : i32
  %sc = index.cast %scb : i32 to index

  // Private scratch for pass 1 -> pass 2
  %elig_b = index.constant {max_sp * 16} : offset
  %priv = buffer.alloca<private> align(16) %elig_b : buffer
  %pv = buffer.view %priv[%o0] : buffer -> view<{max_sp}x4xi32>

  // Pass 1: check each span's cache eligibility & detect batch-sync trigger
  %batch_force = scf.for %s = [%i0 to %sc step %i1](%bf = %z32 : i32) -> (i32) {{
    %sb = index.assume %s [range(%s, 0, {max_sp - 1})] : index
    %pc_i = index.add %i2, %sb : index
    %ll_i = index.add %i_ll, %sb : index
    %pcb = index.assume %pc_i [range(%pc_i, 2, {pc_hi})] : index
    %llb = index.assume %ll_i [range(%ll_i, {ll_base}, {ll_hi})] : index
    %pcur = view.load %pm[%pcb] : view<{pm_len}xi32> -> i32
    %llen = view.load %pm[%llb] : view<{pm_len}xi32> -> i32
    view.store %pcur, %dpm[%pcb] : i32, view<{pm_len}xi32>
    view.store %z32, %pv[%sb, 0] : i32, view<{max_sp}x4xi32>
    view.store %z32, %pv[%sb, 1] : i32, view<{max_sp}x4xi32>
    view.store %z32, %pv[%sb, 2] : i32, view<{max_sp}x4xi32>
    view.store %z32, %pv[%sb, 3] : i32, view<{max_sp}x4xi32>

    %has_t = scalar.cmpi sgt, %llen, %z32 : i32
    %nbf = scf.if %has_t -> (i32) {{
      %start32 = view.load %recs[%sb, 1] : view<{max_sp}x9xi32> -> i32
      %row32 = view.load %recs[%sb, 3] : view<{max_sp}x9xi32> -> i32
      %end0 = scalar.addi %start32, %llen : i32
      %max_p = scalar.subi %end0, %c1_32 : i32
      %is_sp = scalar.cmpi sge, %max_p, %c2048 : i32
      %en_st = scalar.cmpi sgt, %c_stride_lim, %z32 : i32
      %chk = scalar.andi %is_sp, %en_st : i1
      %nbf2 = scf.if %chk -> (i32) {{
        %rowb = scalar.assume %row32 [range(%row32, 0, 15)] : i32
        %row_id = index.cast %rowb : i32 to index
        %rbase = func.call @recurrent_base(%origins, %row_id) : (buffer, index) -> (offset)
        %hoff = index.add %rbase, %hdr_biased : offset
        %hdr = buffer.view %arena[%hoff] : buffer -> view<8xi32>
        %mag = view.load %hdr[0] : view<8xi32> -> i32
        %anc = view.load %hdr[1] : view<8xi32> -> i32
        %strk = view.load %hdr[2] : view<8xi32> -> i32
        %fp0 = view.load %hdr[3] : view<8xi32> -> i32
        %fp1 = view.load %hdr[4] : view<8xi32> -> i32
        %fp2 = view.load %hdr[5] : view<8xi32> -> i32
        %fp3 = view.load %hdr[6] : view<8xi32> -> i32

        %ok_m = scalar.cmpi eq, %mag, %c_magic : i32
        %ok_a0 = scalar.cmpi sge, %anc, %c2048 : i32
        %ok_a1 = scalar.cmpi slt, %anc, %start32 : i32
        %lag = scalar.subi %max_p, %anc : i32
        %ok_l0 = scalar.cmpi sge, %lag, %c1_32 : i32
        %ok_l1 = scalar.cmpi sle, %lag, %c_maxlag : i32
        %ok0 = scalar.andi %ok_m, %ok_a0 : i1
        %ok1 = scalar.andi %ok0, %ok_a1 : i1
        %ok2 = scalar.andi %ok1, %ok_l0 : i1
        %ok3 = scalar.andi %ok2, %ok_l1 : i1
        %nbf3 = scf.if %ok3 -> (i32) {{
          %anc_b = scalar.assume %anc [range(%anc, 2048, 1048575)] : i32
          %anc_i = index.cast %anc_b : i32 to index
          %kv_at = func.call @kv_map(%origins, %row_id) : (buffer, index) -> (offset)
          %kv_r = func.call @kv_row(%origins, %kv_at, %anc_i) : (buffer, offset, index) -> (index)
          %k0 = view.load %k_i32[%kv_r, 0] : view<33554432x32xi32> -> i32
          %k1 = view.load %k_i32[%kv_r, 1] : view<33554432x32xi32> -> i32
          %k2 = view.load %k_i32[%kv_r, 2] : view<33554432x32xi32> -> i32
          %k3 = view.load %k_i32[%kv_r, 3] : view<33554432x32xi32> -> i32
          %e0 = scalar.cmpi eq, %k0, %fp0 : i32
          %e1 = scalar.cmpi eq, %k1, %fp1 : i32
          %e2 = scalar.cmpi eq, %k2, %fp2 : i32
          %e3 = scalar.cmpi eq, %k3, %fp3 : i32
          %e01 = scalar.andi %e0, %e1 : i1
          %e23 = scalar.andi %e2, %e3 : i1
          %fp_ok = scalar.andi %e01, %e23 : i1
          %nbf4 = scf.if %fp_ok -> (i32) {{
            %can_r = scalar.cmpi slt, %strk, %c_stride_lim : i32
            scf.if %can_r {{
              view.store %c1_32, %pv[%sb, 0] : i32, view<{max_sp}x4xi32>
              view.store %anc, %pv[%sb, 1] : i32, view<{max_sp}x4xi32>
              view.store %strk, %pv[%sb, 2] : i32, view<{max_sp}x4xi32>
            }}
            %tr = scf.select %can_r, %bf, %c1_32 : i32
            scf.yield %tr : i32
          }} else {{
            scf.yield %bf : i32
          }}
          scf.yield %nbf4 : i32
        }} else {{
          scf.yield %bf : i32
        }}
        scf.yield %nbf3 : i32
      }} else {{
        scf.yield %bf : i32
      }}
      scf.yield %nbf2 : i32
    }} else {{
      scf.yield %bf : i32
    }}
    scf.yield %nbf : i32
  }}

  // Pass 2: finalize per-span REUSE vs RETRIEVE & build dsa_pm / dsa_pos
  %bf_is0 = scalar.cmpi eq, %batch_force, %z32 : i32
  %any_ret = scf.for %s = [%i0 to %sc step %i1](%ar = %z32 : i32) -> (i32) {{
    %sb = index.assume %s [range(%s, 0, {max_sp - 1})] : index
    %pc_i = index.add %i2, %sb : index
    %ll_i = index.add %i_ll, %sb : index
    %pcb = index.assume %pc_i [range(%pc_i, 2, {pc_hi})] : index
    %llb = index.assume %ll_i [range(%ll_i, {ll_base}, {ll_hi})] : index
    %pcur = view.load %pm[%pcb] : view<{pm_len}xi32> -> i32
    %llen = view.load %pm[%llb] : view<{pm_len}xi32> -> i32
    %has_t = scalar.cmpi sgt, %llen, %z32 : i32
    %nar = scf.if %has_t -> (i32) {{
      %start32 = view.load %recs[%sb, 1] : view<{max_sp}x9xi32> -> i32
      %row32 = view.load %recs[%sb, 3] : view<{max_sp}x9xi32> -> i32
      %rowb = scalar.assume %row32 [range(%row32, 0, 15)] : i32
      %row_id = index.cast %rowb : i32 to index
      %rbase = func.call @recurrent_base(%origins, %row_id) : (buffer, index) -> (offset)
      %hoff = index.add %rbase, %hdr_biased : offset
      %hdr = buffer.view %arena[%hoff] : buffer -> view<8xi32>
      %end0 = scalar.addi %start32, %llen : i32
      %max_p = scalar.subi %end0, %c1_32 : i32
      %is_sp = scalar.cmpi sge, %max_p, %c2048 : i32
      %pcurb = scalar.assume %pcur [range(%pcur, 0, {max_tok - 1})] : i32
      %pcur_i = index.cast %pcurb : i32 to index
      %llenb = scalar.assume %llen [range(%llen, 1, 8)] : i32
      %llen_i = index.cast %llenb : i32 to index

      %nar2 = scf.if %is_sp -> (i32) {{
        %el = view.load %pv[%sb, 0] : view<{max_sp}x4xi32> -> i32
        %el_ok = scalar.cmpi ne, %el, %z32 : i32
        %do_reuse = scalar.andi %el_ok, %bf_is0 : i1
        %nar3 = scf.if %do_reuse -> (i32) {{
          %anc = view.load %pv[%sb, 1] : view<{max_sp}x4xi32> -> i32
          %strk = view.load %pv[%sb, 2] : view<{max_sp}x4xi32> -> i32
          %nstrk = scalar.addi %strk, %c1_32 : i32
          view.store %nstrk, %hdr[2] : i32, view<8xi32>
          view.store %c2_32, %fl[%sb, 0] : i32, view<{max_sp}x2xi32>
          view.store %anc, %fl[%sb, 1] : i32, view<{max_sp}x2xi32>
          scf.yield %ar : i32
        }} else {{
          // RETRIEVE
          view.store %c1_32, %fl[%sb, 0] : i32, view<{max_sp}x2xi32>
          view.store %start32, %fl[%sb, 1] : i32, view<{max_sp}x2xi32>
          view.store %llen, %dpm[%llb] : i32, view<{pm_len}xi32>
          scf.for %k = [%i0 to %llen_i step %i1] {{
            %ti = index.add %pcur_i, %k : index
            %tb = index.assume %ti [range(%ti, 0, {max_tok - 1})] : index
            %pv_k = view.load %pin[%tb] : view<{max_tok}xi32> -> i32
            view.store %pv_k, %dpos[%tb] : i32, view<{max_tok}xi32>
          }}
          scf.yield %c1_32 : i32
        }}
        scf.yield %nar3 : i32
      }} else {{
        // Short (< 2048): invalidate stale magic and run standard small select_k
        view.store %z32, %hdr[0] : i32, view<8xi32>
        view.store %llen, %dpm[%llb] : i32, view<{pm_len}xi32>
        scf.for %k = [%i0 to %llen_i step %i1] {{
          %ti = index.add %pcur_i, %k : index
          %tb = index.assume %ti [range(%ti, 0, {max_tok - 1})] : index
          %pv_k = view.load %pin[%tb] : view<{max_tok}xi32> -> i32
          view.store %pv_k, %dpos[%tb] : i32, view<{max_tok}xi32>
        }}
        scf.yield %c1_32 : i32
      }}
      scf.yield %nar2 : i32
    }} else {{
      scf.yield %ar : i32
    }}
    scf.yield %nar : i32
  }}

  %has_ret = scalar.cmpi ne, %any_ret, %z32 : i32
  %dnl = scf.select %has_ret, %nlive, %z32 : i32
  view.store %dnl, %dpm[0] : i32, view<{pm_len}xi32>
  kernel.return
}}

// [stridekv-tier2] Save anchor top-2048 (with 8 lowest-scoring at [2040..2047]) on RETRIEVE,
// or materialize cached indices + recent tokens [anchor+1..pos_k] on REUSE.
kernel.def export("stridekv_post_{tag}") @stridekv_post_{tag}() {{
  %gx = index.constant {max_sp} : index
  %wg = index.constant 256 : index
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%gx, %c1, %c1) workgroup_size(%wg, %c1, %c1) : index
}} launch(%origins: buffer, %meta: buffer, %pm_in: buffer, %pos_in: buffer, %skv_flags: buffer, %scores: buffer, %indices: buffer, %arena: buffer, %l0_io: offset, %layer: index) {{
  %o0 = index.constant 0 : offset
  %o16 = index.constant 16 : offset
  %s = kernel.workgroup.id<x> : index
  %tid = kernel.workitem.id<x> : index
  %pm = buffer.view %pm_in[%o0] : buffer -> view<{pm_len}xi32>
  %sc = view.load %pm[1] : view<{pm_len}xi32> -> i32
  %s32 = index.cast %s : index to i32
  %in_s = scalar.cmpi slt, %s32, %sc : i32
  scf.if %in_s {{
    %fl = buffer.view %skv_flags[%o0] : buffer -> view<{max_sp}x2xi32>
    %mode = view.load %fl[%s, 0] : view<{max_sp}x2xi32> -> i32
    %z32 = scalar.constant 0 : i32
    %c1_32 = scalar.constant 1 : i32
    %c2_32 = scalar.constant 2 : i32
    %active = scalar.cmpi ne, %mode, %z32 : i32
    scf.if %active {{
      %i0 = index.constant 0 : index
      %i1 = index.constant 1 : index
      %i2 = index.constant 2 : index
      %i8 = index.constant 8 : index
      %i256 = index.constant 256 : index
      %i2048 = index.constant 2048 : index
      %i_ll = index.constant {ll_base} : index
      %pc_i = index.add %i2, %s : index
      %ll_i = index.add %i_ll, %s : index
      %pcb = index.assume %pc_i [range(%pc_i, 2, {pc_hi})] : index
      %llb = index.assume %ll_i [range(%ll_i, {ll_base}, {ll_hi})] : index
      %pcur32 = view.load %pm[%pcb] : view<{pm_len}xi32> -> i32
      %llen32 = view.load %pm[%llb] : view<{pm_len}xi32> -> i32
      %recs = buffer.view %meta[%o16] : buffer -> view<{max_sp}x9xi32>
      %start32 = view.load %recs[%s, 1] : view<{max_sp}x9xi32> -> i32
      %row32 = view.load %recs[%s, 3] : view<{max_sp}x9xi32> -> i32
      %rowb = scalar.assume %row32 [range(%row32, 0, 15)] : i32
      %row_id = index.cast %rowb : i32 to index
      %rbase = func.call @recurrent_base(%origins, %row_id) : (buffer, index) -> (offset)
      %hdr_biased = index.constant {HDR_BIASED} : offset
      %cache_biased = index.constant {CACHE_BIASED} : offset
      %layer_stride = index.constant 8192 : offset
      %l_off = index.scale %layer, %layer_stride : index, offset -> offset
      %c_rel = index.add %cache_biased, %l_off : offset
      %c_off = index.add %rbase, %c_rel : offset
      %cache_v = buffer.view %arena[%c_off] : buffer -> view<2048xi32>
      %iv = buffer.view %indices[%o0] : buffer -> view<{max_tok}x2048xi32>

      %is_ret = scalar.cmpi eq, %mode, %c1_32 : i32
      scf.if %is_ret {{
        %c2048_32 = scalar.constant 2048 : i32
        %st_sp = scalar.cmpi sge, %start32, %c2048_32 : i32
        %is_l0 = index.cmp eq, %layer, %i0 : index
        %is_t0 = index.cmp eq, %tid, %i0 : index
        %do_hdr = scalar.andi %is_l0, %is_t0 : i1
        scf.if %st_sp {{
          %lds_b = index.constant 16384 : offset
          %lds = buffer.alloca<workgroup> align(16) %lds_b : buffer
          %o_sc = index.constant 8192 : offset
          %lds_id = buffer.view %lds[%o0] : buffer -> view<2048xi32>
          %lds_sc = buffer.view %lds[%o_sc] : buffer -> view<2048xf32>
          %sv = buffer.view %scores[%o0] : buffer -> view<{max_tok}x1048576xf32>
          %pcurb = scalar.assume %pcur32 [range(%pcur32, 0, {max_tok - 1})] : i32
          %pcur = index.cast %pcurb : i32 to index
          %max_id = scalar.constant 1048575 : i32
          %big_f = scalar.constant 3.4028234e38 : f32
          %ninf_f = scalar.constant -3.4028234e38 : f32

          scf.for %t = [%i0 to %i8 step %i1] {{
            %off_j = index.mul %t, %i256 : index
            %j = index.add %tid, %off_j : index
            %jb = index.assume %j [range(%j, 0, 2047)] : index
            %id = view.load %iv[%pcur, %jb] : view<{max_tok}x2048xi32> -> i32
            %valid = scalar.cmpi sge, %id, %z32 : i32
            %cl0 = scalar.maxsi %id, %z32 : i32
            %cl1 = scalar.minsi %cl0, %max_id : i32
            %clb = scalar.assume %cl1 [range(%cl1, 0, 1048575)] : i32
            %idi = index.cast %clb : i32 to index
            %raw_sc = view.load %sv[%pcur, %idi] : view<{max_tok}x1048576xf32> -> f32
            %sc_f = scf.select %valid, %raw_sc, %big_f : f32
            view.store %id, %lds_id[%jb] : i32, view<2048xi32>
            view.store %sc_f, %lds_sc[%jb] : f32, view<2048xf32>
          }}
          kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
          // Move 8 lowest-scoring indices to [2040..2047]
          scf.for %it = [%i0 to %i8 step %i1] {{
            %lim = index.sub %i2048, %it : index
            %last = index.sub %lim, %i1 : index
            %lastb = index.assume %last [range(%last, 2040, 2047)] : index
            %loc_neg, %loc_j = scf.for %t = [%i0 to %i8 step %i1](%best_n = %ninf_f : f32, %best_j = %c2048_32 : i32) -> (f32, i32) {{
              %off_j = index.mul %t, %i256 : index
              %j = index.add %tid, %off_j : index
              %in_l = index.cmp ult, %j, %lim : index
              %nb, %nj = scf.if %in_l -> (f32, i32) {{
                %jb = index.assume %j [range(%j, 0, 2047)] : index
                %sc_v = view.load %lds_sc[%jb] : view<2048xf32> -> f32
                %nsc = scalar.negf %sc_v : f32
                %better = scalar.cmpf ogt, %nsc, %best_n : f32
                %j32 = index.cast %jb : index to i32
                %r_n = scf.select %better, %nsc, %best_n : f32
                %r_j = scf.select %better, %j32, %best_j : i32
                scf.yield %r_n, %r_j : f32, i32
              }} else {{
                scf.yield %best_n, %best_j : f32, i32
              }}
              scf.yield %nb, %nj : f32, i32
            }}
            %gmax = kernel.workgroup.reduce<maxnumf> %loc_neg : f32
            %eq_g = scalar.cmpf oeq, %loc_neg, %gmax : f32
            %cand = scf.select %eq_g, %loc_j, %c2048_32 : i32
            %win32 = kernel.workgroup.reduce<minsi> %cand : i32
            kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
            scf.if %is_t0 {{
              %ok_w = scalar.cmpi slt, %win32, %c2048_32 : i32
              scf.if %ok_w {{
                %wcl = scalar.maxsi %win32, %z32 : i32
                %wb = scalar.assume %wcl [range(%wcl, 0, 2047)] : i32
                %wi = index.cast %wb : i32 to index
                %id_w = view.load %lds_id[%wi] : view<2048xi32> -> i32
                %sc_w = view.load %lds_sc[%wi] : view<2048xf32> -> f32
                %id_l = view.load %lds_id[%lastb] : view<2048xi32> -> i32
                %sc_l = view.load %lds_sc[%lastb] : view<2048xf32> -> f32
                view.store %id_l, %lds_id[%wi] : i32, view<2048xi32>
                view.store %sc_l, %lds_sc[%wi] : f32, view<2048xf32>
                view.store %id_w, %lds_id[%lastb] : i32, view<2048xi32>
                view.store %sc_w, %lds_sc[%lastb] : f32, view<2048xf32>
              }}
            }}
            kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
          }}
          scf.for %t = [%i0 to %i8 step %i1] {{
            %off_j = index.mul %t, %i256 : index
            %j = index.add %tid, %off_j : index
            %jb = index.assume %j [range(%j, 0, 2047)] : index
            %id = view.load %lds_id[%jb] : view<2048xi32> -> i32
            view.store %id, %cache_v[%jb] : i32, view<2048xi32>
          }}
          scf.if %do_hdr {{
            %hoff = index.add %rbase, %hdr_biased : offset
            %hdr = buffer.view %arena[%hoff] : buffer -> view<8xi32>
            %c_magic = scalar.constant {MAGIC} : i32
            %st_b = scalar.assume %start32 [range(%start32, 2048, 1048575)] : i32
            %st_i = index.cast %st_b : i32 to index
            %kv_at = func.call @kv_map(%origins, %row_id) : (buffer, index) -> (offset)
            %kv_r = func.call @kv_row(%origins, %kv_at, %st_i) : (buffer, offset, index) -> (index)
            %k_i32 = buffer.view %arena[%l0_io] : buffer -> view<33554432x32xi32>
            %fp0 = view.load %k_i32[%kv_r, 0] : view<33554432x32xi32> -> i32
            %fp1 = view.load %k_i32[%kv_r, 1] : view<33554432x32xi32> -> i32
            %fp2 = view.load %k_i32[%kv_r, 2] : view<33554432x32xi32> -> i32
            %fp3 = view.load %k_i32[%kv_r, 3] : view<33554432x32xi32> -> i32
            view.store %c_magic, %hdr[0] : i32, view<8xi32>
            view.store %start32, %hdr[1] : i32, view<8xi32>
            view.store %z32, %hdr[2] : i32, view<8xi32>
            view.store %fp0, %hdr[3] : i32, view<8xi32>
            view.store %fp1, %hdr[4] : i32, view<8xi32>
            view.store %fp2, %hdr[5] : i32, view<8xi32>
            view.store %fp3, %hdr[6] : i32, view<8xi32>
          }}
        }} else {{
          // start32 < 2048 (boundary crossing): do not cache
          scf.if %do_hdr {{
            %hoff = index.add %rbase, %hdr_biased : offset
            %hdr = buffer.view %arena[%hoff] : buffer -> view<8xi32>
            view.store %z32, %hdr[0] : i32, view<8xi32>
          }}
        }}
      }} else {{
        // mode == 2: REUSE cached indices + append recent tokens [anchor+1..pos_k]
        %anc = view.load %fl[%s, 1] : view<{max_sp}x2xi32> -> i32
        %pcurb = scalar.assume %pcur32 [range(%pcur32, 0, {max_tok - 1})] : i32
        %pcur = index.cast %pcurb : i32 to index
        %llenb = scalar.assume %llen32 [range(%llen32, 1, 8)] : i32
        %llen = index.cast %llenb : i32 to index
        %c2048_32 = scalar.constant 2048 : i32
        %anc_p1 = scalar.addi %anc, %c1_32 : i32
        %j0 = index.assume %tid [range(%tid, 0, 255)] : index
        %j1 = index.add %j0, %i256 : index
        %j2 = index.add %j1, %i256 : index
        %j3 = index.add %j2, %i256 : index
        %j4 = index.add %j3, %i256 : index
        %j5 = index.add %j4, %i256 : index
        %j6 = index.add %j5, %i256 : index
        %j7 = index.add %j6, %i256 : index
        %c0 = view.load %cache_v[%j0] : view<2048xi32> -> i32
        %c1 = view.load %cache_v[%j1] : view<2048xi32> -> i32
        %c2 = view.load %cache_v[%j2] : view<2048xi32> -> i32
        %c3 = view.load %cache_v[%j3] : view<2048xi32> -> i32
        %c4 = view.load %cache_v[%j4] : view<2048xi32> -> i32
        %c5 = view.load %cache_v[%j5] : view<2048xi32> -> i32
        %c6 = view.load %cache_v[%j6] : view<2048xi32> -> i32
        %c7 = view.load %cache_v[%j7] : view<2048xi32> -> i32
        %j7_32 = index.cast %j7 : index to i32
        scf.for %k = [%i0 to %llen step %i1] {{
          %tok_raw = index.add %pcur, %k : index
          %tok = index.assume %tok_raw [range(%tok_raw, 0, {max_tok - 1})] : index
          %k32 = index.cast %k : index to i32
          %pos_k = scalar.addi %start32, %k32 : i32
          %delta = scalar.subi %pos_k, %anc : i32
          %cut = scalar.subi %c2048_32, %delta : i32
          // Only j7 (in [1792..2047]) can ever be >= 2048 - 8 = 2040!
          %use_new = scalar.cmpi sge, %j7_32, %cut : i32
          %off_new = scalar.subi %j7_32, %cut : i32
          %new_id = scalar.addi %anc_p1, %off_new : i32
          %out7 = scf.select %use_new, %new_id, %c7 : i32
          view.store %c0, %iv[%tok, %j0] : i32, view<{max_tok}x2048xi32>
          view.store %c1, %iv[%tok, %j1] : i32, view<{max_tok}x2048xi32>
          view.store %c2, %iv[%tok, %j2] : i32, view<{max_tok}x2048xi32>
          view.store %c3, %iv[%tok, %j3] : i32, view<{max_tok}x2048xi32>
          view.store %c4, %iv[%tok, %j4] : i32, view<{max_tok}x2048xi32>
          view.store %c5, %iv[%tok, %j5] : i32, view<{max_tok}x2048xi32>
          view.store %c6, %iv[%tok, %j6] : i32, view<{max_tok}x2048xi32>
          view.store %out7, %iv[%tok, %j7] : i32, view<{max_tok}x2048xi32>
        }}
      }}
    }}
  }}
  kernel.return
}}
"""


def gen_tier2_adv1_kernels(stride: int, max_lag: int) -> str:
    """Emit @stridekv_plan_1 and @stridekv_post_1 for adv1 (d=0 single-token decode)."""
    return f"""
// [stridekv-tier2] Single-token adv1 planner (stride={stride}, max_lag={max_lag}).
kernel.def export("stridekv_plan_1") @stridekv_plan_1() {{
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c1, %c1, %c1) : index
}} launch(%origins: buffer, %meta: buffer, %pos_in: buffer, %arena: buffer, %l0_io: offset, %dsa_pos: buffer, %skv_flags: buffer) {{
  %o0 = index.constant 0 : offset
  %mv = buffer.view %meta[%o0] : buffer -> view<8xi32>
  %row32 = view.load %mv[7] : view<8xi32> -> i32
  %rowb = scalar.assume %row32 [range(%row32, 0, 15)] : i32
  %row_id = index.cast %rowb : i32 to index
  %pin = buffer.view %pos_in[%o0] : buffer -> view<1xi32>
  %dpos = buffer.view %dsa_pos[%o0] : buffer -> view<1xi32>
  %fl = buffer.view %skv_flags[%o0] : buffer -> view<2xi32>
  %p = view.load %pin[0] : view<1xi32> -> i32
  %z32 = scalar.constant 0 : i32
  %c1_32 = scalar.constant 1 : i32
  %c2_32 = scalar.constant 2 : i32
  %neg1 = scalar.constant -1 : i32
  %c2048 = scalar.constant 2048 : i32
  %c_stride_lim = scalar.constant {stride - 1} : i32
  %c_maxlag = scalar.constant {max_lag} : i32
  %c_magic = scalar.constant {MAGIC} : i32
  %hdr_biased = index.constant {HDR_BIASED} : offset
  %rbase = func.call @recurrent_base(%origins, %row_id) : (buffer, index) -> (offset)
  %hoff = index.add %rbase, %hdr_biased : offset
  %hdr = buffer.view %arena[%hoff] : buffer -> view<8xi32>
  %k_i32 = buffer.view %arena[%l0_io] : buffer -> view<33554432x32xi32>

  %is_sp = scalar.cmpi sge, %p, %c2048 : i32
  scf.if %is_sp {{
    %en_st = scalar.cmpi sgt, %c_stride_lim, %z32 : i32
    %reused = scf.if %en_st -> (i32) {{
      %mag = view.load %hdr[0] : view<8xi32> -> i32
      %anc = view.load %hdr[1] : view<8xi32> -> i32
      %strk = view.load %hdr[2] : view<8xi32> -> i32
      %fp0 = view.load %hdr[3] : view<8xi32> -> i32
      %fp1 = view.load %hdr[4] : view<8xi32> -> i32
      %fp2 = view.load %hdr[5] : view<8xi32> -> i32
      %fp3 = view.load %hdr[6] : view<8xi32> -> i32
      %ok_m = scalar.cmpi eq, %mag, %c_magic : i32
      %ok_a0 = scalar.cmpi sge, %anc, %c2048 : i32
      %ok_a1 = scalar.cmpi slt, %anc, %p : i32
      %lag = scalar.subi %p, %anc : i32
      %ok_l0 = scalar.cmpi sge, %lag, %c1_32 : i32
      %ok_l1 = scalar.cmpi sle, %lag, %c_maxlag : i32
      %ok_s = scalar.cmpi slt, %strk, %c_stride_lim : i32
      %o1 = scalar.andi %ok_m, %ok_a0 : i1
      %o2 = scalar.andi %o1, %ok_a1 : i1
      %o3 = scalar.andi %o2, %ok_l0 : i1
      %o4 = scalar.andi %o3, %ok_l1 : i1
      %o5 = scalar.andi %o4, %ok_s : i1
      %r2 = scf.if %o5 -> (i32) {{
        %anc_b = scalar.assume %anc [range(%anc, 2048, 1048575)] : i32
        %anc_i = index.cast %anc_b : i32 to index
        %kv_at = func.call @kv_map(%origins, %row_id) : (buffer, index) -> (offset)
        %kv_r = func.call @kv_row(%origins, %kv_at, %anc_i) : (buffer, offset, index) -> (index)
        %k0 = view.load %k_i32[%kv_r, 0] : view<33554432x32xi32> -> i32
        %k1 = view.load %k_i32[%kv_r, 1] : view<33554432x32xi32> -> i32
        %k2 = view.load %k_i32[%kv_r, 2] : view<33554432x32xi32> -> i32
        %k3 = view.load %k_i32[%kv_r, 3] : view<33554432x32xi32> -> i32
        %e0 = scalar.cmpi eq, %k0, %fp0 : i32
        %e1 = scalar.cmpi eq, %k1, %fp1 : i32
        %e2 = scalar.cmpi eq, %k2, %fp2 : i32
        %e3 = scalar.cmpi eq, %k3, %fp3 : i32
        %e01 = scalar.andi %e0, %e1 : i1
        %e23 = scalar.andi %e2, %e3 : i1
        %fp_ok = scalar.andi %e01, %e23 : i1
        %r3 = scf.if %fp_ok -> (i32) {{
          %nstrk = scalar.addi %strk, %c1_32 : i32
          view.store %nstrk, %hdr[2] : i32, view<8xi32>
          view.store %neg1, %dpos[0] : i32, view<1xi32>
          view.store %c2_32, %fl[0] : i32, view<2xi32>
          view.store %anc, %fl[1] : i32, view<2xi32>
          scf.yield %c1_32 : i32
        }} else {{
          scf.yield %z32 : i32
        }}
        scf.yield %r3 : i32
      }} else {{
        scf.yield %z32 : i32
      }}
      scf.yield %r2 : i32
    }} else {{
      scf.yield %z32 : i32
    }}
    %was_r = scalar.cmpi eq, %reused, %z32 : i32
    scf.if %was_r {{
      view.store %p, %dpos[0] : i32, view<1xi32>
      view.store %c1_32, %fl[0] : i32, view<2xi32>
      view.store %p, %fl[1] : i32, view<2xi32>
    }}
  }} else {{
    view.store %z32, %hdr[0] : i32, view<8xi32>
    view.store %p, %dpos[0] : i32, view<1xi32>
    view.store %z32, %fl[0] : i32, view<2xi32>
    view.store %z32, %fl[1] : i32, view<2xi32>
  }}
  kernel.return
}}

// [stridekv-tier2] Single-token adv1 post-select save/reuse.
kernel.def export("stridekv_post_1") @stridekv_post_1() {{
  %c1 = index.constant 1 : index
  %wg = index.constant 256 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%wg, %c1, %c1) : index
}} launch(%origins: buffer, %meta: buffer, %pos_in: buffer, %skv_flags: buffer, %scores: buffer, %indices: buffer, %arena: buffer, %l0_io: offset, %layer: index) {{
  %o0 = index.constant 0 : offset
  %fl = buffer.view %skv_flags[%o0] : buffer -> view<2xi32>
  %mode = view.load %fl[0] : view<2xi32> -> i32
  %z32 = scalar.constant 0 : i32
  %c1_32 = scalar.constant 1 : i32
  %active = scalar.cmpi ne, %mode, %z32 : i32
  scf.if %active {{
    %tid = kernel.workitem.id<x> : index
    %i0 = index.constant 0 : index
    %i1 = index.constant 1 : index
    %i8 = index.constant 8 : index
    %i256 = index.constant 256 : index
    %i2048 = index.constant 2048 : index
    %mv = buffer.view %meta[%o0] : buffer -> view<8xi32>
    %row32 = view.load %mv[7] : view<8xi32> -> i32
    %rowb = scalar.assume %row32 [range(%row32, 0, 15)] : i32
    %row_id = index.cast %rowb : i32 to index
    %pin = buffer.view %pos_in[%o0] : buffer -> view<1xi32>
    %p = view.load %pin[0] : view<1xi32> -> i32
    %rbase = func.call @recurrent_base(%origins, %row_id) : (buffer, index) -> (offset)
    %hdr_biased = index.constant {HDR_BIASED} : offset
    %cache_biased = index.constant {CACHE_BIASED} : offset
    %layer_stride = index.constant 8192 : offset
    %l_off = index.scale %layer, %layer_stride : index, offset -> offset
    %c_rel = index.add %cache_biased, %l_off : offset
    %c_off = index.add %rbase, %c_rel : offset
    %cache_v = buffer.view %arena[%c_off] : buffer -> view<2048xi32>
    %iv = buffer.view %indices[%o0] : buffer -> view<1x2048xi32>

    %is_ret = scalar.cmpi eq, %mode, %c1_32 : i32
    scf.if %is_ret {{
      %lds_b = index.constant 16384 : offset
      %lds = buffer.alloca<workgroup> align(16) %lds_b : buffer
      %o_sc = index.constant 8192 : offset
      %lds_id = buffer.view %lds[%o0] : buffer -> view<2048xi32>
      %lds_sc = buffer.view %lds[%o_sc] : buffer -> view<2048xf32>
      %sv = buffer.view %scores[%o0] : buffer -> view<1x1048576xf32>
      %max_id = scalar.constant 1048575 : i32
      %c2048_32 = scalar.constant 2048 : i32
      %big_f = scalar.constant 3.4028234e38 : f32
      %ninf_f = scalar.constant -3.4028234e38 : f32
      %is_t0 = index.cmp eq, %tid, %i0 : index
      %is_l0 = index.cmp eq, %layer, %i0 : index
      %do_hdr = scalar.andi %is_l0, %is_t0 : i1

      scf.for %t = [%i0 to %i8 step %i1] {{
        %off_j = index.mul %t, %i256 : index
        %j = index.add %tid, %off_j : index
        %jb = index.assume %j [range(%j, 0, 2047)] : index
        %id = view.load %iv[0, %jb] : view<1x2048xi32> -> i32
        %valid = scalar.cmpi sge, %id, %z32 : i32
        %cl0 = scalar.maxsi %id, %z32 : i32
        %cl1 = scalar.minsi %cl0, %max_id : i32
        %clb = scalar.assume %cl1 [range(%cl1, 0, 1048575)] : i32
        %idi = index.cast %clb : i32 to index
        %raw_sc = view.load %sv[0, %idi] : view<1x1048576xf32> -> f32
        %sc_f = scf.select %valid, %raw_sc, %big_f : f32
        view.store %id, %lds_id[%jb] : i32, view<2048xi32>
        view.store %sc_f, %lds_sc[%jb] : f32, view<2048xf32>
      }}
      kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      scf.for %it = [%i0 to %i8 step %i1] {{
        %lim = index.sub %i2048, %it : index
        %last = index.sub %lim, %i1 : index
        %lastb = index.assume %last [range(%last, 2040, 2047)] : index
        %loc_neg, %loc_j = scf.for %t = [%i0 to %i8 step %i1](%best_n = %ninf_f : f32, %best_j = %c2048_32 : i32) -> (f32, i32) {{
          %off_j = index.mul %t, %i256 : index
          %j = index.add %tid, %off_j : index
          %in_l = index.cmp ult, %j, %lim : index
          %nb, %nj = scf.if %in_l -> (f32, i32) {{
            %jb = index.assume %j [range(%j, 0, 2047)] : index
            %sc_v = view.load %lds_sc[%jb] : view<2048xf32> -> f32
            %nsc = scalar.negf %sc_v : f32
            %better = scalar.cmpf ogt, %nsc, %best_n : f32
            %j32 = index.cast %jb : index to i32
            %r_n = scf.select %better, %nsc, %best_n : f32
            %r_j = scf.select %better, %j32, %best_j : i32
            scf.yield %r_n, %r_j : f32, i32
          }} else {{
            scf.yield %best_n, %best_j : f32, i32
          }}
          scf.yield %nb, %nj : f32, i32
        }}
        %gmax = kernel.workgroup.reduce<maxnumf> %loc_neg : f32
        %eq_g = scalar.cmpf oeq, %loc_neg, %gmax : f32
        %cand = scf.select %eq_g, %loc_j, %c2048_32 : i32
        %win32 = kernel.workgroup.reduce<minsi> %cand : i32
        kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
        scf.if %is_t0 {{
          %ok_w = scalar.cmpi slt, %win32, %c2048_32 : i32
          scf.if %ok_w {{
            %wcl = scalar.maxsi %win32, %z32 : i32
            %wb = scalar.assume %wcl [range(%wcl, 0, 2047)] : i32
            %wi = index.cast %wb : i32 to index
            %id_w = view.load %lds_id[%wi] : view<2048xi32> -> i32
            %sc_w = view.load %lds_sc[%wi] : view<2048xf32> -> f32
            %id_l = view.load %lds_id[%lastb] : view<2048xi32> -> i32
            %sc_l = view.load %lds_sc[%lastb] : view<2048xf32> -> f32
            view.store %id_l, %lds_id[%wi] : i32, view<2048xi32>
            view.store %sc_l, %lds_sc[%wi] : f32, view<2048xf32>
            view.store %id_w, %lds_id[%lastb] : i32, view<2048xi32>
            view.store %sc_w, %lds_sc[%lastb] : f32, view<2048xf32>
          }}
        }}
        kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
      }}
      scf.for %t = [%i0 to %i8 step %i1] {{
        %off_j = index.mul %t, %i256 : index
        %j = index.add %tid, %off_j : index
        %jb = index.assume %j [range(%j, 0, 2047)] : index
        %id = view.load %lds_id[%jb] : view<2048xi32> -> i32
        view.store %id, %cache_v[%jb] : i32, view<2048xi32>
      }}
      scf.if %do_hdr {{
        %hoff = index.add %rbase, %hdr_biased : offset
        %hdr = buffer.view %arena[%hoff] : buffer -> view<8xi32>
        %c_magic = scalar.constant {MAGIC} : i32
        %pb = scalar.assume %p [range(%p, 2048, 1048575)] : i32
        %pi = index.cast %pb : i32 to index
        %kv_at = func.call @kv_map(%origins, %row_id) : (buffer, index) -> (offset)
        %kv_r = func.call @kv_row(%origins, %kv_at, %pi) : (buffer, offset, index) -> (index)
        %k_i32 = buffer.view %arena[%l0_io] : buffer -> view<33554432x32xi32>
        %fp0 = view.load %k_i32[%kv_r, 0] : view<33554432x32xi32> -> i32
        %fp1 = view.load %k_i32[%kv_r, 1] : view<33554432x32xi32> -> i32
        %fp2 = view.load %k_i32[%kv_r, 2] : view<33554432x32xi32> -> i32
        %fp3 = view.load %k_i32[%kv_r, 3] : view<33554432x32xi32> -> i32
        view.store %c_magic, %hdr[0] : i32, view<8xi32>
        view.store %p, %hdr[1] : i32, view<8xi32>
        view.store %z32, %hdr[2] : i32, view<8xi32>
        view.store %fp0, %hdr[3] : i32, view<8xi32>
        view.store %fp1, %hdr[4] : i32, view<8xi32>
        view.store %fp2, %hdr[5] : i32, view<8xi32>
        view.store %fp3, %hdr[6] : i32, view<8xi32>
      }}
    }} else {{
      // REUSE
      %anc = view.load %fl[1] : view<2xi32> -> i32
      %c2048_32 = scalar.constant 2048 : i32
      %anc_p1 = scalar.addi %anc, %c1_32 : i32
      %delta = scalar.subi %p, %anc : i32
      %cut = scalar.subi %c2048_32, %delta : i32
      scf.for %t = [%i0 to %i8 step %i1] {{
        %off_j = index.mul %t, %i256 : index
        %j = index.add %tid, %off_j : index
        %jb = index.assume %j [range(%j, 0, 2047)] : index
        %j32 = index.cast %jb : index to i32
        %cid = view.load %cache_v[%jb] : view<2048xi32> -> i32
        %use_new = scalar.cmpi sge, %j32, %cut : i32
        %off_new = scalar.subi %j32, %cut : i32
        %new_id = scalar.addi %anc_p1, %off_new : i32
        %out_id = scf.select %use_new, %new_id, %cid : i32
        view.store %out_id, %iv[0, %jb] : i32, view<1x2048xi32>
      }}
    }}
  }}
  kernel.return
}}
"""


def patch_tier1(llm: str) -> str:
    """Patch @llm_mtp_propose p1 path (Steps 0..4) with explicit 2048-crossing refresh."""
    # 0. Allocate 4-byte %p1_skv_cross and %p1_skv_patch right after %p1_go
    go_decl = '  %p1_go = buffer.alloca<global> align(256) %p1_go_b : buffer\n'
    assert llm.count(go_decl) == 1, f"Expected 1 %p1_go decl, found {llm.count(go_decl)}"
    llm = llm.replace(
        go_decl,
        go_decl
        + '  %p1_skv_cross_b = index.constant 4 : offset\n'
        + '  %p1_skv_cross = buffer.alloca<global> align(256) %p1_skv_cross_b : buffer\n'
        + '  %p1_skv_patch_b = index.constant 4 : offset\n'
        + '  %p1_skv_patch = buffer.alloca<global> align(256) %p1_skv_patch_b : buffer\n',
        1,
    )

    # 1. After Step 0's dsa1_select_k_g(%p1_pos, %p1_isc, %p1_idx, %p1_nm), insert stridekv_mtp_prep_1
    step0_pat = (
        '  kernel.launch @dsa1_carry_score_r_g(%origins, %p1_pos, %p1_iq, %p1_iw, %arena, %p1_isc, %metadata, %p1_ic_off, %p1_nm) : '
        '(buffer, buffer, buffer, buffer, buffer, buffer, buffer, offset, buffer)\n'
        '  kernel.launch @dsa1_select_k_g(%p1_pos, %p1_isc, %p1_idx, %p1_nm) : (buffer, buffer, buffer, buffer)\n'
    )
    assert llm.count(step0_pat) == 1, f"Expected 1 Step 0 MTP dsa block, found {llm.count(step0_pat)}"
    llm = llm.replace(
        step0_pat,
        step0_pat + '  kernel.launch @stridekv_mtp_prep_1(%p1_pos, %p1_isc, %p1_idx, %p1_nm) : (buffer, buffer, buffer, buffer)\n',
        1,
    )

    # 2. On Steps 1..4 (gated by %p1_go), compute (%p1_skv_cross, %p1_skv_patch) via
    # @stridekv_mtp_cross_gate_1 right before the attention projection block, gate
    # qnorm/q/weights/score/select_k on %p1_skv_cross (0 except when Step 0 started
    # in [2044..2047] and this step crossed >=2048), and run @stridekv_mtp_patch_1
    # gated on %p1_skv_patch.
    q_proj_block = (
        '  command.serial {\n'
        '  kernel.launch @dsa1_proj_qnorm_g(%p1_d6, %iw0, %iw1, %p1_qin, %p1_go) : (buffer, view<6144xi8>, view<6144xi8>, buffer, buffer)\n'
        '  kernel.launch @dsa1_proj_q_g(%p1_qin, %iw2, %p1_iq, %p1_go) : (buffer, view<3145728xi8>, buffer, buffer)\n'
        '  }\n'
        '  kernel.launch @dsa1_proj_k_g(%p1_d6, %iw3, %p1_dk, %p1_go) : (buffer, view<786432xi8>, buffer, buffer)\n'
        '  kernel.launch @dsa1_proj_weights_g(%p1_d6, %iw4, %p1_iw, %p1_go) : (buffer, view<24576xi8>, buffer, buffer)\n'
    )
    assert llm.count(q_proj_block) == 4, f"Expected 4 MTP Step 1..4 q_proj blocks, found {llm.count(q_proj_block)}"
    for step_k in (1, 2, 3, 4):
        repl_q = (
            f'  command.serial {{\n'
            f'  kernel.launch @stridekv_mtp_cross_gate_1(%p1_pos, %p1_go, %p1_s{step_k}, %p1_skv_cross, %p1_skv_patch) : (buffer, buffer, index, buffer, buffer)\n'
            f'  kernel.launch @dsa1_proj_qnorm_g(%p1_d6, %iw0, %iw1, %p1_qin, %p1_skv_cross) : (buffer, view<6144xi8>, view<6144xi8>, buffer, buffer)\n'
            f'  kernel.launch @dsa1_proj_q_g(%p1_qin, %iw2, %p1_iq, %p1_skv_cross) : (buffer, view<3145728xi8>, buffer, buffer)\n'
            f'  kernel.launch @dsa1_proj_weights_g(%p1_d6, %iw4, %p1_iw, %p1_skv_cross) : (buffer, view<24576xi8>, buffer, buffer)\n'
            f'  }}\n'
            f'  kernel.launch @dsa1_proj_k_g(%p1_d6, %iw3, %p1_dk, %p1_go) : (buffer, view<786432xi8>, buffer, buffer)\n'
        )
        llm = llm.replace(q_proj_block, repl_q, 1)

    score_sel_block = (
        '  kernel.launch @dsa1_carry_score_r_g(%origins, %p1_pos, %p1_iq, %p1_iw, %arena, %p1_isc, %metadata, %p1_ic_off, %p1_go) : '
        '(buffer, buffer, buffer, buffer, buffer, buffer, buffer, offset, buffer)\n'
        '  kernel.launch @dsa1_select_k_g(%p1_pos, %p1_isc, %p1_idx, %p1_go) : (buffer, buffer, buffer, buffer)\n'
    )
    assert llm.count(score_sel_block) == 4, f"Expected 4 MTP Step 1..4 score+select blocks, found {llm.count(score_sel_block)}"
    for step_k in (1, 2, 3, 4):
        repl_s = (
            '  kernel.launch @dsa1_carry_score_r_g(%origins, %p1_pos, %p1_iq, %p1_iw, %arena, %p1_isc, %metadata, %p1_ic_off, %p1_skv_cross) : '
            '(buffer, buffer, buffer, buffer, buffer, buffer, buffer, offset, buffer)\n'
            '  kernel.launch @dsa1_select_k_g(%p1_pos, %p1_isc, %p1_idx, %p1_skv_cross) : (buffer, buffer, buffer, buffer)\n'
            f'  kernel.launch @stridekv_mtp_patch_1(%p1_pos, %p1_idx, %p1_skv_patch, %p1_s{step_k}) : (buffer, buffer, buffer, index)\n'
        )
        llm = llm.replace(score_sel_block, repl_s, 1)
    return llm


def patch_tier2_batched(llm: str, prefix: str, tag: str, max_tok: int, max_sp: int, pm_len: int) -> str:
    """Patch v8c / v16c / v32c in @llm_verify."""
    # Insert allocas + @stridekv_plan_{tag} right after `%<prefix>_store90o = index.add %private, %<prefix>_store90d : offset`
    anchor = f'  %{prefix}_store90o = index.add %private, %{prefix}_store90d : offset\n'
    assert llm.count(anchor) == 1, f"Expected 1 {anchor.strip()}, found {llm.count(anchor)}"
    plan_snippet = (
        anchor
        + f'  %{prefix}_dsa_pm_b = index.constant {pm_len * 4} : offset\n'
        + f'  %{prefix}_dsa_pm = buffer.alloca<global> align(256) %{prefix}_dsa_pm_b : buffer\n'
        + f'  %{prefix}_dsa_pos_b = index.constant {max_tok * 4} : offset\n'
        + f'  %{prefix}_dsa_pos = buffer.alloca<global> align(256) %{prefix}_dsa_pos_b : buffer\n'
        + f'  %{prefix}_skv_fl_b = index.constant {max_sp * 8} : offset\n'
        + f'  %{prefix}_skv_fl = buffer.alloca<global> align(256) %{prefix}_skv_fl_b : buffer\n'
        + f'  kernel.launch @stridekv_plan_{tag}(%origins, %metadata, %{prefix}_pm, %{prefix}_pos, %arena, %{prefix}_store90o, %{prefix}_dsa_pm, %{prefix}_dsa_pos, %{prefix}_skv_fl) : '
        + '(buffer, buffer, buffer, buffer, buffer, offset, buffer, buffer, buffer)\n'
    )
    llm = llm.replace(anchor, plan_snippet, 1)

    for layer, store_suf, sc_suf, idx_suf in LAYER_TUPLES:
        old_pair = (
            f'  kernel.launch @dsa{tag}_score(%origins, %metadata, %{prefix}_pm, %{prefix}_scratch{int(sc_suf)-2}, %{prefix}_scratch{int(sc_suf)-1}, %arena, %{prefix}_store{store_suf}, %{prefix}_scratch{sc_suf}) : '
            '(buffer, buffer, buffer, buffer, buffer, buffer, offset, buffer)\n'
            f'  kernel.launch @dsa{tag}_select_k(%{prefix}_pos, %{prefix}_scratch{sc_suf}, %{prefix}_scratch{idx_suf}, %{prefix}_pm) : '
            '(buffer, buffer, buffer, buffer)\n'
        )
        assert llm.count(old_pair) == 1, f"Missing {prefix} L{layer}: {old_pair}"
        new_pair = (
            f'  kernel.launch @dsa{tag}_score(%origins, %metadata, %{prefix}_dsa_pm, %{prefix}_scratch{int(sc_suf)-2}, %{prefix}_scratch{int(sc_suf)-1}, %arena, %{prefix}_store{store_suf}, %{prefix}_scratch{sc_suf}) : '
            '(buffer, buffer, buffer, buffer, buffer, buffer, offset, buffer)\n'
            f'  kernel.launch @dsa{tag}_select_k(%{prefix}_dsa_pos, %{prefix}_scratch{sc_suf}, %{prefix}_scratch{idx_suf}, %{prefix}_dsa_pm) : '
            '(buffer, buffer, buffer, buffer)\n'
            f'  %{prefix}_skv_l{layer} = index.constant {layer} : index\n'
            f'  kernel.launch @stridekv_post_{tag}(%origins, %metadata, %{prefix}_pm, %{prefix}_pos, %{prefix}_skv_fl, %{prefix}_scratch{sc_suf}, %{prefix}_scratch{idx_suf}, %arena, %{prefix}_store90o, %{prefix}_skv_l{layer}) : '
            '(buffer, buffer, buffer, buffer, buffer, buffer, buffer, buffer, offset, index)\n'
        )
        llm = llm.replace(old_pair, new_pair, 1)
    return llm


def patch_tier2_adv1(llm: str) -> str:
    """Patch adv1 (first @dsa1_score_r block inside @llm_advance, not @llm_seam)."""
    # Find @llm_advance start and @llm_verify start so we only patch inside @llm_advance!
    adv_start = llm.index("command.def public @llm_advance()")
    ver_start = llm.index("command.def public @llm_verify()")
    head, adv_body, tail = llm[:adv_start], llm[adv_start:ver_start], llm[ver_start:]

    anchor = '  %store90o = index.add %private, %store90d : offset\n'
    assert adv_body.count(anchor) == 1, f"Expected 1 adv1 store90o, found {adv_body.count(anchor)}"
    plan_snippet = (
        anchor
        + '  %a1_dsa_pos_b = index.constant 4 : offset\n'
        + '  %a1_dsa_pos = buffer.alloca<global> align(256) %a1_dsa_pos_b : buffer\n'
        + '  %a1_skv_fl_b = index.constant 8 : offset\n'
        + '  %a1_skv_fl = buffer.alloca<global> align(256) %a1_skv_fl_b : buffer\n'
        + '  kernel.launch @stridekv_plan_1(%origins, %metadata, %t0, %arena, %store90o, %a1_dsa_pos, %a1_skv_fl) : '
        + '(buffer, buffer, buffer, buffer, offset, buffer, buffer)\n'
    )
    adv_body = adv_body.replace(anchor, plan_snippet, 1)

    for layer, store_suf, sc_suf, idx_suf in LAYER_TUPLES:
        old_pair = (
            f'  kernel.launch @dsa1_score_r(%origins, %t0, %scratch{int(sc_suf)-2}, %scratch{int(sc_suf)-1}, %arena, %scratch{sc_suf}, %metadata, %store{store_suf}) : '
            '(buffer, buffer, buffer, buffer, buffer, buffer, buffer, offset)\n'
            f'  kernel.launch @dsa1_select_k(%t0, %scratch{sc_suf}, %scratch{idx_suf}) : (buffer, buffer, buffer)\n'
        )
        assert adv_body.count(old_pair) == 1, f"Missing adv1 L{layer}"
        new_pair = (
            f'  kernel.launch @dsa1_score_r(%origins, %a1_dsa_pos, %scratch{int(sc_suf)-2}, %scratch{int(sc_suf)-1}, %arena, %scratch{sc_suf}, %metadata, %store{store_suf}) : '
            '(buffer, buffer, buffer, buffer, buffer, buffer, buffer, offset)\n'
            f'  kernel.launch @dsa1_select_k(%a1_dsa_pos, %scratch{sc_suf}, %scratch{idx_suf}) : (buffer, buffer, buffer)\n'
            f'  %a1_skv_l{layer} = index.constant {layer} : index\n'
            f'  kernel.launch @stridekv_post_1(%origins, %metadata, %t0, %a1_skv_fl, %scratch{sc_suf}, %scratch{idx_suf}, %arena, %store90o, %a1_skv_l{layer}) : '
            '(buffer, buffer, buffer, buffer, buffer, buffer, buffer, offset, index)\n'
        )
        adv_body = adv_body.replace(old_pair, new_pair, 1)

    return head + adv_body + tail


def patch_storage_and_fork(storage: str, llm: str) -> tuple[str, str]:
    old_st = f"%recurrent_bytes = scalar.constant {OLD_RECURRENT_BYTES} : i64"
    new_st = f"%recurrent_bytes = scalar.constant {NEW_RECURRENT_BYTES} : i64"
    assert storage.count(old_st) == 1
    storage = storage.replace(old_st, new_st, 1)

    old_f1 = f"view<{OLD_FORK_VECS}x4xi32>"
    new_f1 = f"view<{NEW_FORK_VECS}x4xi32>"
    old_f2 = f"%end = index.constant {OLD_FORK_VECS} : index"
    new_f2 = f"%end = index.constant {NEW_FORK_VECS} : index"
    assert llm.count(old_f1) == 4, f"Expected 4 fork views, got {llm.count(old_f1)}"
    assert llm.count(old_f2) == 1, f"Expected 1 fork end, got {llm.count(old_f2)}"
    llm = llm.replace(old_f1, new_f1).replace(old_f2, new_f2, 1)
    return storage, llm


def apply_stridekv(prog_dir: Path, mode: str, stride: int, max_lag: int) -> None:
    llm_path = prog_dir / "llm.loom"
    storage_path = prog_dir / "storage.loom"
    llm = llm_path.read_text()
    storage = storage_path.read_text()

    extra_kernels = []
    if mode in ("tier1", "both"):
        extra_kernels.append(gen_tier1_kernels())
        llm = patch_tier1(llm)

    if mode in ("tier2", "both"):
        storage, llm = patch_storage_and_fork(storage, llm)
        extra_kernels.append(gen_tier2_adv1_kernels(stride=stride, max_lag=max_lag))
        extra_kernels.append(gen_tier2_batched_kernels("8c", 8, 4, 16, stride=stride, max_lag=max_lag))
        extra_kernels.append(gen_tier2_batched_kernels("16c", 16, 8, 32, stride=stride, max_lag=max_lag))
        extra_kernels.append(gen_tier2_batched_kernels("32c", 32, 16, 64, stride=stride, max_lag=max_lag))
        llm = patch_tier2_adv1(llm)
        llm = patch_tier2_batched(llm, "v8", "8c", 8, 4, 16)
        llm = patch_tier2_batched(llm, "v16", "16c", 16, 8, 32)
        llm = patch_tier2_batched(llm, "v32", "32c", 32, 16, 64)

    # Append new kernel definitions at the end of llm.loom so upstream variant
    # patches targeting the `@llm_advance` header (e.g. dflash/integration.patch)
    # continue to apply cleanly without context conflicts.
    llm = llm.rstrip() + "\n\n" + "\n".join(extra_kernels) + "\n"

    llm_path.write_text(llm)
    storage_path.write_text(storage)
    print(f"Patched {prog_dir} (mode={mode}, stride={stride}, max_lag={max_lag})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("program_dir", type=Path, help="Path to programs/Quat3rnion/nemochonk/program")
    ap.add_argument("--mode", choices=("tier1", "tier2", "both"), default="both")
    ap.add_argument("--stride", type=int, default=2, help="Retrieval stride s (default: 2)")
    ap.add_argument("--max-lag", type=int, default=6, help="Max token lag before forced retrieval (default: 6)")
    args = ap.parse_args()
    apply_stridekv(args.program_dir, args.mode, args.stride, args.max_lag)


if __name__ == "__main__":
    main()
