"""Verify StrideKV Tier 1 (MTP p1 index reuse + 2048 crossing) and Tier 2 (target DSA reuse).

Runs all checks without a GPU or model weights via test-nemochonk-paged-kv.py's Loom IR
interpreter, and optionally executes the extracted kernels directly on amdgpu:gfx1151 via
`loom-test` when passed `--gpu`.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROGRAM = ROOT / "programs/Quat3rnion/nemochonk/program"
HDR_BIASED = 8704 + 40042496  # 40051200
CACHE_BIASED = HDR_BIASED + 256  # 40051456
MAGIC = 1398034980  # "STRD"
PAGE = 64
CONTEXT = 1 << 20


def load_interpreter():
    kv = runpy.run_path(str(Path(__file__).with_name("test-nemochonk-paged-kv.py")))
    orig_step = kv["Group"].step

    def step_with_negf(self, op, tag, rest, a, env, on):
        if op == "scalar.negf":
            return -a[0]
        return orig_step(self, op, tag, rest, a, env, on)

    kv["Group"].step = step_with_negf
    return kv


def make_scores_and_indices(n_rows: int, active_rows: list[int], pos_of: dict[int, int], seed: int):
    """Build deterministic non-zero scores and top-2048 indices with known lowest-scoring entries."""
    rng = np.random.default_rng(seed)
    scores = np.zeros((n_rows, 1048576), "<f4")
    indices = np.full((n_rows, 2048), -1, "<i4")
    lowest_by_row = {}
    for r in active_rows:
        p = pos_of[r]
        if p < 2048:
            indices[r, : p + 1] = np.arange(p + 1, dtype="<i4")
            scores[r, : p + 1] = rng.uniform(1.0, 10.0, size=p + 1).astype("<f4")
            lowest_by_row[r] = []
            continue
        # Pick 2048 unique positions including attention sinks [0..3], a needle at 512, and recent [p-3..p].
        must = [0, 1, 2, 3, 512, p - 3, p - 2, p - 1, p]
        pool = np.setdiff1d(np.arange(p + 1, dtype="<i4"), np.array(must, dtype="<i4"))
        rest = rng.choice(pool, size=2048 - len(must), replace=False)
        sel = np.concatenate([np.array(must, dtype="<i4"), rest])
        rng.shuffle(sel)
        indices[r] = sel
        # Assign strictly positive scores with 8 unique lowest-scoring non-must victims.
        sc = rng.uniform(5.0, 20.0, size=2048).astype("<f4")
        must_set = set(must)
        victim_slots = [i for i, idx in enumerate(sel) if int(idx) not in must_set][:8]
        for rank, slot in enumerate(victim_slots):
            # rank 0 is lowest (0.10), rank 7 is 8th lowest (0.80)
            sc[slot] = np.float32(0.10 * (rank + 1))
        scores[r, sel] = sc
        lowest_by_row[r] = [int(sel[s]) for s in victim_slots]
    return scores, indices, lowest_by_row


def test_tier1(kv, code):
    """Verify Tier 1 MTP p1 prep, crossing-2048 gate (2044..2047), and tail patching."""
    for name in ("stridekv_mtp_prep_1", "stridekv_mtp_cross_gate_1", "stridekv_mtp_patch_1"):
        assert name in code, f"missing Tier 1 kernel @{name}"

    def run_prep(pos, scores, indices, gate):
        kv["run"](code, "stridekv_mtp_prep_1", {
            "%pos": kv["Buffer"](np.array([pos], "<i4").view("u1")),
            "%scores": kv["Buffer"](scores.ravel().view("u1")),
            "%indices": kv["Buffer"](indices.ravel().view("u1")),
            "%gate": kv["Buffer"](np.array([gate], "<i4").view("u1")),
        })

    def run_gate(pos, gate, step_k):
        cg = np.full(1, -1, "<i4")
        pg = np.full(1, -1, "<i4")
        kv["run"](code, "stridekv_mtp_cross_gate_1", {
            "%pos": kv["Buffer"](np.array([pos], "<i4").view("u1")),
            "%gate": kv["Buffer"](np.array([gate], "<i4").view("u1")),
            "%step_k": step_k,
            "%cross_go": kv["Buffer"](cg.view("u1")),
            "%patch_go": kv["Buffer"](pg.view("u1")),
        })
        return int(cg[0]), int(pg[0])

    def run_patch(pos, indices, gate, step_k):
        kv["run"](code, "stridekv_mtp_patch_1", {
            "%pos": kv["Buffer"](np.array([pos], "<i4").view("u1")),
            "%indices": kv["Buffer"](indices.ravel().view("u1")),
            "%gate": kv["Buffer"](np.array([gate], "<i4").view("u1")),
            "%step_k": step_k,
        })

    # 1. Dense context (< 2044): Step 0 + Steps 1..4 append cleanly in order.
    scores, indices, _ = make_scores_and_indices(1, [0], {0: 100}, seed=11)
    run_prep(100, scores, indices, gate=1)
    np.testing.assert_array_equal(indices[0, :101], np.arange(101, dtype="<i4"))
    np.testing.assert_array_equal(indices[0, 101:], -1)
    for k in (1, 2, 3, 4):
        p = 100 + k
        cg, pg = run_gate(p, gate=1, step_k=k)
        assert (cg, pg) == (0, 1), f"dense p={p} k={k}: got {(cg, pg)}"
        run_patch(p, indices, gate=pg, step_k=k)
        np.testing.assert_array_equal(indices[0, : p + 1], np.arange(p + 1, dtype="<i4"))
        np.testing.assert_array_equal(indices[0, p + 1 :], -1)

    # 2. Crossing 2048 boundary: chains starting at 2044, 2045, 2046, 2047.
    for p0 in (2044, 2045, 2046, 2047):
        scores, indices, _ = make_scores_and_indices(1, [0], {0: p0}, seed=100 + p0)
        run_prep(p0, scores, indices, gate=1)
        # Step 0 must not touch dense IDs.
        np.testing.assert_array_equal(indices[0, : p0 + 1], np.arange(p0 + 1, dtype="<i4"))
        np.testing.assert_array_equal(indices[0, p0 + 1 :], -1)
        for k in (1, 2, 3, 4):
            p = p0 + k
            cg, pg = run_gate(p, gate=1, step_k=k)
            if p < 2048:
                assert (cg, pg) == (0, 1), f"p0={p0} k={k} p={p}: expected (0,1), got {(cg, pg)}"
                run_patch(p, indices, gate=pg, step_k=k)
                np.testing.assert_array_equal(indices[0, : p + 1], np.arange(p + 1, dtype="<i4"))
                np.testing.assert_array_equal(indices[0, p + 1 :], -1)
            else:
                # Crossing >= 2048: full exact indexer refresh runs (cg=1) and patch is skipped (pg=0),
                # so recent positions 2044..2047 are NEVER overwritten.
                assert (cg, pg) == (1, 0), f"p0={p0} k={k} p={p}: expected (1,0), got {(cg, pg)}"
                # Simulate full refresh output containing all recent positions [2044..p].
                refreshed = np.arange(p - 2047, p + 1, dtype="<i4")
                indices[0] = refreshed
                run_patch(p, indices, gate=pg, step_k=k)
                np.testing.assert_array_equal(indices[0], refreshed)
                for recent in range(2044, p + 1):
                    assert recent in indices[0], f"p0={p0} k={k}: lost recent pos {recent}"

    # 3. Sparse context (p0 = 2048 and p0 = 4096): 4 lowest-scoring moved to [2044..2047], patched cleanly.
    for p0 in (2048, 4096):
        scores, indices, lowest = make_scores_and_indices(1, [0], {0: p0}, seed=200 + p0)
        orig_set = set(indices[0].tolist())
        run_prep(p0, scores, indices, gate=1)
        assert set(indices[0].tolist()) == orig_set, "prep lost or duplicated indices"
        # lowest[0] goes to 2047, lowest[1] to 2046, lowest[2] to 2045, lowest[3] to 2044.
        assert indices[0, 2047] == lowest[0][0]
        assert indices[0, 2046] == lowest[0][1]
        assert indices[0, 2045] == lowest[0][2]
        assert indices[0, 2044] == lowest[0][3]
        keep_before = indices[0, :2044].copy()
        for sink in (0, 1, 2, 3, 512, p0 - 1, p0):
            assert sink in keep_before
        for k in (1, 2, 3, 4):
            p = p0 + k
            cg, pg = run_gate(p, gate=1, step_k=k)
            assert (cg, pg) == (0, 1), f"sparse p0={p0} k={k}: got {(cg, pg)}"
            run_patch(p, indices, gate=pg, step_k=k)
            assert indices[0, 2048 - k] == p
        np.testing.assert_array_equal(indices[0, :2044], keep_before)
        np.testing.assert_array_equal(indices[0, 2044:2048], np.array([p0 + 4, p0 + 3, p0 + 2, p0 + 1], "<i4"))

    # 4. Inactive gate (gate == 0): outputs (0, 0) and mutates nothing.
    cg, pg = run_gate(2049, gate=0, step_k=2)
    assert (cg, pg) == (0, 0)
    snap = indices.copy()
    run_prep(4096, scores, indices, gate=0)
    run_patch(4097, indices, gate=0, step_k=1)
    np.testing.assert_array_equal(indices, snap)
    print("OK: Tier 1 MTP p1 (dense, 2044-2047 crossing refresh, sparse 2048/4096 prep+patch, gate=0)")


def make_tier2_arena(row_slot_map: dict[int, int], row_pages: dict[int, dict[int, int]], seed: int):
    """Build compact origins table + arena containing L0 index-key pages at offset 0 and recurrent tails."""
    rng = np.random.default_rng(seed)
    n_rows = 16
    table_hdr = n_rows * 40
    map_bytes = (CONTEXT // PAGE) * 4
    table = np.zeros(table_hdr + n_rows * map_bytes, "u1")
    origins = table[:table_hdr].view("<i8").reshape(n_rows, 5)
    maps = table[table_hdr:].view("<i4").reshape(n_rows, -1)
    origins[:, 4] = table_hdr + np.arange(n_rows, dtype="<i8") * map_bytes

    # Reserve [0 .. 262144) for L0 Q8_0 index keys (up to 32 physical pages * 64 tok * 128 B = 262144 B).
    slot_stride = 131072  # >= 65792 B needed for header + 8 * 8192 B
    n_slots = max(row_slot_map.values(), default=0) + 1
    arena_size = HDR_BIASED + 262144 + n_slots * slot_stride
    arena = np.zeros(arena_size, "u1")

    for r, slot in row_slot_map.items():
        # @recurrent_base returns writer - 8704, so rbase + HDR_BIASED = 262144 + slot*slot_stride + HDR_BIASED.
        origins[r, 1] = 8704 + 262144 + slot * slot_stride
    for r, pmap in row_pages.items():
        for logical_page, phys_page in pmap.items():
            maps[r, logical_page] = phys_page
            # Fill physical page with deterministic non-zero i32 fingerprints.
            base = phys_page * PAGE * 128
            words = rng.integers(1, 0x7FFFFFFF, size=(PAGE, 32), dtype="<i4")
            arena[base : base + PAGE * 128] = words.view("u1").ravel()
    return table, origins, maps, arena, slot_stride


def read_hdr(arena: np.ndarray, origins: np.ndarray, row: int) -> np.ndarray:
    rbase = int(origins[row, 1]) - 8704
    off = rbase + HDR_BIASED
    return arena[off : off + 32].view("<i4").copy()


def write_hdr(arena: np.ndarray, origins: np.ndarray, row: int, words: np.ndarray) -> None:
    rbase = int(origins[row, 1]) - 8704
    off = rbase + HDR_BIASED
    arena[off : off + 32] = words.astype("<i4").view("u1")


def read_cache(arena: np.ndarray, origins: np.ndarray, row: int, layer: int) -> np.ndarray:
    rbase = int(origins[row, 1]) - 8704
    off = rbase + CACHE_BIASED + layer * 8192
    return arena[off : off + 8192].view("<i4").copy()


def read_fp(arena: np.ndarray, maps: np.ndarray, row: int, pos: int) -> np.ndarray:
    phys = int(maps[row, pos // PAGE]) * PAGE + (pos % PAGE)
    base = phys * 128
    return arena[base : base + 16].view("<i4").copy()


def test_tier2_adv1(kv, code):
    """Verify Tier 2 adv1: retrieve, reuse, stride refresh, max_lag=6 vs 7, fork fingerprint mismatch, rollback, short."""
    # Row 13 mapped to physical slot 1, forked to Row 14 at physical slot 2.
    table, origins, maps, arena, slot_stride = make_tier2_arena(
        row_slot_map={13: 1, 14: 2},
        row_pages={
            13: {4096 // PAGE: 1, 4160 // PAGE: 2},
            14: {4096 // PAGE: 3, 4160 // PAGE: 4},  # different continuation page at pos 4096!
        },
        seed=301,
    )

    def run_plan(row, pos):
        meta = np.zeros(8, "<i4")
        meta[7] = row
        dsa_pos = np.full(1, -99, "<i4")
        fl = np.full(2, -99, "<i4")
        kv["run"](code, "stridekv_plan_1", {
            "%origins": kv["Buffer"](table),
            "%meta": kv["Buffer"](meta.view("u1")),
            "%pos_in": kv["Buffer"](np.array([pos], "<i4").view("u1")),
            "%arena": kv["Buffer"](arena),
            "%l0_io": 0,
            "%dsa_pos": kv["Buffer"](dsa_pos.view("u1")),
            "%skv_flags": kv["Buffer"](fl.ravel().view("u1")),
        })
        return int(dsa_pos[0]), int(fl[0]), int(fl[1])

    def run_post(row, pos, fl, scores, indices, layer):
        meta = np.zeros(8, "<i4")
        meta[7] = row
        kv["run"](code, "stridekv_post_1", {
            "%origins": kv["Buffer"](table),
            "%meta": kv["Buffer"](meta.view("u1")),
            "%pos_in": kv["Buffer"](np.array([pos], "<i4").view("u1")),
            "%skv_flags": kv["Buffer"](np.array(fl, "<i4").view("u1")),
            "%scores": kv["Buffer"](scores.ravel().view("u1")),
            "%indices": kv["Buffer"](indices.ravel().view("u1")),
            "%arena": kv["Buffer"](arena),
            "%l0_io": 0,
            "%layer": layer,
        })

    # 1. Cold retrieval at pos=4096 -> mode=1, dsa_pos=4096
    dpos, mode, anc = run_plan(13, 4096)
    assert (dpos, mode, anc) == (4096, 1, 4096), (dpos, mode, anc)
    scores, indices, lowest = make_scores_and_indices(1, [0], {0: 4096}, seed=302)
    run_post(13, 4096, [mode, anc], scores, indices, layer=0)
    run_post(13, 4096, [mode, anc], scores, indices, layer=7)
    hdr = read_hdr(arena, origins, 13)
    assert int(hdr[0]) == MAGIC and int(hdr[1]) == 4096 and int(hdr[2]) == 0
    np.testing.assert_array_equal(hdr[3:7], read_fp(arena, maps, 13, 4096))
    cached_l0 = read_cache(arena, origins, 13, 0)
    assert np.count_nonzero(cached_l0) > 2000
    assert list(cached_l0[2040:2048]) == list(reversed(lowest[0][:8]))

    # 2. Next step pos=4097 (lag=1 <= 6, streak=0 < 1) -> mode=2 (REUSE), dsa_pos=-1
    dpos, mode, anc = run_plan(13, 4097)
    assert (dpos, mode, anc) == (-1, 2, 4096), (dpos, mode, anc)
    assert int(read_hdr(arena, origins, 13)[2]) == 1
    out_idx = np.zeros((1, 2048), "<i4")
    run_post(13, 4097, [mode, anc], scores, out_idx, layer=0)
    np.testing.assert_array_equal(out_idx[0, :2047], cached_l0[:2047])
    assert int(out_idx[0, 2047]) == 4097
    assert len(set(out_idx[0].tolist())) == 2048

    # 3. Stride refresh at pos=4098 (streak=1 == stride-1) -> mode=1 (RETRIEVE)
    dpos, mode, anc = run_plan(13, 4098)
    assert (dpos, mode, anc) == (4098, 1, 4098), (dpos, mode, anc)

    # 4. Forced refresh beyond max_lag: reset streak=0 at anchor=4096, test lag=6 (reuse) vs lag=7 (retrieve)
    h = read_hdr(arena, origins, 13)
    h[2] = 0
    write_hdr(arena, origins, 13, h)
    dpos, mode, anc = run_plan(13, 4096 + 6)
    assert (dpos, mode, anc) == (-1, 2, 4096), f"lag=6 should reuse, got {(dpos, mode, anc)}"
    out_idx = np.zeros((1, 2048), "<i4")
    run_post(13, 4096 + 6, [mode, anc], scores, out_idx, layer=0)
    np.testing.assert_array_equal(out_idx[0, :2042], cached_l0[:2042])
    np.testing.assert_array_equal(out_idx[0, 2042:2048], np.arange(4097, 4103, dtype="<i4"))

    h[2] = 0
    write_hdr(arena, origins, 13, h)
    dpos, mode, anc = run_plan(13, 4096 + 7)
    assert (dpos, mode, anc) == (4103, 1, 4103), f"lag=7 must force refresh, got {(dpos, mode, anc)}"

    # 5. Fork / restore to Row 14 with different continuation at anchor=4096 -> fingerprint mismatch forces mode=1!
    src_off = int(origins[13, 1]) - 8704 + HDR_BIASED
    dst_off = int(origins[14, 1]) - 8704 + HDR_BIASED
    arena[dst_off : dst_off + 65792] = arena[src_off : src_off + 65792]
    h14 = read_hdr(arena, origins, 14)
    h14[2] = 0
    write_hdr(arena, origins, 14, h14)
    assert not np.array_equal(read_fp(arena, maps, 13, 4096), read_fp(arena, maps, 14, 4096))
    dpos, mode, anc = run_plan(14, 4097)
    assert (dpos, mode, anc) == (4097, 1, 4097), f"fork fingerprint mismatch must force refresh, got {(dpos, mode, anc)}"

    # 6. Speculative rollback (pos <= anchor) on Row 13 -> forces mode=1!
    h[2] = 0
    write_hdr(arena, origins, 13, h)
    dpos, mode, anc = run_plan(13, 4096)
    assert (dpos, mode, anc) == (4096, 1, 4096), f"rollback pos==anchor must force refresh, got {(dpos, mode, anc)}"

    # 7. Short context (< 2048) clears magic and passes pos through.
    dpos, mode, anc = run_plan(13, 2047)
    assert (dpos, mode, anc) == (2047, 0, 0)
    assert int(read_hdr(arena, origins, 13)[0]) == 0


def test_tier2_batched(kv, code, tag: str, max_tok: int, max_sp: int, pm_len: int):
    """Verify Tier 2 batched kernels (8c, 16c, 32c) incl. batch-sync, max_lag, fork mismatch, rollback, crossing."""
    ll_base = 2 + max_sp
    # Use upper rows when available (13, 14, 15 for 32c; 5, 6, 7 for 16c; 1, 2, 3 for 8c).
    r_a, r_b, r_fork = (13, 14, 15) if max_sp == 16 else (5, 6, 7) if max_sp == 8 else (1, 2, 3)
    table, origins, maps, arena, _ = make_tier2_arena(
        row_slot_map={r_a: 0, r_b: 1, r_fork: 2},
        row_pages={
            r_a: {4096 // PAGE: 1, 4160 // PAGE: 2, 2046 // PAGE: 5},
            r_b: {5120 // PAGE: 6, 5184 // PAGE: 7},
            r_fork: {4096 // PAGE: 8, 4160 // PAGE: 9},  # different KV page at 4096 than r_a!
        },
        seed=400 + max_tok,
    )

    def make_batch(spans):
        meta = np.zeros(4 + 9 * max_sp, "<i4")
        pm = np.zeros(pm_len, "<i4")
        pos = np.full(max_tok, -1, "<i4")
        meta[0] = len(spans)
        pm[1] = len(spans)
        cur = 0
        for s, (row, start, llen) in enumerate(spans):
            meta[4 + 9 * s : 4 + 9 * s + 5] = [llen, start, 0, row, cur]
            pm[2 + s] = cur
            pm[ll_base + s] = llen
            pos[cur : cur + llen] = np.arange(start, start + llen, dtype="<i4")
            cur += llen
        pm[0] = cur
        return meta, pm, pos

    def run_plan(meta, pm, pos):
        dsa_pm = np.full(pm_len, -99, "<i4")
        dsa_pos = np.full(max_tok, -99, "<i4")
        fl = np.full((max_sp, 2), -99, "<i4")
        kv["run"](code, f"stridekv_plan_{tag}", {
            "%origins": kv["Buffer"](table),
            "%meta": kv["Buffer"](meta.view("u1")),
            "%pm_in": kv["Buffer"](pm.view("u1")),
            "%pos_in": kv["Buffer"](pos.view("u1")),
            "%arena": kv["Buffer"](arena),
            "%l0_io": 0,
            "%dsa_pm": kv["Buffer"](dsa_pm.view("u1")),
            "%dsa_pos": kv["Buffer"](dsa_pos.view("u1")),
            "%skv_flags": kv["Buffer"](fl.ravel().view("u1")),
        })
        return dsa_pm, dsa_pos, fl

    def run_post(meta, pm, pos, fl, scores, indices, layer, active_spans):
        kv["run"](code, f"stridekv_post_{tag}", {
            "%origins": kv["Buffer"](table),
            "%meta": kv["Buffer"](meta.view("u1")),
            "%pm_in": kv["Buffer"](pm.view("u1")),
            "%pos_in": kv["Buffer"](pos.view("u1")),
            "%skv_flags": kv["Buffer"](fl.ravel().view("u1")),
            "%scores": kv["Buffer"](scores.ravel().view("u1")),
            "%indices": kv["Buffer"](indices.ravel().view("u1")),
            "%arena": kv["Buffer"](arena),
            "%l0_io": 0,
            "%layer": layer,
        }, groups=[(s, 0, 0) for s in range(active_spans)])

    # 1. Epoch 0 (cold): 2 spans (r_a @ 4096 len 2, r_b @ 5120 len 2) -> both mode=1 (RETRIEVE)
    meta, pm, pos = make_batch([(r_a, 4096, 2), (r_b, 5120, 2)])
    dsa_pm, dsa_pos, fl = run_plan(meta, pm, pos)
    assert int(dsa_pm[0]) == 4
    assert list(fl[:2, 0]) == [1, 1]
    assert list(fl[:2, 1]) == [4096, 5120]
    np.testing.assert_array_equal(dsa_pos[:4], pos[:4])
    scores, indices, lowest = make_scores_and_indices(max_tok, [0, 2], {0: 4096, 2: 5120}, seed=500 + max_tok)
    run_post(meta, pm, pos, fl, scores, indices, layer=0, active_spans=2)
    run_post(meta, pm, pos, fl, scores, indices, layer=7, active_spans=2)
    cache_a0 = read_cache(arena, origins, r_a, 0)
    cache_b7 = read_cache(arena, origins, r_b, 7)
    assert list(cache_a0[2040:2048]) == list(reversed(lowest[0][:8]))
    assert list(cache_b7[2040:2048]) == list(reversed(lowest[2][:8]))

    # 2. Epoch 1 (reuse): r_a @ 4098 len 3 (max_p=4100, lag=4), r_b @ 5122 len 2 (max_p=5123, lag=3)
    meta, pm, pos = make_batch([(r_a, 4098, 3), (r_b, 5122, 2)])
    dsa_pm, dsa_pos, fl = run_plan(meta, pm, pos)
    assert int(dsa_pm[0]) == 0, f"expected full-batch skip (dsa_pm[0]==0), got {dsa_pm[0]}"
    assert list(fl[:2, 0]) == [2, 2]
    assert list(fl[:2, 1]) == [4096, 5120]
    np.testing.assert_array_equal(dsa_pos[:5], -1)
    out_idx = np.zeros((max_tok, 2048), "<i4")
    run_post(meta, pm, pos, fl, scores, out_idx, layer=0, active_spans=2)
    # Check each token of r_a (pos 4098, 4099, 4100 -> delta 2, 3, 4)
    for k, tok in enumerate((0, 1, 2)):
        delta = (4098 + k) - 4096
        np.testing.assert_array_equal(out_idx[tok, : 2048 - delta], cache_a0[: 2048 - delta])
        np.testing.assert_array_equal(out_idx[tok, 2048 - delta :], np.arange(4097, 4097 + delta, dtype="<i4"))
        assert len(set(out_idx[tok].tolist())) == 2048
    # Check r_b layer 7
    out_idx7 = np.zeros((max_tok, 2048), "<i4")
    run_post(meta, pm, pos, fl, scores, out_idx7, layer=7, active_spans=2)
    for k, tok in enumerate((3, 4)):
        delta = (5122 + k) - 5120
        np.testing.assert_array_equal(out_idx7[tok, : 2048 - delta], cache_b7[: 2048 - delta])
        np.testing.assert_array_equal(out_idx7[tok, 2048 - delta :], np.arange(5121, 5121 + delta, dtype="<i4"))

    # 3. Batch-synchronized stride force: reset r_a streak=0 while r_b still has streak=1 -> BOTH forced to mode=1!
    ha = read_hdr(arena, origins, r_a)
    ha[2] = 0
    write_hdr(arena, origins, r_a, ha)
    assert int(read_hdr(arena, origins, r_b)[2]) == 1
    meta, pm, pos = make_batch([(r_a, 4101, 2), (r_b, 5124, 2)])
    dsa_pm, dsa_pos, fl = run_plan(meta, pm, pos)
    assert int(dsa_pm[0]) == 4
    assert list(fl[:2, 0]) == [1, 1], f"batch-sync must force both spans to mode=1, got {fl[:2, 0]}"

    # 4. Forced refresh beyond max_lag: r_a streak=0, start=4101 len=3 -> max_p=4103 (lag=7 > 6) -> mode=1!
    meta, pm, pos = make_batch([(r_a, 4101, 3)])
    dsa_pm, dsa_pos, fl = run_plan(meta, pm, pos)
    assert int(dsa_pm[0]) == 3 and int(fl[0, 0]) == 1

    # 5. Fork / restore to r_fork with different continuation at 4096 -> fingerprint mismatch forces mode=1!
    src_off = int(origins[r_a, 1]) - 8704 + HDR_BIASED
    dst_off = int(origins[r_fork, 1]) - 8704 + HDR_BIASED
    arena[dst_off : dst_off + 65792] = arena[src_off : src_off + 65792]
    hf = read_hdr(arena, origins, r_fork)
    hf[2] = 0
    write_hdr(arena, origins, r_fork, hf)
    meta, pm, pos = make_batch([(r_fork, 4098, 2)])
    dsa_pm, dsa_pos, fl = run_plan(meta, pm, pos)
    assert int(dsa_pm[0]) == 2 and int(fl[0, 0]) == 1, f"fork mismatch must force mode=1, got {fl[0]}"

    # 6. Speculative rollback (start <= anchor) -> forces mode=1!
    meta, pm, pos = make_batch([(r_a, 4096, 2)])
    dsa_pm, dsa_pos, fl = run_plan(meta, pm, pos)
    assert int(dsa_pm[0]) == 2 and int(fl[0, 0]) == 1

    # 7. Boundary crossing (start=2046, llen=4 -> max_p=2049): mode=1 in plan, post clears magic (never caches dense).
    meta, pm, pos = make_batch([(r_a, 2046, 4)])
    dsa_pm, dsa_pos, fl = run_plan(meta, pm, pos)
    assert int(dsa_pm[0]) == 4 and int(fl[0, 0]) == 1
    run_post(meta, pm, pos, fl, scores, indices, layer=0, active_spans=1)
    assert int(read_hdr(arena, origins, r_a)[0]) == 0


def test_gpu(llm_path: Path):
    """Compile and execute extracted StrideKV kernels directly on amdgpu:gfx1151 via loom-test."""
    import json

    tool = str(Path(os.environ["LOOM_BIN"]) / "loom-test") if "LOOM_BIN" in os.environ else shutil.which("loom-test")
    assert tool, "loom-test not found on PATH or LOOM_BIN"
    llm = llm_path.read_text()

    wanted_funcs = ("recurrent_base", "kv_map", "kv_row")
    wanted_kernels = ["stridekv_mtp_prep_1", "stridekv_mtp_cross_gate_1", "stridekv_mtp_patch_1"]
    has_tier2 = "@stridekv_plan_1(" in llm
    if has_tier2:
        wanted_kernels += ["stridekv_plan_1", "stridekv_post_1", "stridekv_plan_32c", "stridekv_post_32c"]

    code = []
    for fn in wanted_funcs:
        m = re.search(rf"^func\.def inline @{fn}\(.*?^\}}$", llm, re.M | re.S)
        assert m, f"missing helper @{fn}"
        code.append(m[0])
    for kn in wanted_kernels:
        m = re.search(rf'^kernel\.def export\("{kn}"\) @{kn}\(.*?^\}}$', llm, re.M | re.S)
        assert m, f"missing kernel @{kn}"
        code.append(m[0])

    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s)
        cases = []

        def npy_dtype(arr: np.ndarray) -> str:
            if arr.dtype == np.float32:
                return "f32"
            if arr.dtype in (np.uint8, np.int8):
                return "i8"
            return "i32"

        def add_buf(cid: str, name: str, arr: np.ndarray, types: dict[str, str]):
            a = np.ascontiguousarray(arr).reshape(-1)
            if a.dtype == np.uint8:
                a = a.view(np.int8)
            path = f"{cid}_{name}.npy"
            np.save(tmp / path, a)
            types[name] = f"tensor<{a.size}x{npy_dtype(a)}>"
            code.append(f'  %{name} = check.file.read.npy path("{path}") : {types[name]}')

        def expect_buf(cid: str, name: str, arr: np.ndarray, types: dict[str, str]):
            add_buf(cid, name + "_exp", arr, types)
            code.append(f"  check.expect.bitwise actual(%{name}) expected(%{name}_exp) : {types[name]}")

        # Case 1: Tier 1 crossing 2048 (p0=2046 -> Step 1 p=2047 patch, Step 2 p=2048 cross=1/patch=0)
        cases.append("tier1_cross_2046")
        t = {}
        code.append("check.case public @tier1_cross_2046 {")
        scores_c, idx_c, _ = make_scores_and_indices(1, [0], {0: 2046}, seed=701)
        idx_want = idx_c.copy()
        idx_want[0, 2047] = 2047
        add_buf("t1c", "p0", np.array([2046], "<i4"), t)
        add_buf("t1c", "p1", np.array([2047], "<i4"), t)
        add_buf("t1c", "p2", np.array([2048], "<i4"), t)
        add_buf("t1c", "gate", np.array([1], "<i4"), t)
        add_buf("t1c", "scores", scores_c, t)
        add_buf("t1c", "idx", idx_c, t)
        add_buf("t1c", "cg1", np.array([-1], "<i4"), t)
        add_buf("t1c", "pg1", np.array([-1], "<i4"), t)
        add_buf("t1c", "cg2", np.array([-1], "<i4"), t)
        add_buf("t1c", "pg2", np.array([-1], "<i4"), t)
        code.append("  %k1 = check.literal value(1) : index")
        code.append("  %k2 = check.literal value(2) : index")
        code.append(f"  kernel.launch @stridekv_mtp_prep_1(%p0, %scores, %idx, %gate) : ({t['p0']}, {t['scores']}, {t['idx']}, {t['gate']})")
        code.append(f"  kernel.launch @stridekv_mtp_cross_gate_1(%p1, %gate, %k1, %cg1, %pg1) : ({t['p1']}, {t['gate']}, index, {t['cg1']}, {t['pg1']})")
        code.append(f"  kernel.launch @stridekv_mtp_patch_1(%p1, %idx, %pg1, %k1) : ({t['p1']}, {t['idx']}, {t['pg1']}, index)")
        code.append(f"  kernel.launch @stridekv_mtp_cross_gate_1(%p2, %gate, %k2, %cg2, %pg2) : ({t['p2']}, {t['gate']}, index, {t['cg2']}, {t['pg2']})")
        code.append(f"  kernel.launch @stridekv_mtp_patch_1(%p2, %idx, %pg2, %k2) : ({t['p2']}, {t['idx']}, {t['pg2']}, index)")
        expect_buf("t1c", "cg1", np.array([0], "<i4"), t)
        expect_buf("t1c", "pg1", np.array([1], "<i4"), t)
        expect_buf("t1c", "cg2", np.array([1], "<i4"), t)
        expect_buf("t1c", "pg2", np.array([0], "<i4"), t)
        expect_buf("t1c", "idx", idx_want, t)
        code.extend(["  check.return", "}"])

        # Case 2: Tier 1 sparse p0=2048 -> prep moves 4 lowest victims to [2044..2047], Steps 1..4 patch 2049..2052
        cases.append("tier1_sparse_2048")
        t = {}
        code.append("check.case public @tier1_sparse_2048 {")
        scores_s, idx_s, lowest_s = make_scores_and_indices(1, [0], {0: 2048}, seed=702)
        # Compute exact expected post-prep+patch indices via our Python interpreter on the same inputs
        kv_ref = load_interpreter()
        code_ref = kv_ref["functions"](llm)
        idx_ref = idx_s.copy()
        kv_ref["run"](code_ref, "stridekv_mtp_prep_1", {
            "%pos": kv_ref["Buffer"](np.array([2048], "<i4").view("u1")),
            "%scores": kv_ref["Buffer"](scores_s.ravel().view("u1")),
            "%indices": kv_ref["Buffer"](idx_ref.ravel().view("u1")),
            "%gate": kv_ref["Buffer"](np.array([1], "<i4").view("u1")),
        })
        assert idx_ref[0, 2047] == lowest_s[0][0] and idx_ref[0, 2044] == lowest_s[0][3]
        for k in (1, 2, 3, 4):
            idx_ref[0, 2048 - k] = 2048 + k
        add_buf("t1s", "p0", np.array([2048], "<i4"), t)
        add_buf("t1s", "gate", np.array([1], "<i4"), t)
        add_buf("t1s", "scores", scores_s, t)
        add_buf("t1s", "idx", idx_s, t)
        add_buf("t1s", "cg", np.array([-1], "<i4"), t)
        add_buf("t1s", "pg", np.array([-1], "<i4"), t)
        code.append(f"  kernel.launch @stridekv_mtp_prep_1(%p0, %scores, %idx, %gate) : ({t['p0']}, {t['scores']}, {t['idx']}, {t['gate']})")
        for k in (1, 2, 3, 4):
            add_buf("t1s", f"pk{k}", np.array([2048 + k], "<i4"), t)
            code.append(f"  %k{k} = check.literal value({k}) : index")
            code.append(f"  kernel.launch @stridekv_mtp_cross_gate_1(%pk{k}, %gate, %k{k}, %cg, %pg) : ({t[f'pk{k}']}, {t['gate']}, index, {t['cg']}, {t['pg']})")
            code.append(f"  kernel.launch @stridekv_mtp_patch_1(%pk{k}, %idx, %pg, %k{k}) : ({t[f'pk{k}']}, {t['idx']}, {t['pg']}, index)")
        expect_buf("t1s", "cg", np.array([0], "<i4"), t)
        expect_buf("t1s", "pg", np.array([1], "<i4"), t)
        expect_buf("t1s", "idx", idx_ref, t)
        code.extend(["  check.return", "}"])

        if has_tier2:
            # Case 3: Tier 2 adv1 retrieve -> reuse -> lag=7 refresh -> fork fingerprint mismatch
            cases.append("tier2_adv1_lifecycle")
            t = {}
            code.append("check.case public @tier2_adv1_lifecycle {")
            table, origins, maps, arena, _ = make_tier2_arena(
                row_slot_map={13: 0, 14: 1},
                row_pages={13: {4096 // PAGE: 1}, 14: {4096 // PAGE: 2}},
                seed=703,
            )
            scores2, idx2, _ = make_scores_and_indices(1, [0], {0: 4096}, seed=704)
            # Compute expected materialized output on reuse at pos=4098 via reference interpreter
            arena_ref = arena.copy()
            meta13 = np.zeros(8, "<i4")
            meta13[7] = 13
            meta14 = np.zeros(8, "<i4")
            meta14[7] = 14
            kv_ref["run"](code_ref, "stridekv_post_1", {
                "%origins": kv_ref["Buffer"](table),
                "%meta": kv_ref["Buffer"](meta13.view("u1")),
                "%pos_in": kv_ref["Buffer"](np.array([4096], "<i4").view("u1")),
                "%skv_flags": kv_ref["Buffer"](np.array([1, 4096], "<i4").view("u1")),
                "%scores": kv_ref["Buffer"](scores2.ravel().view("u1")),
                "%indices": kv_ref["Buffer"](idx2.ravel().view("u1")),
                "%arena": kv_ref["Buffer"](arena_ref),
                "%l0_io": 0,
                "%layer": 0,
            })
            out_want = np.zeros((1, 2048), "<i4")
            kv_ref["run"](code_ref, "stridekv_post_1", {
                "%origins": kv_ref["Buffer"](table),
                "%meta": kv_ref["Buffer"](meta13.view("u1")),
                "%pos_in": kv_ref["Buffer"](np.array([4098], "<i4").view("u1")),
                "%skv_flags": kv_ref["Buffer"](np.array([2, 4096], "<i4").view("u1")),
                "%scores": kv_ref["Buffer"](scores2.ravel().view("u1")),
                "%indices": kv_ref["Buffer"](out_want.ravel().view("u1")),
                "%arena": kv_ref["Buffer"](arena_ref),
                "%l0_io": 0,
                "%layer": 0,
            })
            # Also pre-populate Row 14's header with Row 13's cached header (streak=0) for fork-mismatch test!
            src_h = int(origins[13, 1]) - 8704 + HDR_BIASED
            dst_h = int(origins[14, 1]) - 8704 + HDR_BIASED
            arena_fork = arena.copy()
            arena_fork[dst_h : dst_h + 32] = arena_ref[src_h : src_h + 32]

            add_buf("t2", "origins", table, t)
            add_buf("t2", "arena", arena_fork, t)
            add_buf("t2", "meta13", meta13, t)
            add_buf("t2", "meta14", meta14, t)
            add_buf("t2", "p4096", np.array([4096], "<i4"), t)
            add_buf("t2", "p4098", np.array([4098], "<i4"), t)
            add_buf("t2", "p4103", np.array([4103], "<i4"), t)
            add_buf("t2", "scores", scores2, t)
            add_buf("t2", "idx_in", idx2, t)
            add_buf("t2", "idx_out", np.zeros((1, 2048), "<i4"), t)
            add_buf("t2", "dp_ret", np.array([-9], "<i4"), t)
            add_buf("t2", "fl_ret", np.array([-9, -9], "<i4"), t)
            add_buf("t2", "dp_reu", np.array([-9], "<i4"), t)
            add_buf("t2", "fl_reu", np.array([-9, -9], "<i4"), t)
            add_buf("t2", "dp_lag", np.array([-9], "<i4"), t)
            add_buf("t2", "fl_lag", np.array([-9, -9], "<i4"), t)
            add_buf("t2", "dp_frk", np.array([-9], "<i4"), t)
            add_buf("t2", "fl_frk", np.array([-9, -9], "<i4"), t)
            code.append("  %o0 = check.literal value(0) : offset")
            code.append("  %l0 = check.literal value(0) : index")
            # 1. Cold retrieval at 4096
            code.append(f"  kernel.launch @stridekv_plan_1(%origins, %meta13, %p4096, %arena, %o0, %dp_ret, %fl_ret) : ({t['origins']}, {t['meta13']}, {t['p4096']}, {t['arena']}, offset, {t['dp_ret']}, {t['fl_ret']})")
            code.append(f"  kernel.launch @stridekv_post_1(%origins, %meta13, %p4096, %fl_ret, %scores, %idx_in, %arena, %o0, %l0) : ({t['origins']}, {t['meta13']}, {t['p4096']}, {t['fl_ret']}, {t['scores']}, {t['idx_in']}, {t['arena']}, offset, index)")
            # 2. Reuse at 4098 -> mode=2, dpos=-1, materialized idx_out matches out_want bit-for-bit!
            code.append(f"  kernel.launch @stridekv_plan_1(%origins, %meta13, %p4098, %arena, %o0, %dp_reu, %fl_reu) : ({t['origins']}, {t['meta13']}, {t['p4098']}, {t['arena']}, offset, {t['dp_reu']}, {t['fl_reu']})")
            code.append(f"  kernel.launch @stridekv_post_1(%origins, %meta13, %p4098, %fl_reu, %scores, %idx_out, %arena, %o0, %l0) : ({t['origins']}, {t['meta13']}, {t['p4098']}, {t['fl_reu']}, {t['scores']}, {t['idx_out']}, {t['arena']}, offset, index)")
            # 3. Forced refresh at 4103 (lag=7 > 6, streak=1) -> mode=1, dpos=4103
            code.append(f"  kernel.launch @stridekv_plan_1(%origins, %meta13, %p4103, %arena, %o0, %dp_lag, %fl_lag) : ({t['origins']}, {t['meta13']}, {t['p4103']}, {t['arena']}, offset, {t['dp_lag']}, {t['fl_lag']})")
            # 4. Forked Row 14 (valid header & streak=0 copied from Row 13, but different KV page at 4096) -> fingerprint mismatch forces mode=1!
            code.append(f"  kernel.launch @stridekv_plan_1(%origins, %meta14, %p4098, %arena, %o0, %dp_frk, %fl_frk) : ({t['origins']}, {t['meta14']}, {t['p4098']}, {t['arena']}, offset, {t['dp_frk']}, {t['fl_frk']})")
            expect_buf("t2", "dp_ret", np.array([4096], "<i4"), t)
            expect_buf("t2", "fl_ret", np.array([1, 4096], "<i4"), t)
            expect_buf("t2", "dp_reu", np.array([-1], "<i4"), t)
            expect_buf("t2", "fl_reu", np.array([2, 4096], "<i4"), t)
            expect_buf("t2", "idx_out", out_want, t)
            expect_buf("t2", "dp_lag", np.array([4103], "<i4"), t)
            expect_buf("t2", "fl_lag", np.array([1, 4103], "<i4"), t)
            expect_buf("t2", "dp_frk", np.array([4098], "<i4"), t)
            expect_buf("t2", "fl_frk", np.array([1, 4098], "<i4"), t)
            code.extend(["  check.return", "}"])

        (tmp / "cases.loom").write_text("\n\n".join(code) + "\n")
        res = subprocess.run(
            [tool, "cases.loom", "--device=amdgpu", "--target=amdgpu:gfx1151"],
            cwd=tmp, text=True, capture_output=True,
        )
        if res.returncode != 0:
            sys.exit(f"FAIL --gpu loom-test:\n{res.stdout}\n{res.stderr}")
        report = json.loads(res.stdout)
        assert report["sample_count"] == len(cases) and all(s["passed"] for s in report["samples"]), res.stdout
        print(f"OK: amdgpu:gfx1151 loom-test passed ({len(cases)} hardware check cases: {', '.join(cases)})")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=PROGRAM / "llm.loom")
    ap.add_argument("--gpu", action="store_true", help="also execute kernels on amdgpu:gfx1151 via loom-test")
    args = ap.parse_args()

    kv = load_interpreter()
    code = kv["functions"](args.source.read_text())
    test_tier1(kv, code)
    if "stridekv_plan_1" in code:
        test_tier2_adv1(kv, code)
        for tag, max_tok, max_sp, pm_len in (("8c", 8, 4, 16), ("16c", 16, 8, 32), ("32c", 32, 16, 64)):
            test_tier2_batched(kv, code, tag, max_tok, max_sp, pm_len)
        print("OK: Tier 2 target DSA reuse (1, 8c, 16c, 32c: retrieve/reuse, batch-sync, max_lag, fork mismatch, rollback, crossing)")
    if args.gpu:
        test_gpu(args.source)


if __name__ == "__main__":
    main()
