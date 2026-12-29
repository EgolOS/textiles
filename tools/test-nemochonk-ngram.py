"""Exercise the 6-gram proposal kernels without weights or a GPU."""
from pathlib import Path
import runpy

import numpy as np


def check(kv, code, lanes, history, anchor, continuation):
    width = 8 // lanes
    meta = np.zeros(40, "<i4")
    meta[:4] = lanes, 2, 0, 8
    tokens = np.zeros((lanes, width), "<i4")
    carry = np.zeros((4, 332032 // 4), "<i4")
    need = np.full(lanes, -1, "<i4")
    for s in range(lanes):
        # Put the request in a different physical row and use distinct IDs.
        row = 3 - s
        start = 69632 // 4
        carry[row, start:start + len(history)] = np.array(history) + s * 100
        tokens[s, 0] = anchor + s * 100
        meta[4 + 9*s:11 + 9*s] = width, len(history), 0, row, s * width, 0, 5 | (width << 8)
    args = {"%meta": meta, "%tokens": tokens, "%carry": carry, "%need_mtp": need}
    kv["run"](code, f"ngram_propose_{lanes}", {k: kv["Buffer"](v.ravel().view("u1")) for k, v in args.items()}, lanes)
    if continuation:
        np.testing.assert_array_equal(need, 0, err_msg=f"{lanes} lane(s), history {history}")
        expected = np.full_like(tokens, -1)
        draft = [anchor, *continuation[:width - 1]]
        expected[:, :len(draft)] = np.array(draft) + 100 * np.arange(lanes)[:, None]
        np.testing.assert_array_equal(tokens, expected)
    else:
        np.testing.assert_array_equal(need, 5 if lanes == 1 else 1)


def check_mixed(kv, code, lanes, cursor, hit):
    # Proposal sees the original packet, before the verifier packs it into 4K.
    last = lanes - 1
    meta = np.zeros(4 + 16 * 9, "<i4")
    meta[:4] = lanes, 2, 0, cursor + 4
    spans = meta[4:].reshape(16, 9)
    spans[0, :7] = cursor - (last - 1), 0, 0, 0, 0, 0, 64
    for i in range(1, last):
        spans[i, :7] = 1, 0, 0, i, cursor - last + i, 0, 1
    history = [1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5]
    spans[last, :7] = 4, len(history), 0, last, cursor, 0, 5 | (4 << 8)
    carry = np.zeros((lanes, 332032 // 4), "<i4")
    start = 69632 // 4
    carry[last, start:start + len(history)] = history
    tokens = np.full(8192, 3, "<i4")
    tokens[cursor:cursor + 4] = [6 if hit else 10, 0, 0, 0]
    expected = tokens.copy()
    # Two spans can copy three tokens. Larger batches can copy only one.
    draft = [7, 8, 9] if lanes == 2 else [7, -1, -1]
    expected[cursor + 1:cursor + 4] = draft if hit else [0, -1, -1]
    need = np.full(lanes, -1, "<i4")
    args = dict(meta=meta, tokens=tokens, carry=carry, need_mtp=need)

    def launch(kernel, **kwargs):
        buffers = {"%" + k: kv["Buffer"](v.ravel().view("u1")) for k, v in args.items()}
        kv["run"](code, f"{kernel}_{lanes}", buffers, **kwargs)

    launch("ngram_propose")
    np.testing.assert_array_equal(tokens, expected)
    assert need[last] == (0 if hit else 1)
    if not hit:
        # Sample the anchor's first tile and the workgroup that sets the MTP mask.
        table = np.zeros((11, 3072), "<u2")
        table[10] = 0x3f80  # BF16 1.0
        out = np.zeros((lanes, 3072), "<f4")
        args.update(embedding=table, e_out=out, h_out=np.zeros_like(out),
                    pos_out=np.zeros(lanes, "<i4"), row_out=np.zeros(16, "<i4"),
                    go_mask_out=np.zeros(1, "<i4"), pm_out=np.zeros(32, "<i4"))
        launch("mtp_prep", groups=[(0, 0, 0), (0, last, 0)])
        assert args["go_mask_out"][0] == 1 << last
        assert args["row_out"][last] == last
        if lanes == 8:  # This width pads its row map to 16 entries.
            np.testing.assert_array_equal(args["row_out"][8:], -1)
        np.testing.assert_array_equal(out[last, :128], 1.0)


if __name__ == "__main__":
    kv = runpy.run_path(str(Path(__file__).with_name("test-nemochonk-paged-kv.py")))
    prog_dir = kv["ROOT"] / kv["PROGRAM"]
    sources = [(prog_dir / "llm.loom").read_text()]
    motif_dir = prog_dir.parent / "motif"
    if motif_dir.is_dir():
        sources.extend(p.read_text() for p in sorted(motif_dir.glob("*.loom")))
    code = kv["functions"]("\n".join(sources))
    for lanes in (1, 2, 4):
        # Fewer than 7 history tokens (or a 4-gram-only match) falls through to MTP.
        check(kv, code, lanes, [3, 4, 3, 4, 3], 4, [])
        check(kv, code, lanes, [1, 2, 3, 4, 5, 6], 6, [])
        check(kv, code, lanes, [3, 4, 5, 6, 8, 9, 10, 11, 3, 4, 5], 6, [])
        # A 6-gram match drafts up to width - 1 continuation tokens and skips MTP.
        check(kv, code, lanes, [7, 8, 3, 4, 5, 6, 9, 3, 4, 5, 6, 10, 7, 8, 3, 4, 5], 6, [9, 3, 4, 5, 6, 10, 7])
        # Most recent 6-gram match wins.
        check(kv, code, lanes, [1, 2, 3, 4, 5, 6, 99, 1, 2, 3, 4, 5, 6, 42, 43, 1, 2, 3, 4, 5], 6, [42, 43, 1, 2, 3, 4, 5])
    print("OK: 6-gram minimum, misses, draft cap and most-recent match for 1, 2 and 4 lanes")
    for lanes in (2, 4, 8, 16):
        for cursor in (4095, 4096, 8188):
            for hit in (True, False):
                check_mixed(kv, code, lanes, cursor, hit)
    print("OK: mixed-span proposals across 4K and through the final 8K packet slot")
