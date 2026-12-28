"""Check NemoChonk's exported prefill MoE chain.

For a gfx1151 comparison, pass --device amdgpu --baseline old.loom and
--parameter PATH to the prepared, coalesced parameter directory. Use the
GPU and quiet build gates. Only the projections use real checkpoint data;
the route and latent fixtures are synthetic. No server is needed.
"""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np


LLM = Path(__file__).resolve().parents[1] / "programs/Quat3rnion/nemochonk/program/llm.loom"


def chain(src, prefix):
    calls = re.findall(r"kernel.launch @pp_moe_(\w+)\(([^)]+)\)", src)
    return [(op, args.split(", ")) for op, args in calls
            if op != "round" and f"%{prefix}_" in args]


def check_graph(src):
    sizes = dict(re.findall(r"(%\w+) = index.constant (\d+) : offset", src))
    for prefix in ("apf", "vpf"):
        calls = chain(src, prefix)
        stages = ["route", "hist", "sort", "scatter", "w1", "w2", "mix_norm_pack"]
        assert [op for op, _ in calls] == stages * 28, f"{prefix}: incomplete MoE pipeline"
        for i in range(0, len(calls), len(stages)):
            route, hist, sort, scatter, up, down, mix = [args for _, args in calls[i:i+len(stages)]]
            assert hist == scatter == [route[2], up[3], mix[-1]]
            assert sort == [up[3]] and down[3] == up[3]
            assert down[0] == up[-1] and mix[:2] == [down[-1], route[3]]
            assert int(sizes[up[3]+"_bytes"]) == (832*4 + 40960 + 512 + 40*512)*4
            assert int(sizes[up[-1]+"b"]) == 40960*4096*2
            assert int(sizes[down[-1]+"b"]) == 40960*768*2

    # Check that each pair of routes writes the exact halves consumed by the joint chain.
    views = {name: (base, offset) for name, base, offset in re.findall(
        r"(%\w+) = buffer.view (%joint_\w+)\[(%\w+)\]", src)}
    routes = [chain(src, side + "_apf") for side in ("left", "right")]
    assert all([op for op, _ in panel] == ["route"] * 28 for panel in routes)
    paired = re.findall(r"kernel.launch @pp_moe8_(\w+)\(([^)]+)\)", src)
    assert [op for op, _ in paired] == stages[1:] * 28
    lookup = "%pp_relu2" in src
    if lookup:
        # Shared dense projections use the table even before the first routed layer.
        assert int(sizes["%pp_relu2_bytes"]) == 65536*2
        users = re.findall(r"kernel.launch @(\w+)\([^\n)]*%pp_relu2\b", src)
        assert users[0] == "pp_fill_relu2" and len(users) == 1 + 2*32 + 28
        assert users.count("pp_fill_relu2") == 1 and users.count("pp_moe8_w1") == 28
        assert sum(name.startswith("shared_pp_linear_") for name in users) == 2*32
        init = src.index("kernel.launch @pp_fill_relu2(%pp_relu2)")
        assert "command.concurrent" not in src[src.index("scf.if %pp_wide_advance {"):init]
    # The two 768-wide projections may run together. They must write disjoint halves of W1's input.
    projections = [re.findall(r"kernel.launch @pp_linear_768x3072_2048_bf16\([^,]+, [^,]+, (%"
                              + side + r"_apf_\w+),", src) for side in ("left", "right")]
    assert all(len(panel) == 28 for panel in projections)
    for i in range(0, len(paired), 6):
        hist, sort, scatter, up, down, mix = [a.split(", ") for _, a in paired[i:i+6]]
        for field, base in ((2, hist[0]), (3, mix[1])):
            assert int(sizes[base+"_mid"]) == 4096*10*4
            assert int(sizes[base+"_sz"]) == 8192*10*4
            for panel, offset in zip(routes, ("%pp_zero", base+"_mid")):
                assert views[panel[i // 6][1][field]] == (base, offset)
        assert int(sizes[up[0]+"_mid"]) == 4096*768*2
        assert int(sizes[up[0]+"_sz"]) == 8192*768*2
        for panel, offset in zip(projections, ("%pp_zero", up[0]+"_mid")):
            assert views[panel[i // 6]] == (up[0], offset)
        assert hist == scatter and hist[1:] == [up[3], "%pp_joint_meta"]
        assert up[5:] == (["%pp_relu2"] if lookup else [])
        assert sort == [up[3]] and down[3] == up[3] and down[0] == up[4]
        assert mix[0] == down[-1] and mix[-1] == "%pp_joint_meta"
        assert int(sizes[up[3]+"_sz"]) == (1152*4 + 81920 + 512 + 80*512)*4
        suffix = "_bytes" if up[4] == "%projection_slab" else "_sz"
        assert int(sizes[up[4]+suffix]) == 81920*4096*2
        assert int(sizes[down[-1]+"_sz"]) == 81920*768*2


def weights(directory, tmp):
    for path in sorted(directory.glob("layers_*.safetensors")):
        with path.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(length))
        prefix = "layers.5.experts.ALL."
        if prefix + "w1.weight" not in header:
            continue
        for stage in (1, 2):
            for name, suffix in (("w", ""), ("s", "_scale")):
                lo, hi = header[f"{prefix}w{stage}.weight{suffix}"]["data_offsets"]
                data = np.memmap(path, mode="r", dtype="<i4", offset=8+length+lo,
                                 shape=((hi-lo)//4,))
                np.save(tmp / f"{name}{stage}.npy", data)
        return
    raise ValueError("Missing layer 5")


def _extract_kernel(src, symbol):
    m = re.search(rf'^kernel\.def\b[^\n]*export\("{re.escape(symbol)}"\)', src, re.M)
    if not m:
        raise ValueError(f"Missing kernel {symbol}")
    start = m.start()
    return src[start:src.index("\n}", src.index("} launch(", start)) + 2]


def _has_w1_2b(src):
    return bool(re.search(r'^kernel\.def\b[^\n]*export\("qt_prep_w1_scales_2b(?:_k|_s1)"\)', src, re.M))


def _has_w1_2b_staged(src):
    return bool(re.search(r'^kernel\.def\b[^\n]*export\("qt_prep_w1_scales_2b_k"\)', src, re.M))


def _pack_w1_scales(src, in_path, out_path, args, tmp):
    n_in = 50331648 // 4
    if _has_w1_2b_staged(src):
        k = _extract_kernel(src, "qt_prep_w1_scales_2b_k")
        n_out = 50333696 // 4
        ir = "\n".join([
            k,
            "check.case public @pack_w1_case {",
            "  %z64 = check.literal value(0) : i64",
            f'  %in = check.file.read.npy path("{in_path}") : tensor<{n_in}xi32>',
            f"  %out = check.generate.fill value(0) : tensor<{n_out}xi32>",
            f"  kernel.launch @qt_prep_w1_scales_2b_k(%z64, %out, %in) : (i64, tensor<{n_out}xi32>, tensor<{n_in}xi32>)",
            f'  check.file.write.npy value(%out) path("{out_path.name}") mode(always) : tensor<{n_out}xi32>',
            "  check.return",
            "}",
            "",
        ])
    else:
        s1_k = _extract_kernel(src, "qt_prep_w1_scales_2b_s1")
        s2_k = _extract_kernel(src, "qt_prep_w1_scales_2b_s2")
        ir = "\n".join([
            s1_k,
            s2_k,
            "check.case public @pack_w1_case {",
            f'  %s1 = check.file.read.npy path("{in_path}") : tensor<{n_in}xi32>',
            f"  kernel.launch @qt_prep_w1_scales_2b_s1(%s1) : (tensor<{n_in}xi32>)",
            f"  kernel.launch @qt_prep_w1_scales_2b_s2(%s1) : (tensor<{n_in}xi32>)",
            f'  check.file.write.npy value(%s1) path("{out_path.name}") mode(always) : tensor<{n_in}xi32>',
            "  check.return",
            "}",
            "",
        ])
    exe = Path(os.environ["LOOM_BIN"]) / "loom-test" if "LOOM_BIN" in os.environ else "loom-test"
    return subprocess.run(
        [exe, "-", f"--device={args.device}", "--target=amdgpu:gfx1151",
         f"--file-output-root={out_path.parent}"],
        input=ir, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )


def module(src, tag, tmp, benchmark, s1_name="s1", paired=False, inputs=""):
    calls = chain(src, "apf")
    steps = calls[1:next(i for i, (name, _) in enumerate(calls) if name == "mix_norm_pack")+1]
    perm = steps[0][1][1]
    size = int(re.search(perm + r"_bytes = index.constant (\d+)", src)[1]) // 4
    s1_size = (50333696 // 4) if _has_w1_2b_staged(src) else (50331648 // 4)
    shapes = dict(ids=40960, perm=size, meta=6, x=4096*768//2, w1=805306368//4,
                  s1=s1_size, mid=335544320//4, w2=805306368//4, s2=50331648//4,
                  y=62914560//4, coeff=40960, norm=384, out=4096*768//2)
    prefix = "pp_moe8_" if paired else "pp_moe_"
    if paired:
        shapes["perm"] = 1152*4 + 81920 + 512 + 80*512
        for key in ("ids", "x", "mid", "y", "coeff", "out"):
            shapes[key] *= 2
    names = {"hist": "ids perm meta", "sort": "perm" if len(steps)>4 else "ids perm meta",
             "scatter": "ids perm meta", "w1": "x w1 s1 perm mid",
             "w2": "mid w2 s2 perm y", "mix_norm_pack": "y coeff norm out meta"}
    lines = re.findall(r"^amdgpu\.target<[^>]+> @qt_km_pf_w32 \{[^\n]*\}", src, re.M)
    lines += re.findall(r"^(?:low\.)?func\.def inline [^\n]*@(?:pp_moe8?_|qt_pf_|qt_wide_).*?^}", src, re.M | re.S)
    lookup = paired and "kernel.launch @pp_fill_relu2(%pp_relu2)" in src
    if lookup:
        lines.append(_extract_kernel(src, "pp_fill_relu2"))
        shapes["table"] = 65536 // 2
        names["w1"] += " table"
    for op, _ in steps:
        lines.append(_extract_kernel(src, prefix + op))
    lines.append(f"check.case public @{tag}_case {{")
    for name, n in shapes.items():
        fname = s1_name if name == "s1" else name
        if name == "x" and "%x0_k0 = vector.slice %act_k0[0]" in _extract_kernel(src, "pp_moe_w1"):
            fname = "x_fragment"
        if name in ("ids", "x", "coeff"):
            fname += "_pair" if paired else inputs
        if paired and name == "meta":
            fname = "meta_pair"
        init = ("check.generate.fill value(-1)" if name in ("perm", "mid", "y", "out", "table")
                else f'check.file.read.npy path("{tmp / fname}.npy")')
        lines.append(f"  %{name} = {init} : tensor<{n}xi32>")
    if lookup:
        lines.append("  kernel.launch @pp_fill_relu2(%table) : (tensor<32768xi32>)")
    for op, _ in steps:
        keys = names[op].split()
        values = ", ".join("%"+key for key in keys)
        types = ", ".join(f"tensor<{shapes[key]}xi32>" for key in keys)
        lines.append(f"  kernel.launch @{prefix}{op}({values}) : ({types})")
    if not benchmark:
        for key in ("perm", "y", "out"):
            lines.append(f'  check.file.write.npy value(%{key}) path("{tag}_{key}.npy") '
                         f'mode(always) : tensor<{shapes[key]}xi32>')
    lines.extend(["  check.return", "}"])
    if benchmark:
        lines.append(f"check.benchmark<@{tag}_case> @{tag}_lat {{}}")
    text = "\n".join(lines) + "\n"
    text = re.sub(r"pp_moe8?_", lambda m: tag + "_" + m[0], text)
    text = text.replace("qt_km_pf_w32", tag + "_qt_km_pf_w32")
    text = text.replace("qt_pf_", tag + "_qt_pf_")
    text = text.replace("qt_wide_", tag + "_qt_wide_")
    if lookup:
        text = text.replace("pp_fill_relu2", tag + "_pp_fill_relu2")
    return text


def check_w1_overflow(args, tmp, base_src, cand_src):
    """Verify W1 2-bit scale overflow handling across full-tile, 2730/expert boundary, and raw fallback."""
    raw = np.load(tmp / "s1.npy").copy()
    # Raw W1 scale layout in safetensors is [512, 32, 6, 128] of i32 (i.e. [512, 32, 6, 128, 4] u8).
    raw_u8 = raw.view(np.uint8).reshape(512, 32, 6, 128, 4)
    ov_row = (118 + (np.arange(24, dtype=np.uint8) % 12)).reshape(6, 1, 4)
    ok_row = (126 + (np.arange(24, dtype=np.uint8) & 1)).reshape(6, 1, 4)
    exe = Path(os.environ["LOOM_BIN"]) / "loom-test" if "LOOM_BIN" in os.environ else "loom-test"

    ids = np.full(40960, -1, dtype="<i4")
    n = 16
    ids[:10 * n] = np.tile(np.arange(502, 512), n)
    np.save(tmp / "ids", ids)
    np.save(tmp / "meta", np.array([0, 0, 0, 0, n, 0], dtype="<i4"))

    def verify_case(label, ov_count, expect_raw):
        arr = raw_u8.copy()
        # Set all 4096 rows of expert 502 to ok_row, then mark the first ov_count rows as overflow.
        arr[502, :, :, :, :] = ok_row[None, :, :, :]
        full_tiles, rem = divmod(ov_count, 128)
        if full_tiles:
            arr[502, :full_tiles, :, :, :] = ov_row[None, :, :, :]
        if rem:
            arr[502, full_tiles, :, :rem, :] = ov_row
        in_p = tmp / f"s1_{label}.npy"
        pk_p = tmp / f"s1_{label}_pk.npy"
        np.save(in_p, arr.ravel().view("<i4"))
        res = _pack_w1_scales(cand_src, in_p, pk_p, args, tmp)
        if res.returncode != 0 or json.loads(res.stdout)["failed_sample_count"] != 0:
            raise RuntimeError(f"{label} pack failed: {res.stdout[-800:]} {res.stderr[-800:]}")
        pk = np.load(pk_p)
        flg = int(pk[50331648 // 4 + 502])
        assert flg == (1 if expect_raw else 0), f"{label}: expected is_raw={int(expect_raw)}, got {flg}"
        ir = (module(base_src, "a", tmp, False, s1_name=f"s1_{label}")
              + module(cand_src, "b", tmp, False, s1_name=f"s1_{label}_pk"))
        cmp_res = subprocess.run(
            [exe, "-", f"--device={args.device}", "--target=amdgpu:gfx1151", f"--file-output-root={tmp}"],
            input=ir, text=True, stdout=subprocess.PIPE,
        )
        if cmp_res.returncode:
            raise RuntimeError(f"{label} compare failed: {cmp_res.stdout[-1800:]}")
        for key in ("y", "out"):
            a, b = (np.load(tmp / f"{tag}_{key}.npy") for tag in "ab")
            np.testing.assert_array_equal(a, b)

    verify_case("tile128", 128, expect_raw=False)
    verify_case("ov2730", 2730, expect_raw=False)
    verify_case("ov2731", 2731, expect_raw=True)
    verify_case("ov4096", 4096, expect_raw=True)
    print("W1 overflow lossless check: 128/tile (packed), 2730/expert (packed max), 2731 & 4096/expert (raw fallback) bit-exact PASS", flush=True)


def panel_inputs(tmp, rng, suffix=""):
    x = (rng.normal(size=(4096, 768)).astype("<f4").view("<u4") >> 16).astype("<u2")
    np.save(tmp / ("x" + suffix), x.view("<i4").ravel())
    packed = x.reshape(-1, 16, 2).transpose(0, 2, 1).copy()
    np.save(tmp / ("x_fragment" + suffix), packed.view("<i4").ravel())
    if not suffix:  # Both panels use the same normalization weights.
        norm = (rng.normal(size=768).astype("<f4").view("<u4") >> 16).astype("<u2")
        np.save(tmp / "norm", norm.view("<i4"))
    np.save(tmp / ("coeff" + suffix), rng.uniform(.01, .2, 40960).astype("<f4").view("<i4"))


def routes_for_panel(rng, n, routing, hot_start=502):
    ids = np.full(40960, -1, dtype="<i4")
    if routing == "hot":
        ids[:10*n] = np.tile(np.arange(hot_start, hot_start + 10), n)
    else:
        p = None
        if routing == "skew":
            p = np.linspace(0, 1, 512)**2
            p /= p.sum()
        ids[:10*n] = np.array([rng.choice(512, 10, replace=False, p=p)
                               for _ in range(n)]).ravel()
    return ids


def run(args, tmp):
    rng = np.random.default_rng(71)
    weights(args.parameter, tmp)
    panel_inputs(tmp, rng)
    base_src = args.baseline.read_text()
    cand_src = args.source.read_text()
    # Prepare separate packed W1 scales once outside timed iterations for any arm using 2-bit W1 packing.
    s1_names = {}
    for tag, src in (("a", base_src), ("b", cand_src)):
        if _has_w1_2b(src):
            packed_path = tmp / f"s1_{tag}_packed.npy"
            pres = _pack_w1_scales(src, tmp / "s1.npy", packed_path, args, tmp)
            if pres.returncode:
                raise RuntimeError(f"Packing W1 scales for arm {tag} failed: {pres.stdout[-1200:]} {pres.stderr[-1200:]}")
            s1_names[tag] = f"s1_{tag}_packed"
        else:
            s1_names[tag] = "s1"
    if _has_w1_2b(cand_src) and not _has_w1_2b(base_src):
        check_w1_overflow(args, tmp, base_src, cand_src)
    arms = [("a", base_src), ("b", cand_src)]
    for n in args.rows:
        ids = routes_for_panel(rng, n, args.routing)
        np.save(tmp / "ids", ids)
        np.save(tmp / "meta", np.array([0, 0, 0, 0, n, 0], dtype="<i4"))
        for bench in ([False, True] if args.bench else [False]):
            tool = "loom-benchmark" if bench else "loom-test"
            exe = Path(os.environ["LOOM_BIN"]) / tool if "LOOM_BIN" in os.environ else tool
            cmd = [exe, "-", f"--device={args.device}", "--target=amdgpu:gfx1151",
                   f"--file-output-root={tmp}"]
            if bench:
                cmd += ["--compare=@a_lat,@b_lat", "--measure=dispatch_complete",
                        "--interleave=ABABA", "--repetitions=5", "--batch-size=2",
                        "--warmup-iterations=2", "--min-time-ms=70", "--input-ring-count=1",
                        "--output-format=jsonl"]
            ir = "".join(module(src, tag, tmp, bench, s1_name=s1_names[tag]) for tag, src in arms)
            paired = not bench and n == 4096
            if paired:
                # Run each 4K input through the baseline before checking the joint chain.
                right = np.random.default_rng(72)
                panel_inputs(tmp, right, "_right")
                np.save(tmp / "ids_right", routes_for_panel(right, n, args.routing, hot_start=492))
                for name in ("ids", "x", "x_fragment", "coeff"):
                    halves = [np.load(tmp / f"{name}{suffix}.npy") for suffix in ("", "_right")]
                    assert not np.array_equal(*halves)
                    np.save(tmp / (name + "_pair"), np.concatenate(halves))
                np.save(tmp / "meta_pair", np.array([1, 0, 0, 0, 8192, 0], dtype="<i4"))
                ir += module(base_src, "right", tmp, False, s1_names["a"], inputs="_right")
                ir += module(cand_src, "pair", tmp, False, s1_names["b"], paired=True)
            result = subprocess.run(cmd, input=ir, text=True, stdout=subprocess.PIPE)
            if result.returncode:
                raise RuntimeError(result.stdout[-1800:])
            if bench:
                samples = {"A": [], "B": []}
                for row in map(json.loads, result.stdout.splitlines()):
                    if row.get("row") == "benchmark.repetition":
                        ns = row["benchmark_result"]["measurement"]["operation_timing_ns"]["p50"]
                        samples[row["schedule_token"]].append(ns/1e6)
                assert [len(v) for v in samples.values()] == [6, 5]
                print("layer ms", samples)
                continue
            assert json.loads(result.stdout)["sample_count"] == (4 if paired else 2)
            p = np.load(tmp / "b_perm.npy")
            panels = p[:832*4].reshape(-1, 4)
            routes = p[832*4:832*4+10*n]
            np.testing.assert_array_equal(np.sort(routes), np.arange(10*n))
            counts = np.bincount(ids[:10*n], minlength=512)
            assert np.count_nonzero(panels[:, 2]) == sum((counts+127)//128)
            cursor = 0
            for expert, start, count, _ in panels:
                if count:
                    assert start == cursor and 0 < count <= 128
                    assert np.all(ids[routes[start:start+count]] == expert)
                    cursor += count
            assert cursor == 10*n
            for key in ("y", "out"):
                a, b = (np.load(tmp / f"{tag}_{key}.npy") for tag in "ab")
                assert np.any(a != -1) and np.any(a != 0)
                np.testing.assert_array_equal(a, b)
                if paired:
                    full = np.load(tmp / f"pair_{key}.npy")
                    other = np.load(tmp / f"right_{key}.npy")
                    assert not np.array_equal(a, other)
                    np.testing.assert_array_equal(full, np.concatenate((a, other)))
            if paired:
                routes = np.load(tmp / "pair_perm.npy")[1152*4:1152*4+81920]
                np.testing.assert_array_equal(np.sort(routes), np.arange(81920))
                print("8192 rows: both panels match the 4096-row baseline", flush=True)
            print(n, "rows: route, BF16 projection and packed output match", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=LLM)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--parameter", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--rows", type=int, nargs="+", default=[9, 129, 4096])
    parser.add_argument("--routing", choices=("hot", "uniform", "skew"), default="skew")
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    check_graph(args.source.read_text())
    if args.device:
        if not args.parameter or not args.baseline or not all(1 <= n <= 4096 for n in args.rows):
            parser.error("Supply --baseline, --parameter and row counts in 1..4096")
        with tempfile.TemporaryDirectory() as root:
            run(args, Path(root))
