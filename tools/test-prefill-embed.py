"""Check first-layer token reuse and partial gate tiles. Use --device amdgpu for the GPU cases."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

LLM = Path(__file__).resolve().parents[1] / "programs/Quat3rnion/nemochonk/program/llm.loom"


def kernel(src, name):
    start = src.index(f'kernel.def export("{name}")')
    return src[start:src.index("\n}", src.index("} launch(", start))+2]


def check_graph(src):
    for index, side in enumerate(("left", "right")):
        plan = f"kernel.launch @embed_plan_{index}(%tokens, %metadata, %{side}_apf_tmeta, %{side}_first_source, %{side}_first_rank,"
        assert src.count(plan) == 1
        for name, field in (("q", 22), ("k", 33), ("v", 44), ("rates", 63), ("gate", 68)):
            call = (f"kernel.launch @pp_expand_{name}(%{side}_first_matrix{field}, %{side}_first_rank, "
                    f"%{side}_apf_pref_t{field}, %{side}_apf_tmeta)")
            assert src.count(call) == 1 and src.index(plan) < src.index(call)


def native(src, tmp, device):
    import numpy as np

    # The compact projection represents each row with a distinct nonzero half.
    packed = np.arange(0x3000, 0x4000, dtype="<u2").repeat(1536).view("<i4")
    np.save(tmp/"packed", packed)
    rows = np.arange(8192, dtype="<i4")
    cases = [(rows, 8192, 0), (rows//4096 + 77, 8192, 0), ((rows % 61)*4096 + 17, 8192, 0),
             (rows % 29, 8192, 1), *((rows % 41, 4096+n, 0) for n in (1, 2, 63, 64, 4095))]
    ir = [kernel(src, name) for name in ("embed_plan_0", "embed_plan_1", "pp_expand_gate")]
    outputs = []
    for i, (ids, total, mixed) in enumerate(cases):
        for side in range(2):
            tag = f"map_{i}_{side}"
            tokens = ids[side*4096:min((side+1)*4096, total)]
            panel = [1, 0, 0, 0, len(tokens), 0]
            ir.append(f"check.case public @{tag} {{")
            sizes = dict(ids=8192, meta=4, panel=6, source=4096, rank=4096, count=6,
                         packed=packed.size, gate=packed.size)
            inputs = dict(ids=ids, meta=[1, 0, mixed, total], panel=panel)
            for key, size in sizes.items():
                init = "check.generate.fill value(-1)"
                if key in inputs or key == "packed":
                    path = tmp/"packed" if key == "packed" else tmp/f"{tag}_{key}"
                    if key in inputs:
                        np.save(path, np.asarray(inputs[key], dtype="<i4"))
                    init = f'check.file.read.npy path("{path}.npy")'
                ir.append(f"  %{key} = {init} : tensor<{size}xi32>")
            ir.append("  kernel.launch.serial {")
            for op, args in ((f"embed_plan_{side}", "ids meta panel source rank count"),
                             ("pp_expand_gate", "packed rank gate panel")):
                values = ", ".join("%"+key for key in args.split())
                types = ", ".join(f"tensor<{sizes[key]}xi32>" for key in args.split())
                ir.append(f"    kernel.launch @{op}({values}) : ({types})")
            ir.append("  }")
            for key in ("source", "rank", "count", "gate"):
                ir.append(f'  check.file.write.npy value(%{key}) path("{tag}_{key}.npy") '
                          f'mode(always) : tensor<{sizes[key]}xi32>')
            ir.extend(("  check.return", "}"))
            outputs.append((tag, tokens, mixed))

    cmd = [Path(os.getenv("LOOM_BIN", "")) / "loom-test", "-", f"--device={device}",
           "--target=amdgpu:gfx1151", f"--file-output-root={tmp}"]
    subprocess.run(cmd, input="\n".join(ir)+"\n", text=True, check=True)
    for tag, tokens, mixed in outputs:
        source, rank, count, gate = (np.load(tmp/f"{tag}_{k}.npy") for k in ("source", "rank", "count", "gate"))
        n, m = len(tokens), int(count[4])
        assert 1 <= m <= n
        assert np.all((0 <= source[:m]) & (source[:m] < n)) and len(np.unique(source[:m])) == m
        assert np.all((0 <= rank[:n]) & (rank[:n] < m))
        assert np.array_equal(tokens[source[rank[:n]]], tokens)
        if mixed or n < 4096:
            assert m == n and np.array_equal(rank[:n], np.arange(n))
            assert np.array_equal(source[:n], np.arange(n))
        elif np.all(tokens == tokens[0]):
            assert m == 1
        out = gate.view("<u2").reshape(4096, 1536)
        assert np.all(out[:n] == (0x3000 + rank[:n, None])), tag
        assert not np.any(out[n:(n+63)//64*64]), tag


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=LLM)
    parser.add_argument("--device")
    args = parser.parse_args()
    src = args.source.read_text()
    check_graph(src)
    if args.device:
        with tempfile.TemporaryDirectory() as tmp:
            native(src, Path(tmp), args.device)
