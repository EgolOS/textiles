"""Build the optional, image-pinned DFlash2 forced-input advance.

The host knows the previous mask only. The current mask is on the GPU.
When a single input may start or extend a group, compile a variant of the
existing eight-input advance with GPU-controlled launch sizes. A later
unrestricted selection must see the same state as serial one-token advances.
The normal advance, verifier and proposal paths keep their original kernels.
"""

import re


def replace(text, anchor, value):
    start = text.find(anchor)
    if start < 0 or text.find(anchor, start + len(anchor)) >= 0:
        raise ValueError(f"Unexpected NemoChonk batching anchor: {anchor.strip()[:80]}")
    return text.replace(anchor, value)


def tiny_projection(text, motif):
    """Run the serial Q4 reduction over each input on grid Y."""
    head = text[:text.index("  %gid =")]
    head = replace(head, "%threads = index.constant 32 : index",
                   "%threads = index.constant 128 : index\n  %rows = index.constant 8 : index")
    head = replace(head, "workgroups(%groups, %c1, %c1)", "workgroups(%groups, %rows, %c1)")
    head += """  %gx = kernel.workgroup.id<x> : index
  %ty = kernel.workgroup.id<y> : index
  %c24 = index.constant 24 : index
  %decay = index.cmp ult, %gx, %c24 : index
  scf.if %decay {
"""
    start = motif.index("template.def<@linear.ggml_q4_0_gemv_r1>")
    body = motif[motif.index("  %o = index.constant", start):motif.index("  template.return", start)]
    for i, rows in enumerate((24, 72)):
        part = body.replace("%M", f"%size_{i}").replace("%K_blk", f"%iters_{i}")
        part = replace(part, "%row_id = kernel.workgroup.id<x> : index",
                       "%row_id = index.sub %gx, %c24 : index" if i else
                       "%row_id = index.assume %gx [range(%gx, 0, 23)] : index")
        part = part.replace(f"view<[%iters_{i}]x1x32x2x4x4xf32>", "view<8x3x1x32x2x4x4xf32>")
        part = part.replace(f"view<[%size_{i}]x1xf32>", f"view<8x{rows}x1xf32>")
        part = part.replace("%x[%ib,", "%x[%ty, %ib,").replace("%y[%row,", "%y[%ty, %row,")
        for arg, short in (("weights", "w"), ("input", "in"), ("out", "out")):
            part = part.replace(f"%{arg}[", f"%p{i}_{short}[")
        head += f"    %size_{i} = index.constant {rows} : index\n    %iters_{i} = index.constant 3 : index\n"
        head += "".join("  " + line + "\n" for line in part.splitlines())
        head += "  } else {\n" if i == 0 else "  }\n"
    return head + "  kernel.return\n}"


def serial_gdp(text):
    """Match the int16 state boundary after *each* token, including signed zero.

    No speculative snapshots are needed for these known inputs. Reuse the
    existing snapshot quantizer inside the loop, store only the final row
    and carry the re-expanded state in registers between iterations.
    """
    start = text.index("        %is0 = index.cmp eq, %j, %i0")
    quant = text[text.index("          %gq_ab_10 =", start):text.index("          vector.store %gq_qi_33", start)]
    if "%gq_sc_25 =" not in quant or "%gq_qi_33 = vector.fptosi" not in quant:
        raise ValueError("Unexpected GDP snapshot quantizer")
    return text[:start] + re.sub("^  ", "", quant, flags=re.M) + """        %next = index.add %j, %i1 : index
        %last = index.cmp eq, %next, %len_idx : index
        scf.if %last {
          vector.store %gq_qi_33, %state[%h, %r, %l, 0] : vector<4xi16>, view<24x64x32x4xi16>
          scf.if %first {
            view.store %gq_sc_25, %gsc_v_0[%h, %r] : f32, view<24x64xf32>
          }
        }
        %expanded = vector.sitofp %gq_qi_33 : vector<4xi16> to vector<4xf32>
        %factor = vector.splat %gq_sc_25 : vector<4xf32>
        %rounded = vector.mulf %expanded, %factor : vector<4xf32>
        scf.yield %rounded : vector<4xf32>
      }
    }
  }
  kernel.return
}"""


def serial_math(text, name, motif):
    if name == "v8_fuse_tiny":
        return tiny_projection(text, motif)
    if name == "v8_gdp_step":
        return serial_gdp(text)
    if name == "v8_gdp_prep":
        # Use the compensated log1p rounding in the single-input gdp_gates.
        start = text.index("                %big = scalar.cmpf ogt, %s_in, %c20")
        stop = text.index("\n", text.index("%decay = scalar.expf<afn> %prod", start))
        return text[:start] + """                %sp_abs = scalar.absf %s_in : f32
                %sp_neg = scalar.negf %sp_abs : f32
                %sp_small = scalar.expf<afn> %sp_neg : f32
                %sp_arg = scalar.addf %c1f, %sp_small : f32
                %sp_rounded = scalar.subf %sp_arg, %c1f : f32
                %sp_lost = scalar.subf %sp_small, %sp_rounded : f32
                %sp_correction = scalar.divf %sp_lost, %sp_arg : f32
                %sp_plain = scalar.logf<afn> %sp_arg : f32
                %sp_log = scalar.addf %sp_plain, %sp_correction : f32
                %sp_pos = scalar.maxnumf %s_in, %c0f : f32
                %sp = scalar.addf %sp_pos, %sp_log : f32
                %prod = scalar.mulf %e_al, %sp : f32
                %sp_lg = scalar.negf %prod : f32
                %decay = scalar.expf<afn> %sp_lg : f32""" + text[stop:]
    if name in ("v8_res_dual_add", "v8_res_write_add"):
        # Both addends and their sum pass through BF16 in moe_add.
        for i in range(12):
            p = f"%delta{i}"
            text = replace(text, f"{p} = scalar.addf {p}_a, {p}_b : f32", f"""{p}_ar = scalar.fptrunc {p}_a : f32 to bf16
  {p}_av = scalar.extf {p}_ar : bf16 to f32
  {p}_br = scalar.fptrunc {p}_b : f32 to bf16
  {p}_bv = scalar.extf {p}_br : bf16 to f32
  {p}_total = scalar.addf {p}_av, {p}_bv : f32
  {p}_rounded = scalar.fptrunc {p}_total : f32 to bf16
  {p} = scalar.extf {p}_rounded : bf16 to f32""")
    if name == "v8_moe_mix_norm_round":
        # The serial RMS reduction rounds each product before summing.
        for i in (1, 2):
            text = replace(text, f"%sq{i} = scalar.fmaf %v{i}, %v{i}, %sq{i-1} : f32",
                           f"%sq{i}_term = scalar.mulf %v{i}, %v{i} : f32\n"
                           f"  %sq{i} = scalar.addf %sq{i-1}, %sq{i}_term : f32")
    return text


class GatedKernels:
    """One guarded definition per kernel. Warm pairs share a grid indexed by pair."""

    def __init__(self, source, motif):
        self.kernels = {}
        for match in re.finditer(r'^kernel\.def [^\n]*export\("(\w+)"\) @\1\(', source, re.M):
            name = match[1]
            if name in self.kernels:
                raise ValueError(f"Duplicate kernel {name}")
            end = source.index("\n}", source.index("} launch", match.start()))
            self.kernels[name] = source[match.start():end + 2]
        self.motif = motif
        self.definitions = {}

    def variant(self, name, paired):
        alias = f"batch_{name}"
        if alias in self.definitions:
            if ("%pair_index: index" in self.definitions[alias]) != paired:
                raise ValueError(f"Inconsistent gate for {name}")
            return alias
        if name not in self.kernels or alias in self.kernels:
            raise ValueError(f"Missing kernel {name} or conflicting {alias}")
        original = serial_math(self.kernels[name], name, self.motif)
        header, body = original.split("} launch(", 1)
        grid = "%blocked: buffer, %pair_index: index" if paired else "%blocked: buffer"
        header = replace(header, f'export("{name}") @{name}()', f'export("{alias}") @{alias}({grid})')
        match = re.search(r"  kernel.launch.config workgroups\((%\w+),", header)
        if not match:
            raise ValueError(f"Missing launch grid in {name}")
        dim = re.search(rf"  {match[1]} = index.constant (\d+) : index", header)
        if not dim:
            raise ValueError(f"Expected a constant launch width in {name}")
        offset = """  %sp_stride = index.constant 4 : offset
  %sp_at = index.scale %pair_index, %sp_stride : index, offset -> offset""" if paired else (
            "  %sp_at = index.constant 0 : offset"
        )
        header = replace(header, match[0], f"""{offset}
  %sp_v = buffer.view %blocked[%sp_at] : buffer -> view<1xi32>
  %sp_on = view.load %sp_v[0] : view<1xi32> -> i32
  %sp_zero = scalar.constant 0 : i32
  %sp_width = scalar.constant {dim[1]} : i32
  %sp_run = scalar.cmpi eq, %sp_on, %sp_zero : i32
  %sp_x = scf.select %sp_run, %sp_width, %sp_zero : i32
  %sp_b = scalar.assume %sp_x [range(%sp_x, 0, {dim[1]})] : i32
  %sp_gx = index.cast %sp_b : i32 to index
  kernel.launch.config workgroups(%sp_gx,""")
        self.definitions[alias] = header + "} launch(" + body
        return alias

    def wrap(self, section, flag, pair=None):
        guard = f"{flag}, {pair}" if pair else flag
        kinds = "buffer, index" if pair else "buffer"

        def guarded(match):
            name, args, types = match.groups()
            alias = self.variant(name, pair is not None)
            return f"kernel.launch @{alias}[{guard}]({args}) : [{kinds}]({types})"

        result, count = re.subn(r"kernel\.launch @(\w+)\(([^\n]*)\) : \(([^\n]*)\)", guarded, section)
        if count != section.count("kernel.launch "):
            raise ValueError("Unexpected unguarded launch in the forced-input branch")
        return result


def launch(text, name):
    lines = [line for line in text.splitlines() if "kernel.launch @" + name + "(" in line]
    if len(lines) != 1:
        raise ValueError(f"Expected one launch of {name}")
    return lines[0] + "\n"


def advance(text, gates):
    # Mode 0 is the existing advance, 1 collects the current input, 2 only
    # catches up the previous inputs before a different grant. Replay must
    # not run the selector or record a second draw for an emitted token.
    begin = launch(text, "draft_begin_epoch")
    fork = launch(text, "recurrent_fork")
    export = launch(text, "v8_spec_export")
    ctx = launch(text, "ctx_single")
    start = text.index("  %a8_pos_b =")
    end = text.index("  %a8_predh_b =", start)
    gather = text[end:text.index("  kernel.launch @v8_q4_linear_262144x3072(", end)]
    body = gates.wrap(text[start:end] + export, "%sp_block")
    if body.count("kernel.launch @batch_v8_gdp_step[") != 32:
        raise ValueError("Incomplete forced-input GDP stack")

    # Read the current mask once, including on a transition back to a free draw.
    old = text[text.index("  %gate_bytes ="):text.index("  kernel.launch @unmasked_head[%gate]")]
    text = replace(text, old, "")
    init = """  %sp_mode = config.get @llm.gated : index
  %sp_zero = index.constant 0 : index
  %sp_two = index.constant 2 : index
  %sp_live = index.cmp ne, %sp_mode, %sp_zero : index
  %sp_capacity = config.get @llm.epoch_spans : index
  %sp_feedback = index.cmp uge, %sp_capacity, %sp_two : index
  %sp_output = index.cmp ne, %sp_mode, %sp_two : index
  %sp_bytes = index.constant 16 : offset
  %sp_block = buffer.alloca<global> align(16) %sp_bytes : buffer
  %gate = buffer.alloca<global> align(16) %sp_bytes : buffer
  %sp_force = buffer.alloca<global> align(16) %sp_bytes : buffer
  kernel.launch @one_allowed_token(%metadata, %halogen_table, %gate) : (buffer, buffer, buffer)
"""
    text = replace(text, begin, init)
    frontier = "  kernel.launch @span_frontier(%metadata, %origins) : (buffer, buffer)\n"
    early = """  scf.if %sp_live {
  kernel.launch @span_decide(%metadata, %gate, %sp_block, %sp_force, %sp_mode) : (buffer, buffer, buffer, buffer, index)
"""
    early += gates.wrap(begin + frontier + fork, "%sp_block")
    text = replace(text, fork, early + "  } else {\n" + begin + fork + "  }\n")

    batch = "  scf.if %sp_live {\n" + body + """  scf.if %sp_output {
  kernel.launch @span_clear_logits(%adv_log) : (buffer)
"""
    batch += gates.wrap(gather, "%sp_block")
    batch += """  kernel.launch @unmasked_head[%gate](%a8_predh, %w1111, %adv_log) : [buffer](buffer, view<521162752xi8>, buffer)
  kernel.launch @forced_head[%sp_force](%a8_predh, %w1111, %adv_log, %sp_force) : [buffer](buffer, view<521162752xi8>, buffer, buffer)
"""
    batch += gates.wrap(ctx, "%sp_block") + "  }\n"
    defer = replace(launch(text, "defer_context"), "%gate,", "%sp_force,")
    batch += gates.wrap(defer, "%sp_block") + "  } else {\n"
    text = replace(text, "  scf.if %adv_is1 {", batch + "  scf.if %adv_is1 {")
    text = replace(text, "  %adv_part_b =", "  }\n  scf.if %sp_output {\n  %adv_part_b =")
    return replace(text, "  command.return", """  scf.if %sp_feedback {
    kernel.launch @span_result(%gate, %outputs, %metadata, %sp_mode) : (buffer, buffer, buffer, index)
  }
  }
  command.return""")


def warm(text, gates):
    # The pair path has the serial MTP arithmetic. Feed only live pairs in
    # input order, including a possible one-token tail. Save history once.
    start = text.index("  %wm2_d0_b =")
    calls = text.index("  kernel.launch @warm_pair_m_2(", start)
    end = text.index("\n  } else {", calls)
    pair = text[calls:end].replace("%metadata", "%group_meta").replace("%target", "%group_hidden")
    pair = pair.replace("%tokens", "%group_tokens")
    extra = """  %sp_mode = config.get @llm.gated : index
  %sp_zero = index.constant 0 : index
  %sp_alt = index.cmp ne, %sp_mode, %sp_zero : index
  scf.if %sp_alt {
  %sp_bytes = index.constant 16 : offset
  %sp_pairs = buffer.alloca<global> align(16) %sp_bytes : buffer
  kernel.launch @span_commit(%carry, %metadata, %tokens, %sp_pairs) : (buffer, buffer, buffer, buffer)
  %group_meta_b = index.constant 592 : offset
  %group_meta = buffer.alloca<global> align(256) %group_meta_b : buffer
  %group_hidden_b = index.constant 24576 : offset
  %group_hidden = buffer.alloca<global> align(256) %group_hidden_b : buffer
  %group_tokens_b = index.constant 8 : offset
  %group_tokens = buffer.alloca<global> align(256) %group_tokens_b : buffer
""" + text[start:calls]
    for i in range(4):
        extra += f"  %sp_pair{i} = index.constant {i} : index\n"
        extra += f"  %sp_offset{i} = index.constant {2*i} : index\n"
        group = ("  kernel.launch @span_slice_warm(%metadata, %target, %tokens, %group_meta, %group_hidden, "
                 f"%group_tokens, %sp_offset{i}) : (buffer, buffer, buffer, buffer, buffer, buffer, index)\n")
        extra += gates.wrap(group + pair + "\n", "%sp_pairs", f"%sp_pair{i}")
    extra += gates.wrap("""  kernel.launch @warm8_history(%metadata, %tokens, %carry) : (buffer, buffer, buffer)
  kernel.launch @ctx_save_multi(%metadata, %target, %carry) : (buffer, buffer, buffer)
""", "%sp_pairs")
    text = replace(text, "  scf.if %is2 {", extra + "  } else {\n  scf.if %is2 {")
    return replace(text, "  command.return", "  }\n  command.return")


def build(source, package):
    """Specialize only the staged overlay. Never edit the portable graph."""
    directory = package / "variants/fast_sampling"
    code = (directory / "batch.loom").read_text(encoding="utf-8")
    motif = (package / "motif/q4_0.loom").read_text(encoding="utf-8")
    mode = "config.decl @llm.gated : %value: index where [range(%value, 0, 1)]"
    source = replace(source, mode, mode.replace("0, 1", "0, 2"))
    # Extend the probe only for this installer. Older versions of the
    # installer allocate a single word and must retain the original probe.
    signal = "    view.store %bit, %result[0] : i32, view<1xi32>\n"
    source = replace(source, signal, signal + """    %sp_probe = buffer.view %control[%zero_o] : buffer -> view<2xi32>
    %sp_penalty = scalar.constant 2 : i32
    %sp_history = scalar.andi %stored_flags, %sp_penalty : i32
    %sp_plain = scalar.cmpi eq, %sp_history, %c0_i32 : i32
    %sp_hint = scf.select %sp_plain, %bit, %c0_i32 : i32
    view.store %sp_hint, %sp_probe[1] : i32, view<2xi32>
""")
    anchor = "command.def public @llm_advance()"
    source = replace(source, anchor, code.rstrip() + "\n\n" + anchor)
    gates = GatedKernels(source, motif)
    for name, specialize in (("llm_advance", advance), ("llm_mtp_warm", warm)):
        start = source.index(f"command.def public @{name}()")
        end = source.index("\n}", start)
        source = source[:start] + specialize(source[start:end], gates) + source[end:]
    # These two fragments serve only as guarded launches.
    for name in ("span_frontier", "span_slice_warm"):
        source = replace(source, gates.kernels[name], "")
    return source + "\n" + "\n".join(gates.definitions.values()) + "\n"
