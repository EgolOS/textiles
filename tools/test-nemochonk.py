"""Check the native launch, decoded Mistral wire format, mixed-batch guards, 8-span routing, and short prefill tails."""

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from tokenizers import Tokenizer

from install import HALOGEN_02311_DIGEST, HALOGEN_0242_DIGEST, NEMO, ROOT, launch, weight_variants, weights


def loom_test_bin():
    return str(Path(os.environ["LOOM_BIN"]) / "loom-test") if "LOOM_BIN" in os.environ else "loom-test"


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--gpu", action="store_true",
                    help="also run gfx1151 kernel checks for @nemo_verify_rows_c16, 5-8-span @map_tokens_4096 and short prefill tails")
args = parser.parse_args()

package = ROOT / "programs" / NEMO
tokenizer = Tokenizer.from_file(str(package / "tokenizer.json"))
response = '[THINK]check[/THINK][TOOL_CALLS]lookup[CALL_ID]abc[ARGS]{"id":1}[TOOL_CALLS]ping[ARGS]{}'
ids = tokenizer.encode(response).ids
assert [i for i in ids if i < 1000] == [34, 35, 9, 33, 32, 9, 32]
assert tokenizer.decode(ids) == response, tokenizer.decode(ids)

config = json.loads((package / "llm_config.json").read_text())
chat = config["chat"]
assert chat["call_format"] == "mistral_v15" and chat["call_marker"] == "[TOOL_CALLS]"
assert chat["thinking"] == "always"
assert tokenizer.encode(chat["think_end"]).ids == [tokenizer.token_to_id(chat["think_close"])]
assert config["eos_id"] == tokenizer.token_to_id(chat["terminal"])
assert chat["reasoning_effort_default"] == "high"
for effort in ("none", "low", "high", "max"):
    assert effort in chat["reasoning_efforts"]
    settings = json.dumps({"reasoning_effort": effort})
    assert chat["reasoning_instructions"][effort] == f"[MODEL_SETTINGS]{settings}[/MODEL_SETTINGS]"

card = json.loads((package / "model.json").read_text())
assert card["presets"]["chat"]["execution"]["rows"] == 8
assert card["presets"]["chat"]["execution"]["max_sessions"] == 16
assert card["services"]["chat"]["components"]["image"]["version"] == 1
assert config["vision"]["family"] == "pixtral"
for marker, token_id in config["vision"]["markers"].items():
    assert tokenizer.token_to_id(f"[{marker.upper()}]") == token_id
variants = weight_variants(card)
assert list(variants) == ["stock", "abliterated"]
for variant, origin in variants.items():
    repo, revision, paths = weights(card, origin, None)
    assert ("-abliterated-" in repo) == (variant == "abliterated")
    assert len(paths) == len(set(paths)) == 19 and "parameter/vision.safetensors" in paths
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / variant
        subprocess.run([sys.executable, package / "variants/export.py", dest,
                        "--variant", variant], check=True)
        exported = json.loads((dest / "model.json").read_text())
        suffix = "_abliterated" if variant == "abliterated" else ""
        assert exported["origins"] == {
            "prepared": origin, "checkpoint": card["origins"]["checkpoint" + suffix]}
        assert (dest / "program/vision_encoder.loom").is_file()

cmd = launch(NEMO, Path("/models/nemochonk"))
assert "HALOGEN_LOOM_MODE=native" in cmd
assert "HALOGEN_KV_SLOTS=4" in cmd and cmd[-1].endswith(HALOGEN_0242_DIGEST)
assert not any(arg.startswith(("HALOGEN_TOKENIZER=", "HALOGEN_TEMPLATE_UNCHECKED=",
                               "HALOGEN_ENABLE_THINKING=0")) for arg in cmd)
cmd8 = launch(NEMO, Path("/models/nemochonk"), slots=8)
assert "HALOGEN_KV_SLOTS=8" in cmd8 and cmd8[-1].endswith(HALOGEN_0242_DIGEST)
cmd16 = launch(NEMO, Path("/models/nemochonk"), slots=16)
assert "HALOGEN_KV_SLOTS=16" in cmd16 and cmd16[-1].endswith(HALOGEN_0242_DIGEST)
cmd2 = launch(NEMO, Path("/models/nemochonk"), slots=2)
assert "HALOGEN_KV_SLOTS=2" in cmd2 and cmd2[-1].endswith(HALOGEN_0242_DIGEST)

# Run the package's own chat & mixed-batch verifier routing exports on the host, without loading the model.
expected = [{"type": "function", "function": {"name": name, "arguments": args}}
            for name, args in [("lookup", '{"id":1}'), ("ping", "{}")]]
calls = response.split("[/THINK]")[1]
module = (package / "program/control.loom").read_text()
for key, text in {
    "calls": calls,
    "reply": response,
    "partial": "ok[TOOL_CA",
    "expected": json.dumps(expected, separators=(",", ":")),
    "bad_mixed": '[TOOL_CALLS]bad[ARGS]{"k" "v"}[TOOL_CALLS]good[ARGS]{"id":1}',
    "want_good": json.dumps([{"type": "function", "function": {"name": "good", "arguments": '{"id":1}'}}],
                            separators=(",", ":")),
    "bad_only": '[TOOL_CALLS]bad[ARGS]{"a": 1, "b"}',
    "want_empty": "[]",
    "fn_name": "read_file",
    "bad_arg": '{"path" "/tmp/foo"}',
    "want_fallback": '[TOOL_CALLS]read_file[ARGS]{"path" "/tmp/foo"}',
    "empty_arg": "",
    "want_empty_fallback": "[TOOL_CALLS]read_file[ARGS]",
    "req_none": '{"reasoning_effort":"none","messages":[]}',
    "req_low": '{"reasoning_effort":"low","messages":[]}',
    "empty_tools": "[]",
    "exp_begin_none": '<s>[MODEL_SETTINGS]{"reasoning_effort": "none"}[/MODEL_SETTINGS]',
    "exp_end_none": "[THINK][/THINK]",
    "exp_asst_none": "[THINK][/THINK]OK</s>",
    "role_asst": "assistant",
    "msg_ok": "OK",
    "none_think_ans": "[THINK]secret[/THINK]answer",
    "none_think_p1": "[THI",
    "none_think_p2": "[THINK]sec",
    "none_think_p3": "[THINK]secret[/THI",
    "none_close_ans": "[/THINK]answer",
    "none_close_p1": "[/THI",
    "none_think_tools": '[THINK]secret[/THINK][TOOL_CALLS]ping[ARGS]{}',
    "none_direct_tools": '[THINK]secret[TOOL_CALLS]ping[ARGS]{}',
    "exp_answer": "answer",
    "exp_secret": "secret",
    "exp_ping": json.dumps([{"type": "function", "function": {"name": "ping", "arguments": "{}"}}],
                           separators=(",", ":")),
}.items():
    module += f'\nglobal.rodata.def @test_{key} = bytes("{text.encode().hex()}")\n'

_valid_json_samples = [
    b"{}",
    b'{"a":1,"b":true,"c":false,"d":null,"e":[1,-2.5e+10,0,-0,0.25]}',
    b'  {\n\t"key \\"quoted\\"": "val\\\\/\\b\\f\\n\\r\\t\\u0041\\ud83d\\ude00"\n}  ',
    '{"utf8":"zażółć gęślą jaźń — → 🚀"}'.encode("utf-8"),
    b"[" * 128 + b"]" * 128,
    b'{"nested":' * 127 + b"{}" + b"}" * 127,
]
_invalid_json_samples = [
    b"",
    b'{"path" "/tmp/foo"}',
    b'{"a": 1, "b"}',
    b'{"key"',
    b'{"a": 1,}',
    b"{a: 1}",
    b'{"a": 1} {"b": 2}',
    b'{"a": "raw\nnewline"}',
    b'{"a": "\\q"}',
    b'{"a": "\\ud800"}',
    b'{"a": "\\udc00"}',
    b'{"a": "\\ud800\\u0041"}',
    b'{"a": "\xff"}',
    b'{"a": "\xc0\xaf"}',
    b'{"a": "\xed\xa0\x80"}',
    b'{"a": 01}',
    b'{"a": 1.}',
    b'{"a": 1e}',
    b'{"a": truefalse}',
    b"[" * 129 + b"]" * 129,
]
for idx, raw in enumerate(_valid_json_samples):
    module += f'global.rodata.def @test_jv_{idx} = bytes("{raw.hex()}")\n'
for idx, raw in enumerate(_invalid_json_samples):
    module += f'global.rodata.def @test_ji_{idx} = bytes("{raw.hex()}")\n'


def pack_plan(spans):
    words = []
    cur = 0
    for row, (length, credit) in enumerate(spans):
        words.extend([length, 100 + row * 10, 0, row, cur, 0, 1, credit, 0])
        cur += length
    return struct.pack(f"<{len(words)}i", *words)


# Mixed-batch verifier boundaries (control.loom @encode_epoch):
# - [2, 2, 2, 1, 8]: total 15 <= 16 and max plain span 8 <= 8 -> stays on v16c (mx_flag = 0)
# - [2, 2, 2, 1, 9]: total 16 <= 16 but plain span 9 > 8 -> routes to vpf (mx_flag = 1)
# - [2, 2, 2, 2, 2, 2, 2, 3]: total 17 > 16 -> routes to vpf (mx_flag = 1)
for tag, spans in (
    ("mx_ok8", [(2, 1), (2, 1), (2, 1), (1, 0), (8, 0)]),
    ("mx_gt8", [(2, 1), (2, 1), (2, 1), (1, 0), (9, 0)]),
    ("mx_ovf", [(2, 1), (2, 1), (2, 1), (2, 1), (2, 1), (2, 1), (2, 1), (3, 0)]),
):
    module += f'global.rodata.def @test_{tag} = bytes("{pack_plan(spans).hex()}")\n'
module += f'global.rodata.def @test_mx_in = bytes("{struct.pack("<24i", *range(10, 34)).hex()}")\n'
module += f'global.rodata.def @test_mx_media = bytes("{struct.pack("<8i", *([0] * 8)).hex()}")\n'

module += """
func.def public @test_policy() -> (i32, i64, i64, i64) {
  %reply = global.load @test_reply : buffer
  %tail = global.load @test_calls : buffer
  %want = global.load @test_expected : buffer
  %zero = scalar.constant 0 : i64
  %stream = scalar.constant 0 : i32
  %prompt, %state = func.call @chat_end(%zero) : (i64) -> (buffer, i64)
  %k, %b, %e, %s = func.call @output_next(%reply, %zero, %state, %stream) : (buffer, i64, i64, i32) -> (i64, i64, i64, i64)
  %kind, %begin, %end, %next = func.call @output_next(%reply, %e, %s, %stream) : (buffer, i64, i64, i32) -> (i64, i64, i64, i64)
  %got = func.call @parse_tools(%want, %tail, %zero) : (buffer, buffer, i64) -> (buffer)
  %same = func.call @equal(%got, %want) : (buffer, buffer) -> (i1)
  %ok = scalar.extui %same : i1 to i32
  func.return %ok, %kind, %begin, %end : i32, i64, i64, i64
}

func.def public @test_stream() -> (i64, i64) {
  %partial = global.load @test_partial : buffer
  %calls = global.load @test_calls : buffer
  %zero = scalar.constant 0 : i64
  %stream = scalar.constant 0 : i32
  %final = scalar.constant 1 : i32
  %k, %b, %e, %s = func.call @output_next(%partial, %zero, %zero, %stream) : (buffer, i64, i64, i32) -> (i64, i64, i64, i64)
  %kind, %begin, %end, %next = func.call @output_next(%calls, %zero, %zero, %final) : (buffer, i64, i64, i32) -> (i64, i64, i64, i64)
  func.return %e, %end : i64, i64
}

func.def public @eval_mixed(%plan: buffer, %spans: i32, %n_in: i32) -> (i32) {
  %inputs = global.load @test_mx_in : buffer
  %media = global.load @test_mx_media : buffer
  %size = index.constant 2048 : offset
  %state = buffer.alloca<private> align(8) %size : buffer
  %meta = buffer.alloca<private> align(8) %size : buffer
  %tokens = buffer.alloca<private> align(8) %size : buffer
  %o0 = index.constant 0 : offset
  %z32 = scalar.constant 0 : i32
  buffer.fill %z32, %state[%o0], %size : i32
  %cap = scalar.constant 64 : i32
  %eos = scalar.constant 2 : i32
  %n, %tr, %tb, %tl = func.call @encode_epoch(%state, %plan, %inputs, %media, %spans, %z32, %n_in, %z32, %z32, %cap, %z32, %eos, %meta, %tokens) : (buffer, buffer, buffer, buffer, i32, i32, i32, i32, i32, i32, i32, i32, buffer, buffer) -> (i32, buffer, i64, i64)
  %mx_at = index.constant 1680 : offset
  %mx_v = buffer.view %state[%mx_at] : buffer -> view<2xi32>
  %mx_flag = view.load %mx_v[1] : view<2xi32> -> i32
  func.return %mx_flag : i32
}

func.def public @test_mixed_boundaries() -> (i32, i32, i32) {
  %p_ok8 = global.load @test_mx_ok8 : buffer
  %p_gt8 = global.load @test_mx_gt8 : buffer
  %p_ovf = global.load @test_mx_ovf : buffer
  %c5 = scalar.constant 5 : i32
  %c8 = scalar.constant 8 : i32
  %c15 = scalar.constant 15 : i32
  %c16 = scalar.constant 16 : i32
  %c17 = scalar.constant 17 : i32
  %f_ok8 = func.call @eval_mixed(%p_ok8, %c5, %c15) : (buffer, i32, i32) -> (i32)
  %f_gt8 = func.call @eval_mixed(%p_gt8, %c5, %c16) : (buffer, i32, i32) -> (i32)
  %f_ovf = func.call @eval_mixed(%p_ovf, %c8, %c17) : (buffer, i32, i32) -> (i32)
  func.return %f_ok8, %f_gt8, %f_ovf : i32, i32, i32
}

check.case public @native_chat {
  %ok, %kind, %begin, %end = func.call @test_policy() : () -> (i32, i64, i64, i64)
  %one = check.literal value(1) : i32
  %reasoning = check.literal value(2) : i64
  %start = check.literal value(7) : i64
  %stop = check.literal value(12) : i64
  check.expect.equal actual(%ok) expected(%one) : i32
  check.expect.equal actual(%kind) expected(%reasoning) : i64
  check.expect.equal actual(%begin) expected(%start) : i64
  check.expect.equal actual(%end) expected(%stop) : i64
  %visible, %consumed = func.call @test_stream() : () -> (i64, i64)
  %two = check.literal value(2) : i64
  %zero = check.literal value(0) : i64
  check.expect.equal actual(%visible) expected(%two) : i64
  check.expect.equal actual(%consumed) expected(%zero) : i64
  check.return
}

check.case public @mixed_verify_boundaries {
  %f_ok8, %f_gt8, %f_ovf = func.call @test_mixed_boundaries() : () -> (i32, i32, i32)
  %zero = check.literal value(0) : i32
  %one = check.literal value(1) : i32
  check.expect.equal actual(%f_ok8) expected(%zero) : i32
  check.expect.equal actual(%f_gt8) expected(%one) : i32
  check.expect.equal actual(%f_ovf) expected(%one) : i32
  check.return
}

func.def public @test_reasoning_none() -> (i32, i32, i32, i32, i32, i32) {
  %sup, %eff, %def = func.call @chat_reasoning() : () -> (i32, i32, i32)
  %req_n = global.load @test_req_none : buffer
  %req_l = global.load @test_req_low : buffer
  %tools = global.load @test_empty_tools : buffer
  %empty = global.load @empty : buffer
  %role = global.load @test_role_asst : buffer
  %ok_txt = global.load @test_msg_ok : buffer
  %exp_bn = global.load @test_exp_begin_none : buffer
  %exp_en = global.load @test_exp_end_none : buffer
  %exp_an = global.load @test_exp_asst_none : buffer
  %z64 = scalar.constant 0 : i64
  %o64 = scalar.constant 1 : i64
  %two64 = scalar.constant 2 : i64

  %bn, %sn = func.call @chat_begin(%req_n, %tools) : (buffer, buffer) -> (buffer, i64)
  %en, %en_st = func.call @chat_end(%sn) : (i64) -> (buffer, i64)
  %an, %sn2, %vp, %vc = func.call @chat_message(%empty, %role, %ok_txt, %empty, %empty, %empty, %empty, %sn, %o64, %z64, %z64) : (buffer, buffer, buffer, buffer, buffer, buffer, buffer, i64, i64, i64, i64) -> (buffer, i64, buffer, i64)

  %bl, %sl = func.call @chat_begin(%req_l, %tools) : (buffer, buffer) -> (buffer, i64)
  %el, %el_st = func.call @chat_end(%sl) : (i64) -> (buffer, i64)

  %c1 = func.call @equal(%bn, %exp_bn) : (buffer, buffer) -> (i1)
  %c2 = func.call @equal(%en, %exp_en) : (buffer, buffer) -> (i1)
  %c3 = func.call @equal(%an, %exp_an) : (buffer, buffer) -> (i1)
  %c4 = func.call @equal(%el, %empty) : (buffer, buffer) -> (i1)
  %c5 = scalar.cmpi eq, %en_st, %two64 : i64
  %c6 = scalar.cmpi eq, %el_st, %z64 : i64
  %a1 = scalar.andi %c1, %c2 : i1
  %a2 = scalar.andi %c3, %c4 : i1
  %a3 = scalar.andi %a1, %a2 : i1
  %a4 = scalar.andi %c5, %c6 : i1
  %all_ok = scalar.andi %a3, %a4 : i1
  %ok32 = scalar.extui %all_ok : i1 to i32
  %sn_b = scalar.andi %sn, %two64 : i64
  %sl_b = scalar.andi %sl, %two64 : i64
  %snb32 = scalar.trunci %sn_b : i64 to i32
  %slb32 = scalar.trunci %sl_b : i64 to i32
  func.return %sup, %eff, %def, %ok32, %snb32, %slb32 : i32, i32, i32, i32, i32, i32
}

// Drain @output_next until cursor stops advancing; returns (visible, reasoning, final_cursor, final_state, saw_reasoning_flag).
func.def @drain_output(%resp: buffer, %pos0: i64, %st0: i64, %phase: i32) -> (buffer, buffer, i64, i64, i32) {
  %empty = global.load @empty : buffer
  %c1 = scalar.constant 1 : i64
  %c2 = scalar.constant 2 : i64
  %z32 = scalar.constant 0 : i32
  %o32 = scalar.constant 1 : i32
  %vis, %reas, %pos, %st, %saw_r, %run = scf.while(
      %v = %empty : buffer, %r = %empty : buffer, %p = %pos0 : i64, %s = %st0 : i64, %sr = %z32 : i32, %go = %o32 : i32
  ) -> (buffer, buffer, i64, i64, i32, i32) {
    %cont = scalar.cmpi ne, %go, %z32 : i32
    scf.condition %cont, %v, %r, %p, %s, %sr, %go : i1, buffer, buffer, i64, i64, i32, i32
  } do(%v: buffer, %r: buffer, %p: i64, %s: i64, %sr: i32, %go: i32) {
    %k, %b, %e, %ns = func.call @output_next(%resp, %p, %s, %phase) : (buffer, i64, i64, i32) -> (i64, i64, i64, i64)
    %adv = scalar.cmpi sgt, %e, %p : i64
    %is_vis = scalar.cmpi eq, %k, %c1 : i64
    %is_reas = scalar.cmpi eq, %k, %c2 : i64
    %add_vis = scalar.andi %adv, %is_vis : i1
    %add_reas = scalar.andi %adv, %is_reas : i1
    %nv = scf.if %add_vis -> (buffer) {
      %seg_len = scalar.subi %e, %b : i64
      %seg = func.call @json_range(%resp, %b, %seg_len) : (buffer, i64, i64) -> (buffer)
      %cat = func.call @join4(%v, %seg, %empty, %empty) : (buffer, buffer, buffer, buffer) -> (buffer)
      scf.yield %cat : buffer
    } else {
      scf.yield %v : buffer
    }
    %nr = scf.if %add_reas -> (buffer) {
      %seg_len = scalar.subi %e, %b : i64
      %seg = func.call @json_range(%resp, %b, %seg_len) : (buffer, i64, i64) -> (buffer)
      %cat = func.call @join4(%r, %seg, %empty, %empty) : (buffer, buffer, buffer, buffer) -> (buffer)
      scf.yield %cat : buffer
    } else {
      scf.yield %r : buffer
    }
    %nsr = scf.select %is_reas, %o32, %sr : i32
    %ngo = scf.select %adv, %o32, %z32 : i32
    scf.yield %nv, %nr, %e, %ns, %nsr, %ngo : buffer, buffer, i64, i64, i32, i32
  }
  func.return %vis, %reas, %pos, %st, %saw_r : buffer, buffer, i64, i64, i32
}

func.def public @test_reasoning_none_output() -> (i32, i32, i32, i32, i32, i32) {
  %req_n = global.load @test_req_none : buffer
  %req_l = global.load @test_req_low : buffer
  %tools = global.load @test_empty_tools : buffer
  %empty = global.load @empty : buffer
  %ta = global.load @test_none_think_ans : buffer
  %tp1 = global.load @test_none_think_p1 : buffer
  %tp2 = global.load @test_none_think_p2 : buffer
  %tp3 = global.load @test_none_think_p3 : buffer
  %ca = global.load @test_none_close_ans : buffer
  %cp1 = global.load @test_none_close_p1 : buffer
  %nt = global.load @test_none_think_tools : buffer
  %dt = global.load @test_none_direct_tools : buffer
  %exp_ans = global.load @test_exp_answer : buffer
  %exp_sec = global.load @test_exp_secret : buffer
  %exp_ping = global.load @test_exp_ping : buffer
  %z64 = scalar.constant 0 : i64
  %c2 = scalar.constant 2 : i64
  %c3 = scalar.constant 3 : i64
  %stream = scalar.constant 0 : i32
  %final = scalar.constant 1 : i32
  %z32 = scalar.constant 0 : i32

  %bn, %sn = func.call @chat_begin(%req_n, %tools) : (buffer, buffer) -> (buffer, i64)
  %en, %st_none = func.call @chat_end(%sn) : (i64) -> (buffer, i64)
  %bl, %sl = func.call @chat_begin(%req_l, %tools) : (buffer, buffer) -> (buffer, i64)
  %el, %st_low = func.call @chat_end(%sl) : (i64) -> (buffer, i64)

  // 1. Final output under none: [THINK]secret[/THINK]answer -> visible="answer", reasoning="", zero kind=2.
  %v1, %r1, %p1, %s1, %sr1 = func.call @drain_output(%ta, %z64, %st_none, %final) : (buffer, i64, i64, i32) -> (buffer, buffer, i64, i64, i32)
  %ok1a = func.call @equal(%v1, %exp_ans) : (buffer, buffer) -> (i1)
  %ok1b = func.call @equal(%r1, %empty) : (buffer, buffer) -> (i1)
  %ok1c = scalar.cmpi eq, %sr1, %z32 : i32
  %ok1d = scalar.cmpi eq, %s1, %c2 : i64
  %ok1_0 = scalar.andi %ok1a, %ok1b : i1
  %ok1_1 = scalar.andi %ok1c, %ok1d : i1
  %ok1 = scalar.andi %ok1_0, %ok1_1 : i1

  // 2. Final output under none: [/THINK]answer -> visible="answer", reasoning="", zero kind=2.
  %v2, %r2, %p2, %s2, %sr2 = func.call @drain_output(%ca, %z64, %st_none, %final) : (buffer, i64, i64, i32) -> (buffer, buffer, i64, i64, i32)
  %ok2a = func.call @equal(%v2, %exp_ans) : (buffer, buffer) -> (i1)
  %ok2b = func.call @equal(%r2, %empty) : (buffer, buffer) -> (i1)
  %ok2c = scalar.cmpi eq, %sr2, %z32 : i32
  %ok2_0 = scalar.andi %ok2a, %ok2b : i1
  %ok2 = scalar.andi %ok2_0, %ok2c : i1

  // 3. Streaming split markers under none: "[THI" -> "[THINK]sec" -> "[THINK]secret[/THI" -> "[THINK]secret[/THINK]answer"
  %vs1, %rs1, %ps1, %ss1, %srs1 = func.call @drain_output(%tp1, %z64, %st_none, %stream) : (buffer, i64, i64, i32) -> (buffer, buffer, i64, i64, i32)
  %vs2, %rs2, %ps2, %ss2, %srs2 = func.call @drain_output(%tp2, %ps1, %ss1, %stream) : (buffer, i64, i64, i32) -> (buffer, buffer, i64, i64, i32)
  %vs3, %rs3, %ps3, %ss3, %srs3 = func.call @drain_output(%tp3, %ps2, %ss2, %stream) : (buffer, i64, i64, i32) -> (buffer, buffer, i64, i64, i32)
  %vs4, %rs4, %ps4, %ss4, %srs4 = func.call @drain_output(%ta, %ps3, %ss3, %final) : (buffer, i64, i64, i32) -> (buffer, buffer, i64, i64, i32)
  %vcat_s = func.call @join4(%vs1, %vs2, %vs3, %vs4) : (buffer, buffer, buffer, buffer) -> (buffer)
  %rcat_s = func.call @join4(%rs1, %rs2, %rs3, %rs4) : (buffer, buffer, buffer, buffer) -> (buffer)
  %sr_s0 = scalar.ori %srs1, %srs2 : i32
  %sr_s1 = scalar.ori %srs3, %srs4 : i32
  %sr_s = scalar.ori %sr_s0, %sr_s1 : i32
  %ok3a = func.call @equal(%vcat_s, %exp_ans) : (buffer, buffer) -> (i1)
  %ok3b = func.call @equal(%rcat_s, %empty) : (buffer, buffer) -> (i1)
  %ok3c = scalar.cmpi eq, %sr_s, %z32 : i32
  %ok3d = scalar.cmpi eq, %ps1, %z64 : i64
  %ok3_0 = scalar.andi %ok3a, %ok3b : i1
  %ok3_1 = scalar.andi %ok3c, %ok3d : i1
  %ok3 = scalar.andi %ok3_0, %ok3_1 : i1

  // 4. Streaming split stray close marker under none: "[/THI" -> "[/THINK]answer"
  %vc1, %rc1, %pc1, %sc1, %src1 = func.call @drain_output(%cp1, %z64, %st_none, %stream) : (buffer, i64, i64, i32) -> (buffer, buffer, i64, i64, i32)
  %vc2, %rc2, %pc2, %sc2, %src2 = func.call @drain_output(%ca, %pc1, %sc1, %final) : (buffer, i64, i64, i32) -> (buffer, buffer, i64, i64, i32)
  %vcat_c = func.call @join4(%vc1, %vc2, %empty, %empty) : (buffer, buffer, buffer, buffer) -> (buffer)
  %ok4a = func.call @equal(%vcat_c, %exp_ans) : (buffer, buffer) -> (i1)
  %ok4b = scalar.cmpi eq, %pc1, %z64 : i64
  %sr_c = scalar.ori %src1, %src2 : i32
  %ok4c = scalar.cmpi eq, %sr_c, %z32 : i32
  %ok4_0 = scalar.andi %ok4a, %ok4b : i1
  %ok4 = scalar.andi %ok4_0, %ok4c : i1

  // 5. Tool calls preserved under none (both after [/THINK] and directly inside [THINK]), with empty visible text.
  %vt1, %rt1, %pt1, %st1, %srt1 = func.call @drain_output(%nt, %z64, %st_none, %final) : (buffer, i64, i64, i32) -> (buffer, buffer, i64, i64, i32)
  %nt_len_o = buffer.length %nt
  %nt_len = index.cast %nt_len_o : offset to i64
  %nt_tlen = scalar.subi %nt_len, %pt1 : i64
  %nt_tail = func.call @json_range(%nt, %pt1, %nt_tlen) : (buffer, i64, i64) -> (buffer)
  %nt_parsed = func.call @parse_tools(%exp_ping, %nt_tail, %z64) : (buffer, buffer, i64) -> (buffer)
  %ok5a = func.call @equal(%nt_parsed, %exp_ping) : (buffer, buffer) -> (i1)
  %ok5v1 = func.call @equal(%vt1, %empty) : (buffer, buffer) -> (i1)
  %ok5b = scalar.cmpi eq, %srt1, %z32 : i32
  %vt2, %rt2, %pt2, %st2, %srt2 = func.call @drain_output(%dt, %z64, %st_none, %final) : (buffer, i64, i64, i32) -> (buffer, buffer, i64, i64, i32)
  %dt_len_o = buffer.length %dt
  %dt_len = index.cast %dt_len_o : offset to i64
  %dt_tlen = scalar.subi %dt_len, %pt2 : i64
  %dt_tail = func.call @json_range(%dt, %pt2, %dt_tlen) : (buffer, i64, i64) -> (buffer)
  %dt_parsed = func.call @parse_tools(%exp_ping, %dt_tail, %z64) : (buffer, buffer, i64) -> (buffer)
  %ok5c = func.call @equal(%dt_parsed, %exp_ping) : (buffer, buffer) -> (i1)
  %ok5v2 = func.call @equal(%vt2, %empty) : (buffer, buffer) -> (i1)
  %ok5d = scalar.cmpi eq, %st2, %c3 : i64
  %ok5e = scalar.cmpi eq, %srt2, %z32 : i32
  %ok5_0 = scalar.andi %ok5a, %ok5b : i1
  %ok5_1 = scalar.andi %ok5c, %ok5d : i1
  %ok5_v = scalar.andi %ok5v1, %ok5v2 : i1
  %ok5_2 = scalar.andi %ok5_0, %ok5_1 : i1
  %ok5_3 = scalar.andi %ok5_2, %ok5e : i1
  %ok5 = scalar.andi %ok5_3, %ok5_v : i1

  // 6. Control under low: final + split-marker streaming of [THINK]secret[/THINK]answer emit reasoning="secret" & visible="answer"; [/THINK]answer stays visible.
  %vl, %rl, %pl, %stl, %srl = func.call @drain_output(%ta, %z64, %st_low, %final) : (buffer, i64, i64, i32) -> (buffer, buffer, i64, i64, i32)
  %ok6a = func.call @equal(%vl, %exp_ans) : (buffer, buffer) -> (i1)
  %ok6b = func.call @equal(%rl, %exp_sec) : (buffer, buffer) -> (i1)
  %ok6c = scalar.cmpi ne, %srl, %z32 : i32
  %vls1, %rls1, %pls1, %sls1, %srls1 = func.call @drain_output(%tp1, %z64, %st_low, %stream) : (buffer, i64, i64, i32) -> (buffer, buffer, i64, i64, i32)
  %vls2, %rls2, %pls2, %sls2, %srls2 = func.call @drain_output(%tp2, %pls1, %sls1, %stream) : (buffer, i64, i64, i32) -> (buffer, buffer, i64, i64, i32)
  %vls3, %rls3, %pls3, %sls3, %srls3 = func.call @drain_output(%tp3, %pls2, %sls2, %stream) : (buffer, i64, i64, i32) -> (buffer, buffer, i64, i64, i32)
  %vls4, %rls4, %pls4, %sls4, %srls4 = func.call @drain_output(%ta, %pls3, %sls3, %final) : (buffer, i64, i64, i32) -> (buffer, buffer, i64, i64, i32)
  %vl_cat = func.call @join4(%vls1, %vls2, %vls3, %vls4) : (buffer, buffer, buffer, buffer) -> (buffer)
  %rl_cat = func.call @join4(%rls1, %rls2, %rls3, %rls4) : (buffer, buffer, buffer, buffer) -> (buffer)
  %ok6d = func.call @equal(%vl_cat, %exp_ans) : (buffer, buffer) -> (i1)
  %ok6e = func.call @equal(%rl_cat, %exp_sec) : (buffer, buffer) -> (i1)
  %vlc, %rlc, %plc, %stlc, %srlc = func.call @drain_output(%ca, %z64, %st_low, %final) : (buffer, i64, i64, i32) -> (buffer, buffer, i64, i64, i32)
  %ok6f = func.call @equal(%vlc, %ca) : (buffer, buffer) -> (i1)
  %ok6_0 = scalar.andi %ok6a, %ok6b : i1
  %ok6_1 = scalar.andi %ok6c, %ok6d : i1
  %ok6_2 = scalar.andi %ok6e, %ok6f : i1
  %ok6_3 = scalar.andi %ok6_0, %ok6_1 : i1
  %ok6 = scalar.andi %ok6_3, %ok6_2 : i1

  %r1_i = scalar.extui %ok1 : i1 to i32
  %r2_i = scalar.extui %ok2 : i1 to i32
  %r3_i = scalar.extui %ok3 : i1 to i32
  %r4_i = scalar.extui %ok4 : i1 to i32
  %r5_i = scalar.extui %ok5 : i1 to i32
  %r6_i = scalar.extui %ok6 : i1 to i32
  func.return %r1_i, %r2_i, %r3_i, %r4_i, %r5_i, %r6_i : i32, i32, i32, i32, i32, i32
}

check.case public @reasoning_none_policy {
  %sup, %eff, %def, %ok, %snb, %slb = func.call @test_reasoning_none() : () -> (i32, i32, i32, i32, i32, i32)
  %e85 = check.literal value(85) : i32
  %d4 = check.literal value(4) : i32
  %one = check.literal value(1) : i32
  %two = check.literal value(2) : i32
  %zero = check.literal value(0) : i32
  check.expect.equal actual(%sup) expected(%one) : i32
  check.expect.equal actual(%eff) expected(%e85) : i32
  check.expect.equal actual(%def) expected(%d4) : i32
  check.expect.equal actual(%ok) expected(%one) : i32
  check.expect.equal actual(%snb) expected(%two) : i32
  check.expect.equal actual(%slb) expected(%zero) : i32
  %o1, %o2, %o3, %o4, %o5, %o6 = func.call @test_reasoning_none_output() : () -> (i32, i32, i32, i32, i32, i32)
  check.expect.equal actual(%o1) expected(%one) : i32
  check.expect.equal actual(%o2) expected(%one) : i32
  check.expect.equal actual(%o3) expected(%one) : i32
  check.expect.equal actual(%o4) expected(%one) : i32
  check.expect.equal actual(%o5) expected(%one) : i32
  check.expect.equal actual(%o6) expected(%one) : i32
  check.return
}
"""
module += "func.def public @test_tool_json_guard() -> (i32, i32, i32, i32, i32, i32) {\n"
module += "  %sv0 = scalar.constant 0 : i32\n  %si0 = scalar.constant 0 : i32\n  %z64 = scalar.constant 0 : i64\n"
for idx in range(len(_valid_json_samples)):
    module += (
        f"  %v{idx} = global.load @test_jv_{idx} : buffer\n"
        f"  %vb{idx} = func.call @nc_is_valid_json(%v{idx}) : (buffer) -> (i1)\n"
        f"  %vi{idx} = scalar.extui %vb{idx} : i1 to i32\n"
        f"  %sv{idx + 1} = scalar.addi %sv{idx}, %vi{idx} : i32\n"
    )
for idx in range(len(_invalid_json_samples)):
    module += (
        f"  %iv{idx} = global.load @test_ji_{idx} : buffer\n"
        f"  %ib{idx} = func.call @nc_is_valid_json(%iv{idx}) : (buffer) -> (i1)\n"
        f"  %ii{idx} = scalar.extui %ib{idx} : i1 to i32\n"
        f"  %si{idx + 1} = scalar.addi %si{idx}, %ii{idx} : i32\n"
    )
module += f"""  %bm = global.load @test_bad_mixed : buffer
  %wg = global.load @test_want_good : buffer
  %gm = func.call @parse_tools(%wg, %bm, %z64) : (buffer, buffer, i64) -> (buffer)
  %em = func.call @equal(%gm, %wg) : (buffer, buffer) -> (i1)
  %em32 = scalar.extui %em : i1 to i32
  %bo = global.load @test_bad_only : buffer
  %we = global.load @test_want_empty : buffer
  %go = func.call @parse_tools(%we, %bo, %z64) : (buffer, buffer, i64) -> (buffer)
  %eo = func.call @equal(%go, %we) : (buffer, buffer) -> (i1)
  %eo32 = scalar.extui %eo : i1 to i32
  %fn = global.load @test_fn_name : buffer
  %ba = global.load @test_bad_arg : buffer
  %wf = global.load @test_want_fallback : buffer
  %rf, %rl = func.call @render_tool(%fn, %ba, %z64) : (buffer, buffer, i64) -> (buffer, i64)
  %ef = func.call @equal(%rf, %wf) : (buffer, buffer) -> (i1)
  %ef32 = scalar.extui %ef : i1 to i32
  %ea = global.load @test_empty_arg : buffer
  %wef = global.load @test_want_empty_fallback : buffer
  %ref, %rel = func.call @render_tool(%fn, %ea, %z64) : (buffer, buffer, i64) -> (buffer, i64)
  %eef = func.call @equal(%ref, %wef) : (buffer, buffer) -> (i1)
  %eef32 = scalar.extui %eef : i1 to i32
  func.return %sv{len(_valid_json_samples)}, %si{len(_invalid_json_samples)}, %em32, %eo32, %ef32, %eef32 : i32, i32, i32, i32, i32, i32
}}

check.case public @tool_json_validation {{
  %nv, %ni, %pm, %po, %rf, %ref = func.call @test_tool_json_guard() : () -> (i32, i32, i32, i32, i32, i32)
  %want_v = check.literal value({len(_valid_json_samples)}) : i32
  %zero = check.literal value(0) : i32
  %one = check.literal value(1) : i32
  check.expect.equal actual(%nv) expected(%want_v) : i32
  check.expect.equal actual(%ni) expected(%zero) : i32
  check.expect.equal actual(%pm) expected(%one) : i32
  check.expect.equal actual(%po) expected(%one) : i32
  check.expect.equal actual(%rf) expected(%one) : i32
  check.expect.equal actual(%ref) expected(%one) : i32
  check.return
}}
"""
subprocess.run([loom_test_bin(), "-"], input=module, text=True, check=True)


def run_gpu_checks():
    import numpy as np

    src = (package / "program/llm.loom").read_text()

    def extract(name):
        s = src.index(f'kernel.def export("{name}")')
        return src[s:src.index("\n}", src.index("} launch(", s)) + 2]

    with tempfile.TemporaryDirectory() as tmp_s:
        tmp = Path(tmp_s)
        code = [extract("nemo_verify_rows_c16"), extract("map_tokens_4096"), extract("nemo_panel_tail")]
        types = {}
        cases = []

        def data(case_id, name, arr):
            a = np.ascontiguousarray(arr, dtype="<i4").reshape(-1)
            path = f"{case_id}_{name}.npy"
            np.save(tmp / path, a)
            types[name] = f"tensor<{a.size}xi32>"
            code.append(f'  %{name} = check.file.read.npy path("{path}") : {types[name]}')

        def expect(case_id, name, arr):
            data(case_id, name + "_exp", arr)
            code.append(f"  check.expect.bitwise actual(%{name}) expected(%{name}_exp) : {types[name]}")

        # Case 1: @nemo_verify_rows_c16 on [2, 2, 2, 1, 8] (15 live rows; plain 8-token tail selected at row 14).
        cases.append("verify_rows_c16_ok8")
        code.append("check.case public @verify_rows_c16_ok8 {")
        meta = np.zeros(4 + 8 * 9, "<i4")
        meta[:4] = [5, 2, 0, 15]
        spans_cfg = [(2, 5), (2, 5), (2, 5), (1, 1), (8, 1)]  # flags: 5=spec+sel, 1=plain+sel
        pack_meta = np.zeros(32, "<i4")
        pack_meta[:2] = [15, 5]
        cur = 0
        want_rows = np.zeros(4 + 16 * 9, "<i4")
        want_rows[:4] = [15, 2, 0, 15]
        for s_idx, (ln, fl) in enumerate(spans_cfg):
            rec = [ln, 100 + s_idx * 10, 0, s_idx, cur, 0, fl, 0, 0]
            meta[4 + s_idx * 9 : 4 + (s_idx + 1) * 9] = rec
            pack_meta[2 + s_idx] = cur
            pack_meta[10 + s_idx] = ln
            is_spec = bool(fl & 4)
            for j in range(ln):
                r_rec = list(rec)
                r_rec[0] = (j + 1) if is_spec else ln
                r_rec[6] = (fl | 1) if is_spec else (fl if j + 1 == ln else (fl & ~1))
                want_rows[4 + (cur + j) * 9 : 4 + (cur + j + 1) * 9] = r_rec
            cur += ln
        data("c0", "meta", meta)
        data("c0", "pm", pack_meta)
        data("c0", "rows", np.zeros(4 + 16 * 9, "<i4"))
        code.append(f"  kernel.launch @nemo_verify_rows_c16(%meta, %pm, %rows) : ({types['meta']}, {types['pm']}, {types['rows']})")
        expect("c0", "rows", want_rows)
        code.extend(["  check.return", "}"])

        # Cases 2..5: @map_tokens_4096 across 5, 6, 7, and 8 prefill spans (covering upper spans 4..7).
        for n_spans in (5, 6, 7, 8):
            cname = f"map_tokens_4096_{n_spans}spans"
            cases.append(cname)
            code.append(f"check.case public @{cname} {{")
            m = np.zeros(4 + 16 * 9, "<i4")
            m[0] = n_spans
            want_pos = np.full(4096, -1, "<i4")
            want_row = np.full(4096, -1, "<i4")
            want_span = np.full(4096, -1, "<i4")
            cur = 0
            for si in range(n_spans):
                ln = 37 + si * 13
                st = 2048 + si * 256
                rw = si
                m[4 + si * 9 : 4 + (si + 1) * 9] = [ln, st, 0, rw, cur, 0, 1, 0, 0]
                want_pos[cur : cur + ln] = st + np.arange(ln, dtype="<i4")
                want_row[cur : cur + ln] = rw
                want_span[cur : cur + ln] = si
                cur += ln
            want_tm = np.array([1, 0, 0, 0, cur, 0], "<i4")
            tag = f"s{n_spans}"
            data(tag, "meta", m)
            data(tag, "pos", np.full(4096, -9, "<i4"))
            data(tag, "row", np.full(4096, -9, "<i4"))
            data(tag, "span", np.full(4096, -9, "<i4"))
            data(tag, "tm", np.full(6, -9, "<i4"))
            code.append(
                f"  kernel.launch @map_tokens_4096(%meta, %pos, %row, %span, %tm) : "
                f"({types['meta']}, {types['pos']}, {types['row']}, {types['span']}, {types['tm']})"
            )
            expect(tag, "pos", want_pos)
            expect(tag, "row", want_row)
            expect(tag, "span", want_span)
            expect(tag, "tm", want_tm)
            code.extend(["  check.return", "}"])

        # Rebase tail tokens on a cached row without changing the sampling record or stale padding.
        for n in (1, 2, 3, 4, 5, 6, 7, 8, 1025):
            tag = f"panel_tail_{n}"
            cases.append(tag)
            code.append(f"check.case public @{tag} {{")
            packet = np.array([1, 2, 0, 4096, 4096, 65536, 13, 15, 0, 17, 64 | 32, 20, 1085,
                               (n << 8) | 33, 1, 2, 3, 4], "<i4")
            ids = np.arange(1000, 1000 + 8192, dtype="<i4")
            data(tag, "packet", packet)
            data(tag, "ids", ids)
            code.append(f"  kernel.launch @nemo_panel_tail(%packet, %ids) : ({types['packet']}, {types['ids']})")
            packet[3:6] = n, min(n, 1024), 65536 + 4096
            packet[10], packet[13] = 33, 0  # sample with penalties, no second admission
            ids[:n] = ids[4096:4096 + n]
            expect(tag, "packet", packet)
            expect(tag, "ids", ids)
            code.extend(["  check.return", "}"])

        (tmp / "cases.loom").write_text("\n".join(code) + "\n")
        res = subprocess.run(
            [loom_test_bin(), "cases.loom", "--target=amdgpu:gfx1151", "--device=amdgpu"],
            cwd=tmp, text=True, stdout=subprocess.PIPE,
        )
        if res.returncode:
            raise SystemExit(res.stdout[-2000:] or f"loom-test exited {res.returncode}")
        report = json.loads(res.stdout)
        assert report["sample_count"] == len(cases) and all(s["passed"] for s in report["samples"])
        print(f"OK: {len(cases)} gfx1151 checks (@nemo_verify_rows_c16 [2,2,2,1,8], 5-8 spans and short prefill tails)")


if args.gpu:
    run_gpu_checks()
