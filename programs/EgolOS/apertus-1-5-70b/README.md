# Apertus 1.5 70B Text

Apertus 1.5 70B Text ported to Loom from the public text Q4_K_M GGUF. It is the
larger text model (Deliberation disabled) for high-quality chat and tool use on
a 128 GB unified-memory Strix Halo machine or a GPU with at least 53 GiB free.

- **Weights:** [katya228/Apertus-v1.5-70B-text-GGUF](https://huggingface.co/katya228/Apertus-v1.5-70B-text-GGUF)
  at `602f2f01c1e3ed4f8e3da4c56fb52c7b593f43ab`, Apache-2.0, 43,721,600,512
  bytes (40.7 GiB) download. Prepared origin: `@prepared/`, file
  `apertus-70b-Q4_K_M.gguf` (sha256
  `8507a6c4ef21a41848db84cdc8cd687b10a90fb9e7edbe94d08e05b228265de2`).
- **Memory needed:** about 53 GiB GPU memory (40.7 GiB weights, 3.8 GiB KV pool
  for 12,288 positions, about 4.0 GiB workspace). Use the smaller
  `EgolOS/apertus-1-5-8b` program on 11–16 GiB machines. Do not set
  `HALOGEN_KV_SLOTS` above 4; the kernels are built for at most 4 rows.
- **Conversations at once and context for each:** 4 conversations at once
  (`rows: 4`, `max_sessions: 4`) and 8,192 tokens of context each. Requests past
  the limit wait in the queue. The 12,288-position KV pool is shared by all
  sessions and the prefix cache, so the four sessions cannot all hold full
  8,192-token histories at once. The model was trained for up to 262,144 tokens,
  but a 262k KV pool on 70B would need about 80 GiB of extra memory, so this
  preset deliberately keeps 8,192.
- **Tools, reasoning levels, images:** native Apertus tool calls
  (`call_format: apertus`): TypeScript declarations in the developer block,
  calls as `{"name": arguments}` entries inside
  `<|tools_prefix|>[...]<|tools_suffix|>`, and tool results wrapped in
  `<|tool_output_start|>…<|tool_output_end|>`. Declarations render with the
  official chat template's rules: nullable fields, enum and type lists, arrays
  of strings and objects, nested objects, `oneOf` unions, and scalar defaults
  (string, number, boolean, null). Each declaration ends with `;`, adjacent
  declarations are separated by a single newline, and none follows the last.
  Template-compatible limits: `nullable: true` adds `| null` only to strings
  without an enum and to arrays (numbers, integers, booleans and objects ignore
  it, as in the template); composite defaults are echoed from the request JSON,
  so non-canonical whitespace or key order is preserved rather than normalised
  by Jinja's `tojson`; keywords the template does not read (`allOf`, `anyOf`,
  `$ref`, `additionalProperties`, etc.) are ignored; `oneOf` variants are
  rendered individually following the template's loop scoping. `tool_choice`
  `auto` (or omitted) and `none` work; `required` and named tool forcing are
  refused with 400 by the Loom engine. No reasoning levels (Deliberation is
  disabled), no images or audio (text-only checkpoint).
- **Requests must set `max_tokens`:** `halogen-flash-server 0.25.0` defaults to
  8,192 output tokens, which does not fit an 8,192-token context once the prompt
  is counted (a 63-token prompt with `max_tokens: 8192` needs 8,254 stored
  tokens and is rejected with HTTP 400). Send `max_tokens` (for example 4,096)
  on every request, or start the server with `HALOGEN_MAX_TOKENS_DEFAULT=4096`.
- **Sampling options applied:** temperature, top_p, top_k, seed, min_p,
  presence_penalty, frequency_penalty and repeat_penalty through the package's
  sampler options and halogen's sampler overlay.
- **Not supported:** `tool_choice` forced/named calls (engine 400),
  deliberation/thinking, vision or audio input, `logprobs`/`top_logprobs`,
  drafting, and `developer` messages.

## Speed

Measured inside `ghcr.io/peonist-ai/halogen-flash-server:0.25.0` on one GMKtec
EVO-X2 (Ryzen AI Max+ 395, 128 GB) at the default preset (rows 4, context
8192): native cold start is ready in 2.7 s. Four concurrent greedy requests
finished in 2.53 s wall time and eight concurrent requests in 5.24 s (two
batches of four). A greedy 8,140-token prompt plus a 2-token reply took 44.94 s;
a 102-token weather tool call took 27.01 s, and its 142-token follow-up took
9.17 s.

## What was tested

Tested with `halogen-flash-server 0.25.0` (Loom 0.3.0, `native` mode, model id
`EgolOS/apertus-1-5-70b`):

- `tools/check.sh` passes in the textiles repository.
- Halogen starts the package in native mode at the default preset (no
  `HALOGEN_KV_SLOTS`): `ready in 2.7 s: rows 4, context 8192, prefix cache on,
  sessions 4; compiled for 4`, `tool calls: format apertus`, `thinking: never`.
- Chat: "What is the capital of France?" → `The capital of France is Paris.`
  (69 prompt tokens, matching the official jinja template + tokenizer count).
- Tools: a `get_weather` request returned a valid tool call
  (`{"name": "get_weather", "arguments": "{\"city\": \"Paris\", \"days\": 3}"}`);
  the bounded runs hit the `max_tokens` cap (`finish_reason: length`) while the
  call itself was complete. A `tool` result for 15 °C and a follow-up question
  produced a correct jacket recommendation (102 and 142 prompt tokens, both
  matching the official template counts).
- Tool prompt parity against the official Apertus jinja template: rendered
  prompts were identical string-for-string and token-ID-for-token-ID on the
  70B package for one tool (95 tokens), two tools (147), nullable (114),
  complex nested/array/`oneOf`/defaults (208), enums/arrays (129) and no-param
  (72) cases. Live `/v1/chat/completions` `usage.prompt_tokens` matched the
  jinja-plus-70B-tokenizer reference on four live cases (69, 91, 102 and 129
  tokens). The separator is `;` followed by exactly one newline, with none
  after the last declaration (template token IDs for `;`, `;\n` and `;\n\n`
  are 1059, 1365 and 1640; rendered prompts equal the template string and
  therefore its token IDs).
  The array-of-objects type-length rule also matches the template: a schema with
  an optional string field named `一二三四五六七八九十` renders its inner type
  (39 characters, 59 UTF-8 bytes, still below the 50-character limit) rather
  than falling back to `any[]`.
- Chat-render fixes (verified on the probe package against the official
  template): tool-schema string defaults escape exactly like the template's
  `|tojson` filter (quotes, backslashes, control characters, UTF-8 and astral
  characters produce identical prompt strings); a `tool` message outside an
  assistant turn returns HTTP 400 `Tool message outside of assistant` like the
  template while a valid assistant `tool_calls` + `tool` chain still answers;
  and the Hermes text renderer skips tool entries with an empty member list
  (non-object entries) instead of reading past an empty members buffer. A `tool` message after an
  assistant message with plain content (no `tool_calls`) still returns HTTP
  500 `JSON members require an object or array` (pre-existing engine
  limitation; the template renders that history).
- Other session limit: `HALOGEN_KV_SLOTS=2` starts cleanly (`rows 2, sessions 2`)
  and answers correctly ("What is 6 * 7?" → "The answer is 42."; a weather
  tool call and tool follow-up returned 200; a `tool` message outside an
  assistant turn returned 400).
- Four-session default: four simultaneous requests all returned HTTP 200
  (`ok`) in 2.53 s. More clients than rows: eight simultaneous requests all
  returned HTTP 200 in 5.24 s (two batches of four); in-flight and queued
  returned to 0.
- Cancelled requests: three streamed requests were closed after 1.5 s; three
  repetitions of `What is 17 + 25?` then answered
  `The sum of 17 and 25 is 42` and the server stayed healthy (0 in flight,
  0 queued).
- Long prompt: an 8,140-token prompt (of the 8,192-token context) with
  `max_tokens: 8` returned `ok` (2 completion tokens) in 44.94 s; live
  `usage.prompt_tokens` matched the reference renderer at 8,140.
- Clean install: `tools/install.py` with this branch downloaded the 43.7 GB
  weight into the package root (sha256 matched the pinned value) and the
  installed package served the tests above (launched with 0.25.0 on alternate
  port 18735 to leave the running production server untouched).
- Comparison with llama.cpp (CPU, `--override-kv tokenizer.ggml.eos_token_id=int:68`):
  4 of 5 greedy prompts matched exactly (capital, primes, planet, name); one
  three-line haiku differed in line 3 with the same meaning (near-tie numeric
  difference from 80 quantized layers). The 70B eos token id in the GGUF is 2;
  this package uses 68 as required by the chat template.
- xIELU parity: `expm1(min(x, eps))` uses a Taylor series for |x| < 1/32 and
  `exp(x) - 1` otherwise; the kernel test passes at 3e-8 absolute tolerance on
  near-zero inputs where the previous `exp(x) - 1` form failed (~2.4e-7 off).
- Package preparation: `inspect_gguf.py` reports 804 tensors, 80 layers,
  H=8192, 64/8 heads, ffn 43008, vocab 131072, 80 xIELU values; tokenizer has
  131,072 tokens / 998 added control tokens.
- Tokenizer note: the upstream `tokenizer.json` keeps its legacy normalizer;
  nine active `Replace` rules rewrite literal spellings such as `<thought>` to
  their control-token forms before tokenization, while the `<answer>`/`</answer>`
  deletion rules never fire because those added tokens are `normalized: false`.
  Prompts without those literals are unaffected.

## License and notices

The program is licensed Apache-2.0. Generated from
[loom-fun/loom-skills](https://github.com/loom-fun/loom-skills) (MIT); the
MIT license text is in `LOOM-SKILLS-LICENSE` and the adapted
`ROCm/hrx-loom-library` notices are in `THIRD_PARTY_NOTICES.md`. The
`tokenizer.json` is derived from the model tokenizer under Apache-2.0; see
`provenance.json`.
