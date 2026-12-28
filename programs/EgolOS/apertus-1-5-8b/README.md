# Apertus 1.5 8B Text

Apertus 1.5 8B Text ported to Loom from the public text Q4_K_M GGUF. It is the
ordinary chat model (Deliberation disabled) for general chat and answer
generation on a single 128 GB Strix Halo machine.

- **Weights:** [Colby/apertus-v1.5-8b-text-Q4_K_M-GGUF](https://huggingface.co/Colby/apertus-v1.5-8b-text-Q4_K_M-GGUF)
  at `248ec68a63e219e3f061e4c946fc8a20d63b9975`, Apache-2.0, 5,059,027,136 bytes
  (4.71 GiB) download. Prepared origin: `@prepared/`, file
  `apertus-v1.5-8b-text-q4_k_m.gguf`.
- **Memory needed:** about 11 GiB GPU memory (about 4.7 GiB weights, 1.5 GiB KV
  pool for 12,288 positions, about 3.5 GiB workspace).
- **Conversations at once and context for each:** 4 conversations at once
  (`rows: 4`, `max_sessions: 4`) and 8,192 tokens of context each. Do not set
  `HALOGEN_KV_SLOTS` above 4; the kernels are built for at most 4 rows. Requests
  past the limit wait in the queue. The 12,288-position KV pool is shared by all
  sessions and the prefix cache, so the four sessions cannot all hold full
  8,192-token histories at once. The model was trained for up to 262,144 tokens;
  this preset deliberately keeps 8,192 so the package fits in 11 GiB.
- **Tools, reasoning levels, images:** tool calls in the model's native Apertus
  format (`call_format: apertus`, structured as `{"name": arguments}` entries
  inside `<|tools_prefix|>[...]<|tools_suffix|>`), with tool declarations
  rendered as the TypeScript type block of the official chat template. The
  renderer covers nullable fields, enum and type lists, arrays of strings and
  objects, nested objects, `oneOf` unions, and scalar defaults (string,
  number, boolean, null). Each declaration ends with `;`, adjacent declarations
  are separated by a single newline, and no newline follows the last one.
  Template-compatible limits: `nullable: true` adds `| null` only to strings
  without an enum and to arrays (numbers, integers, booleans and objects ignore
  it, as in the template); composite defaults are echoed from the request JSON,
  so non-canonical whitespace or key order is preserved rather than normalised
  by Jinja's `tojson`; keywords the template does not read (`allOf`, `anyOf`,
  `$ref`, `additionalProperties`, etc.) are ignored; `oneOf` variants are
  rendered individually following the template's loop scoping.
  `tool_choice` `auto` (or omitted) and `none` work; `required` and named tool
  forcing are refused with 400 by the Loom engine (this call format has no
  forced form yet). No reasoning levels (Deliberation is disabled in this
  package), no images or audio (text-only checkpoint).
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
EVO-X2 (Ryzen AI Max+ 395, 128 GB), one client, greedy, 1,641-token cold prompt
and a 63-107-token reply:

| Clients | Prompt tokens | Prefill tok/s | Decode tok/s |
| ---: | ---: | ---: | ---: |
| 1 | 1641 | 1643-1698 | 41.2-41.5 |

A warm prefix-cache hit on the same prompt made prompt time part negligible
(about 0.03 s to first token).

## What was tested

Tested with `halogen-flash-server 0.25.0` (Loom 0.3.0, `native` mode, model id
`EgolOS/apertus-1-5-8b`):

- `tools/check.sh` passes in the textiles repository.
- Halogen starts the package in native mode: `ready in 2.2 s: rows 4, context
  8192, prefix cache on, sessions 4`, `tool calls: format apertus`, and the
  sampler overlay applies.
- Tool calls: a request with a `get_weather` schema returned
  `{"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}` with
  `finish_reason: tool_calls`; a preamble plus a call (content + `tool_calls`)
  was returned intact; the parser accepted a `tool` result and answered the
  follow-up using it; streamed tool calls arrived as `delta.tool_calls`.
  `tool_choice: none` suppressed calls, while `required` and named forcing
  returned 400 from the Loom engine.
- Tool prompt parity against the official Apertus jinja template: rendered
  prompts were identical string-for-string and token-ID-for-token-ID on a
  probe package for one tool (95 tokens), two tools (155), three tools (344)
  and six tools (506), plus nullable, arrays of objects, nested objects,
  enum/type-list/oneOf/default cases, no-description and no-parameter
  declarations. Live `/v1/chat/completions` `usage.prompt_tokens` matched the
  jinja-plus-llama.cpp-tokenizer reference on four live cases (69, 91, 102 and
  129 tokens). The separator is `;` followed by exactly one newline, with none
  after the last declaration (the template tokenizer's IDs for `;`, `;\n` and
  `;\n\n` are 1059, 1365 and 1640; the rendered prompt equals the template
  string and its token-ID list is identical to the template's).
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
- Clean install check: `tools/install.py` with the package on this branch
  downloaded the 5,059,027,136-byte weight into the package root (sha256
  matched) and the installed package served the 0.25.0 tool-call, follow-up,
  streaming, concurrency and slots-2 tests (launched on alternate port 18735
  to leave the running production server untouched).
- Other session limit: `HALOGEN_KV_SLOTS=2` starts cleanly (`rows 2, sessions
  2`) and answers correctly.
- Sampling: temperature 0 gives the same reply for seeds 1 and 2; temperature 1
  gives different replies for seeds 1, 2 and 3. `min_p`, `top_k`,
  `presence_penalty`, `frequency_penalty`, `repeat_penalty` and `seed` are
  accepted through the sampler overlay.
- Structured output: a `json_schema` `response_format` request returned valid
  JSON.
- More clients than rows: 8 simultaneous requests (4 rows) all returned HTTP
  200, with two batches of four served in turn.
- Cancelled requests: three streamed requests closed after 2 s; the following
  prompt `What is 17 + 25?` returned `17 + 25 = 42` each time and the server
  stayed healthy (0 in flight, 0 queued).
- Long conversation: a 1,381-token prompt sent twice returned the same reply
  at temperature 0; the second call reported `cached_tokens: 1380`.
- Comparison with llama.cpp: greedy output matched the llama.cpp baseline on all
  six stored 8B golden prompts (75, 69, 80, 35, 88 and 719 prompt tokens).
- xIELU parity: `expm1(min(x, eps))` uses a Taylor series for |x| < 1/32 and
  `exp(x) - 1` otherwise; the kernel test passes at 3e-8 absolute tolerance on
  near-zero inputs where the previous `exp(x) - 1` form failed (~2.4e-7 off).
- `loom-skills` gates for the package: kernel coverage 43/43 (69/69 kernels),
  golden 6/6, sampling check 11/11, context admission 8,064 of 8,192 tokens.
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
