# AGENTS.md

You are working in textiles: community Loom programs that run on halogen.

## Resources

Read the relevant guide before editing:

- **Submission rules, `provenance.json`, performance PRs, progression charts:**
  [CONTRIBUTING.md](CONTRIBUTING.md) and
  [`.github/PULL_REQUEST_TEMPLATE/performance.md`](.github/PULL_REQUEST_TEMPLATE/performance.md)
- **Package setup (`model.json`, `llm_config.json`, tokenizer, rows/slots, basic Halogen checks):**
  [docs/program-guide.md](docs/program-guide.md)
- **Starting a new model or changing weights — kernel kit inventory:**
  run `python3 tools/sync-kernels.py --list` and check
  [kernels/registry.json](kernels/registry.json), [kernels/README.md](kernels/README.md),
  [kernels/BENCHMARKS.md](kernels/BENCHMARKS.md),
  and [docs/kernel-kit.md](docs/kernel-kit.md). Reuse or adapt matching kernels
  and packers before writing new ones from scratch.
- **Picking a weight format or quantization recipe:**
  review [formats/README.md](formats/README.md) (along with
  [formats/BENCHMARKS.md](formats/BENCHMARKS.md),
  [formats/PREPROCESSING.md](formats/PREPROCESSING.md), and
  [formats/hybrid-recipes.md](formats/hybrid-recipes.md)). Choose a researched
  format matching the target hardware, memory budget, and quality/throughput
  goals before defaulting to an ad-hoc quant or inventing a new format.
- **Writing or optimizing Loom 0.3.0 kernels on `gfx1151` (`iu4` WMMA, occupancy/MALL, speculative drafting/verify, IR quirks):**
  [docs/gfx1151-playbook.md](docs/gfx1151-playbook.md)
- **Testing, benchmarking, caching, quality gating, and release hygiene (`loom-opt`/`loom-test`/`loom-benchmark`, stock 110 GB admission, prefix/disk cache parity, paired baselines, HF weights-only repos):**
  [docs/verification-and-release.md](docs/verification-and-release.md)

## Submission summary

- One program folder per pull request: `programs/<author>/<program>/`, a Loom
  text package (`model.json` + `program/*.loom`) and `provenance.json`.
- `model.id` in `model.json` is `<author>/<program>`.
- `bash tools/check.sh` must pass before opening a pull request.
- If a change sets a new best value on a chart in
  `docs/progression/<author>/<program>.json`, append a milestone per
  [CONTRIBUTING.md](CONTRIBUTING.md#progression-charts) using only values the
  PR reports. Do not edit `.svg` files or README chart blocks: CI generates them.

## Hard rules

- Never commit weights (`.gguf`, `.safetensors`, `.irpa`, `.hgn`, `.bin`,
  `.pt`, `.pth`, `.ckpt`, `.onnx`). Pin them by upstream repository and
  40-character commit SHA in `model.json` and `provenance.json`.
- Never copy code from an unnamed or unlicensed source. Record every upstream
  source in `provenance.json` `derived_from` using only public URLs and
  allowed licenses (`Apache-2.0`, `Apache-2.0 WITH LLVM-exception`, `MIT`,
  `BSD-2-Clause`, `BSD-3-Clause`, `ISC`).
- Declare every third-party file in the folder (such as `tokenizer.json` and
  retained upstream MIT `LICENSE` files) in `third_party_files` with its source
  and license.
- Do not edit `LICENSE`, `NOTICE`, or `CONTRIBUTING.md` in a program submission.
- Do not name a program `halogen` or `halogen-*`.
- Do not report a test you did not run. Record the Halogen image version and
  tests run in `provenance.json` `tested_with`.
