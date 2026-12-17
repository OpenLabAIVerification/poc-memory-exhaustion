# AGENTS.md

Instructions for coding agents and humans working in this repository. `CLAUDE.md` imports this file, so every agent reads the same rules.

## Project

A proof of concept for memory exhaustion. `README.md` holds the claim, setting, adversary, mechanism and success criterion. Where one is still blank, ask the maintainer before building on an assumption.

## No stack yet

Language, framework, hardware and build tooling are not chosen. Do not pick them yourself. Once the maintainer decides, record the decision and its reason in `README.md` § Decisions, then fill in § Commands below.

## Rules

1. **Hardware results come from hardware.** A simulated, mocked or emulated run is labelled as such and never reported as a measurement on an accelerator.
2. **Never fabricate or round away results.** A failed run is kept with its command, exit code and last lines. Report ranges and sample sizes, never a single best run.
3. **Every result is reproducible.** Record device model, driver, firmware and library versions, the commit hash and the exact command.
4. **Timing claims say what was timed.** The clock used, what lies inside the interval, and the spread across runs.
5. **Each mechanism ships with its attack.** Run the best cheating strategy you know (compress, offload, recompute, relay) against it and record the outcome.
6. **No secrets, hosts or personal data.** No keys, tokens, SSH aliases, IP addresses, hostnames, usernames, account names or serial numbers in code, logs, results or commit messages. Strip them before committing.
7. **Large artifacts stay out of git.** Memory dumps, traces and datasets are referenced by hash with the command that regenerates them.
8. **Precise language.** Say bound, attested, sampled or timed, and state the assumption. No "secure" or "proves" without saying what and under which assumption.

## Commands

Build: `cargo build --release`. Test: `cargo test`. Small run: `cargo run --release -- audit configs/small.conf 100`. Legacy full run: `cargo run --release -- audit configs/local.conf 100`. DRSample: `cargo run --release -- dr-run 4096`. Tiny exact solver: `cargo run --release -- dr-solve 6 3`.

## Layout

| Path | What |
|---|---|
| `README.md` | the idea, open questions, reporting rules, related work, decisions |
| `AGENTS.md` | this file |
| `CLAUDE.md` | imports this file |
| `src/` | Rust baseline protocol and recomputation attack |
| `configs/` | small and 1 GiB experiment parameters |
| `scripts/` | process-memory and H100 experiment runners |
| `workloads/` | fixed synthetic inference prompt corpus |
| `cuda/` | experimental H100 challenge worker and SHA-256 implementation |

Add a row for each top-level folder you create.

## Writing style

Plain, dense, active voice, short sentences. Numbers carry units and conditions.

H100 build: `bash scripts/build_cuda.sh`. Runner: `python3 scripts/h100.py configs/h100-small.json`. Requires real CUDA hardware for GPU measurements.

Packaged H100 run: `bash scripts/h100.sh run 1g`. Summary: `bash scripts/h100.sh summary RESULTS_DIRECTORY`. Runner tests: `python3 scripts/test_h100_project.py`.

Qwen environment: `bash scripts/qwen.sh install`. Download: `bash scripts/qwen.sh prepare`. Compare: `bash scripts/qwen.sh compare`. Deadline calibration: `bash scripts/qwen.sh calibrate`. Training attack: `bash scripts/qwen.sh train`. Rebuild a report: `bash scripts/qwen.sh report RESULTS_DIRECTORY`. Tests: `python3 scripts/test_qwen.py`.

Lockdown environment: `bash scripts/lockdown.sh install`. Run: `bash scripts/lockdown.sh run`. Summary: `bash scripts/lockdown.sh summary RUN_DIRECTORY`. Tests: `python3 scripts/test_lockdown.py`.

Resident pacing sweep: `bash scripts/lockdown.sh pace`. Use `LOCKDOWN_PYTHON=.venv-qwen/bin/python` to reuse the existing inference environment without loading inference.

Capacity batch: `bash scripts/lockdown.sh submit-capacity [--smoke]`. Status: `bash scripts/lockdown.sh status JOB_ID`. Tests: `python3 scripts/test_capacity.py`.

Qwen LoRA lockdown (experimental): install `scripts/requirements-lockdown-qwen.txt` in the lockdown environment; pin the downloaded checkpoint revision in `configs/lockdown-qwen.json`; submit with `bash scripts/lockdown.sh submit-capacity --config configs/lockdown-qwen.json --mem 300G`. See README limitations before running.

Qwen lockdown preparation: `bash scripts/lockdown.sh prepare-qwen`.
Tiny CUDA update comparison: `.venv-lockdown/bin/python scripts/check_qwen_update.py`.
Full-model smoke: `bash scripts/lockdown.sh submit-capacity --config configs/lockdown-qwen.json --qwen-smoke --remaining-gib 8`.
Transfer trace: append `--profile` to that smoke command; diagnostic only.
Local checks: `python3 scripts/test_qwen_lockdown.py` plus the existing lockdown and capacity tests.

Prover-only occupancy: `bash scripts/lockdown.sh prover-capacity --smoke`, then `bash scripts/lockdown.sh prover-capacity` inside an exclusive GPU allocation. Tests: `python3 scripts/test_prover_capacity.py`. No training is started.
