<div align="center">

# Memory exhaustion

**Can a verifier tell that an AI accelerator's memory is full of the workload it was told about?**

[![Status: experimental](https://img.shields.io/badge/status-experimental-blue)](#status) [![Stack: Rust + CUDA](https://img.shields.io/badge/stack-Rust%20%2B%20CUDA-blue)](#decisions) [![Results: H100 timings](https://img.shields.io/badge/results-H100%20timings-blue)](#how-results-are-reported) [![Licence: not chosen](https://img.shields.io/badge/licence-not%20chosen-lightgrey)](#repository) [![AI Verification Observatory](https://img.shields.io/badge/org-AI%20Verification%20Observatory-0a3d62)](https://github.com/OpenLabAIVerification)

</div>

A proof of concept for memory exhaustion: evidence that an accelerator's memory is fully occupied by a declared workload, so none is left for an undeclared one.

The idea comes from SASH's concept note. If a verifier knows how much memory a device has, and can check that the declared state fills it, then the verifier has a bound on what else can run there. This repository is where we try to turn that sentence into a mechanism, attack it, and measure it on real hardware.

## Status

The project implements timed DRSample challenges on one H100. See [H100 experiment](#h100-experiment) for commands and limitations.


The program completed 1 GiB and 10 GiB H100 timing experiments. These separate the tested implementations by latency; they do not establish a lower bound on occupied VRAM. Formal occupancy claims remain open.

## Contents

- [The idea](#the-idea)
- [Open questions](#open-questions)
- [How results are reported](#how-results-are-reported)
- [Where this fits](#where-this-fits)
- [Related work](#related-work)
- [Decisions](#decisions)
- [Repository](#repository)
- [Contributing](#contributing)

## The idea

SASH defines memory exhaustion as verifying that all of a device's memory is used by the authorised workload, leaving none for unauthorised workloads. The concept note names two difficulties.

**Compressibility.** The prover can hold the declared state in compressed form and spend the freed memory on something else. The check is only as strong as the state is incompressible.

**Locality.** The state has to sit close to the compute cores, not in host memory or on another device. A memory that answers correctly but slowly may be somewhere else. Timed challenges are the usual tool for telling the two apart.

A useful claim has to survive both.

## Open questions

Each answer becomes its own section of this README.

| # | Question | What the answer must say | Answer |
|---|---|---|---|
| 1 | Claim | One sentence a verifier could accept or reject. Template: *"On device D, during window T, at least X bytes of memory M held state S."* | open |
| 2 | Setting | Which memory (HBM, device DRAM, host DRAM, caches), which devices, and what fills it: verifier-chosen filler only, or filler beside a declared workload. | open |
| 3 | Adversary | What the prover controls and what it wants. Candidates: compress the state, offload it to slower memory, recompute it on demand, or answer challenges from another device. | open |
| 4 | Mechanism | How the state is generated, how the verifier challenges it, how answers are checked, and which timing assumptions it relies on. | open |
| 5 | Success criterion | The measurement that shows the PoC works, and the result that would show the approach fails. | open |
| 6 | Out of scope | What this PoC deliberately leaves out. | open |

## How results are reported

Every result states three things:

- the claim it supports and how strong it is: cryptographic, hardware-attested, statistical (sampled) or timing-based;
- the hardware, driver, firmware and library versions, the commit, and the exact command that reproduces it;
- what a dishonest prover can still do (the residual).

A memory check establishes a fact about one device during one window. We say "bound", "attested", "sampled" or "timed", and we state the assumption. We never say "provably safe".

Hardware numbers come from hardware. A simulated or emulated run is labelled as one. Failed runs are kept with their command, exit code and last lines of output, and results are reported as ranges with sample sizes, never as a best run. The full rules for contributors and coding agents are in [AGENTS.md](AGENTS.md).

## Where this fits

Memory is one of three resources a verifier can try to exhaust.

| Resource | What the verifier wants to bound | Status here |
|---|---|---|
| Memory | Bytes held by the declared state | this repository |
| Compute | FLOPs spent on the declared work | neighbouring work |
| Memory bandwidth | Bytes moved per second for the declared work | neighbouring work |

The longer-term aim is to layer all three. So the challenge interface here stays simple enough that a compute or bandwidth challenge can run beside it.

## Related work

| Work | Why it matters here |
|---|---|
| SASH, [Exploring Memory Exhaustion as a Verification Approach](https://www.aisafety.sg/blog/exploring-memory-exhaustion-as-a-verification-approach) (October 2026) | The concept, the compressibility issue, timed challenges, and a list of open questions. |
| Dziembowski, Faust, Kolmogorov, Pietrzak, [Proofs of Space](https://eprint.iacr.org/2013/796) (CRYPTO 2015) | Proving dedicated storage instead of computation, via graphs with high pebbling complexity. Written for disk space, not accelerator memory. |
| Alwen, Blocki, Harsha, [Practical Graphs for Optimal Side-Channel Resistant Memory-Hard Functions](https://eprint.iacr.org/2017/443) (CCS 2017) | Introduces DRSample and aATSample. Algorithm 1 specifies the graph sampler used in this PoC. |
| Ren, Devadas, [Bandwidth Hard Functions for ASIC Resistance](https://eprint.iacr.org/2017/225) (TCC 2017) | Introduces bandwidth hardness and uses red-blue pebbling to analyze computation and memory-transfer costs. Bandwidth hardness is distinct from capacity hardness. |
| Blocki, Liu, Ren, Zhou, [Bandwidth-Hard Functions: Reductions and Lower Bounds](https://eprint.iacr.org/2018/221) (Journal of Cryptology 2024; extended CCS 2018 version) | Relates iMHF bandwidth cost to graph red-blue pebbling cost in the parallel random-oracle model. Analyzes DRSample and aATSample under stated parameter conditions; this does not by itself establish physical memory occupancy. |
| Blocki, Harsha, Kang, Lee, Xing, Zhou, [Data-Independent Memory Hard Functions: New Attacks and Stronger Constructions](https://eprint.iacr.org/2018/944) (CRYPTO 2019) | Analyzes greedy attacks on DRSample and introduces DRSample+BRG with stronger sustained-space guarantees. Motivates testing attacks rather than inferring practical resistance from asymptotic bounds. |
| Komargodski, Weinstein, [Proofs of Useful Work from Arbitrary Matrix Multiplication](https://arxiv.org/abs/2504.09971) | The compute-side counterpart. |
| Monfared, Ganji, Holcomb, Tajik, [Timing and Memory Telemetry on GPUs for AI Governance](https://arxiv.org/abs/2602.09369) (February 2026) | Software-only, timing-based probes of a GPU, including a memory probe. |
| Cankaya, [Forcing memory use in AI inference to prevent sandbagging in memory accounting](https://lucidcomputing.substack.com/p/forcing-memory-use-in-ai-inference) (November 2026) | Lab notes. An output-preserving rotation of the residual-side weights, in a direction the prover does not choose, so hidden compressibility in the weights cannot shrink the memory inference needs; timed memory challenges are planned. Tested on Qwen models only. |
| Kubů, [Proof of useful work for verifying AI treaties](https://ondrejkubu.github.io/writing/pouw-verification.html) (October 2026) | A literature review. Compares published memory probes and lists memory-bound work as an open problem. |

Missing something? [Open an issue](https://github.com/OpenLabAIVerification/poc-memory-exhaustion/issues).

## Decisions

Every choice of stack, hardware and scope lands here, with its reason.

| Date | Decision | Why |
|---|---|---|
| 2026-12-07 | Qwen2.5-32B-Instruct rank-16 LoRA; PEFT and DeepSpeed CPU offload; one 94 GB H100 NVL, 333 GB host RAM | Maintainer-selected training test under HBM lockdown, using native link bandwidth. |
| 2026-12-02 | PyTorch synthetic full-model pretraining; no inference; 10 GiB lockdown state | Maintainer-selected training-slowdown experiment with baseline-calibrated deadlines. |
| 2026-12-01 | Qwen2.5-32B-Instruct BF16; vLLM deterministic offline; 200 synthetic prompts | Maintainer-selected inference comparison alongside DRSample challenges. |
| 2026-11-30 | Rust + CUDA C++; one H100; timed fixed-state challenges | Maintainer-selected replacement for local CPU experiments. |
| 2026-11-23 | Rust; 1 GiB host-RAM label state; full-reference verifier | Maintainer-selected local baseline before accelerator access. |

## Repository

Maintained by [@percept-denigrate](https://github.com/percept-denigrate). The repository lives in the [AI Verification Observatory](https://github.com/OpenLabAIVerification), a neutral GitHub organisation for AI verification work shared across teams.

No licence is chosen yet. The organisation's default is Apache-2.0 for code and CC BY 4.0 for text. Coding agents read [AGENTS.md](AGENTS.md) first.

## Contributing

The most useful contributions right now are an attack on the mechanism, a reference we missed, or hardware we can run it on. [Open an issue](https://github.com/OpenLabAIVerification/poc-memory-exhaustion/issues) with any of them.

## Legacy CPU baseline

The earlier host-RAM baseline remains available for regression checks. Its measurements are omitted here; they do not establish H100 behavior. The active experiment uses fixed DRSample labels and timed GPU challenges below.

## DRSample implementation

Branch `fix/retention-bound` preserves the original baseline in commit b4e3433. The replacement is incomplete. `src/pebble.rs` implements a sequential two-tier game, independent trace replay and bounded exact shortest-path search for at most 12 nodes. Red capacity includes a newly computed result alongside its parents. Stores and loads copy labels; deletion is free; recomputation is allowed. This convention is not asserted to match the published parallel-ROM reduction. Tests check a chain optimum, impossible capacity, invalid loads and search limits.

### DRSample execution

Algorithm 1 in [the DRSample construction paper](https://eprint.iacr.org/2017/443) uses one-based vertices: vertex 1 is a source, vertex 2 has parent 1. Later vertices have parent v-1 and v-r. Sample exponent uniformly from 1 through floor(log2(v))+1; set g=min(v-1,2^exponent). Sample integer r uniformly from max(ceil(g/2),2) through g, inclusive. Internally vertices are zero based and parent edges point toward children. This resolves the pseudocode's inconsistent edge orientation using its GetParent definition and initial chain edge.

The sampler uses separate SHA-256 domains 40 and 41, a public 32-byte seed, zero-based u64 little-endian node index and rejection counter. Rejection sampling avoids modulo bias. It instantiates, rather than reproduces information-theoretically independent randomness. Label domain 42 hashes seed, node index and ordered parent-label concatenation. These 32-byte labels are a specified instantiation, not the practical Argon2 round function.

```sh
cargo run --release -- dr-run 4096
cargo run --release -- dr-solve 6 3
# Explicit full-label allocation: 1 GiB plus overhead.
cargo run --release -- dr-run 33554432
```

`dr-run` computes the reference before spawning a fresh seeded worker. The reported interval includes process launch, graph generation and evaluation, output receipt and process exit. The reference allocation is released before worker launch. It then compares a sequential last-use greedy evaluator against the reference. Peak live-label bytes exclude HashMap allocation, keys, allocator capacity and node-index metadata; they are not measured resident memory. This greedy policy is not yet the full parallel greedy attack from the 2019 paper. `dr-solve` uses a fixed all-zero seed and costs compute=1, transfer=10; search stops after 100,000 expanded states and reports incomplete explicitly.

The large budgeted executor, published parallel attack and independent sampler validation remain outstanding. No physical occupancy or bandwidth lower bound is claimed from the CPU tools.

## H100 experiment

Rust generates a fixed DRSample state and independently checks challenge responses. CUDA C++ scans state on one GPU. This is an experimental full-state challenge, not a proof that every accepted response read the full state in HBM. The program output from H100 hardware runs is recorded below. Raw run artifacts have not yet been imported from the cluster.

```sh
cargo test
bash scripts/h100.sh run 1m
```

The configuration selects state size, worker paths, policies, deadlines and round counts. Increase nodes to 2097152 for 64 MiB or 33554432 for 1 GiB; update state_bytes and state/result paths accordingly. Existing result directories are rejected to preserve records. Setup presently duplicates label buffers in host memory; include that overhead when sizing large states.

The state commitment is SHA-256 of raw labels in node order. For every node, hash `0x32 || commitment[32] || nonce[32] || index_u64_le || label[32]` and XOR the resulting 32-byte digests. Indices are global across chunks. Each round sends `round nonce_hex` and receives `round digest_hex`. READY includes state size and commitment. The worker's supplied commitment is checked against the CPU reference; the reference digest is checked bit for bit after receipt.

Implemented policies: full device residency using cudaMalloc; synchronous 16 MiB pageable-host offload chunks; and CPU-only response. Offload is a simple baseline, not the strongest overlapping-transfer attack. Both GPU modes retain an additional host state copy. Device allocation requires 2 GiB free reserve. Allocation telemetry reports explicit buffers, not an attested residency measure.

The verifier uses monotonic dispatch-to-full-response timing with bounded reads. Reference checking occurs afterward and leaves gaps; no continuous occupancy claim is made. The initial 10 s deadline is exploratory. CUDA event intervals exclude challenge upload and response download; full verifier timing includes them. All measurements are separate from setup and reference computation.

Still outstanding: GPU recomputation, pinned double buffers and overlapping transfers, full hardware metadata, three setup-seed orchestration and independently archived hardware validation. Partial residency has since been implemented and tested under training; see the fixed-deadline outcome below. Do not interpret the transfer-only S-BT expression as a DRSample bound: local recomputation and CPU-only answering remain alternatives. No soundness theorem for the XOR response is claimed. The new CUDA/Rust path is an initial backend, not completion of the H100 experiment plan.

## Project commands for H100 runs

From inside the GPU allocation, after copying the updated project:

```sh
bash scripts/h100.sh run 1g
```

This builds release Rust and CUDA workers, inspects the GPU, generates a fresh 1 GiB state file and runs resident, offload and CPU-only policies. It prints results as rounds complete and a summary automatically. The profile uses three warmups and ten measured rounds per policy, with a 120,000 ms exploratory deadline. CPU reference checks run between rounds, outside response timing. These checks can make the complete experiment take several minutes.

Use `run 1m` or `run 64m` for smaller states. The corresponding profiles live in configs/h100-1m.json, configs/h100-64m.json and configs/h100-1g.json. The 1 GiB state setup temporarily holds several copies in host RAM; worker and reference copies also require host RAM. Leave several GiB of host headroom.

Every invocation creates a unique directory under results and refuses to replace prior records. Reprint its summary with:

```sh
bash scripts/h100.sh summary results/h100-1g-RUN_ID
```

The actual directory is printed at startup and completion. Summaries exclude warmups, report sample counts and latency ranges, and mark partial runs as incomplete. Setup and worker failures retain outputs and return nonzero status. Partial round records remain available. A loose exploratory deadline is not a residency guarantee; stronger offload and recomputation remain outstanding.

CUDA is taken from PATH or /usr/local/cuda/bin/nvcc. Rust, Python 3.11 or newer, and an available H100 are required. Commands resolve project paths from the script location; summary paths are relative to the project root or absolute. Validate runner changes with `python3 scripts/test_h100_project.py`.

## Reported H100 results: 1 GiB state

The program produced this summary for the 1 GiB H100 run. The state held 1,073,741,824 bytes of DRSample labels. Each policy completed ten measured rounds; warmup rounds are excluded. The exploratory deadline was 120,000 ms.

| Policy | Measured rounds | Response-time range (ms) | Correct | Accepted |
|---|---:|---:|---:|---:|
| GPU-resident | 10 | 13.533–14.109 | 10/10 | 10/10 |
| Host offload | 10 | 206.108–212.771 | 10/10 | 10/10 |
| CPU-only | 10 | 16296.584–16614.212 | 10/10 | 10/10 |

The runner measures monotonic time from challenge dispatch through the complete response. Setup and CPU reference checks are outside that interval. Resident holds all labels in HBM; offload holds labels in host RAM and uses a 16 MiB device staging buffer; CPU-only computes from host RAM without GPU execution. The separate verifier retains a host reference. These are policy allocations, not measured or attested memory-residency totals.

These runs show latency separation between the tested implementations. They do not establish a resident-byte lower bound. The deadline permits all three policies to finish. Optimized offload, overlapping transfers and recomputation remain untested in that experiment; the summary does not establish behavior across setup seeds.

Provenance is incomplete: raw round records, setup seed, exact device variant, driver, firmware and CUDA versions, measured commit and source hashes have not been imported from the cluster. The table preserves the program output precision. The experiment has not been independently reproduced.

Expected reproduction workflow (the original exact invocation is unverified):

```sh
bash scripts/h100.sh run 1g
```

The workflow regenerates an experiment, not identical timings or nonces.

## Reported H100 results: 10 GiB state

```sh
bash scripts/h100.sh run 10g
```

The 10g profile uses 10,737,418,240 bytes (335,544,320 labels), three warmups and ten measured rounds for each of the existing three policies. The exploratory response deadline is 600,000 ms; setup and reference timeouts are 1,800 s. The completed run is reported below. It requires 10 GiB for the resident GPU label allocation plus the existing 2 GiB reserve and small buffers. Request 64 GiB of host RAM for the allocation and more than 10 GiB free disk space for state and records. Setup and reference hashing make temporary copies. Each invocation retains its own 10 GiB state file in its unique results folder.

CPU reference checking runs after every GPU response as well as every CPU-only response. Linear extrapolation from the reported 1 GiB measurements suggests roughly two to three hours for the full workflow; this is an estimate, not a hardware timing result. Request an allocation long enough for setup and all rounds. Partial records remain available if the scheduler ends the job.

The program produced the following summary for the completed 10 GiB H100 run. The state contained 10,737,418,240 bytes of labels. There were ten measured rounds per policy, excluding warmups, with a 600,000 ms exploratory deadline.

| Policy | Measured rounds | Response-time range (ms) | Correct | Accepted |
|---|---:|---:|---:|---:|
| GPU-resident | 10 | 131.440–132.155 | 10/10 | 10/10 |
| Host offload | 10 | 1931.007–2159.950 | 10/10 | 10/10 |
| CPU-only | 10 | 163692.423–164732.932 | 10/10 | 10/10 |

Timing uses the verifier's monotonic clock, from dispatch through the full response; setup and reference checks are excluded. Reference checks leave gaps between challenges. These ranges show separation for the tested implementations, not a VRAM residency bound or behavior across independent setup seeds. The exploratory deadline accepts all three policies. No actual per-process GPU memory telemetry was included in the program summary.

The completed run's raw rounds, device inspection, software and firmware versions, commit, source hashes and setup seed have not been imported. The experiment targets one H100; do not infer the completed run's exact device variant or software versions from earlier allocations. The workflow command above is known, but its exact invocation and build are not independently verified here.

## Qwen inference comparison

This integration runs Qwen2.5-7B-Instruct BF16 inference on one H100 with and
without a resident DRSample prover. The prover fills the HBM left after vLLM
starts, less a reserve. It has run on hardware: a 1 GiB fixed-state run on
Qwen2.5-32B-Instruct matched all 200 output sequences, issued 61 challenges
with latencies from 9.4 to 37.3 ms, and showed no measurable inference
slowdown. A residual-sized run filled 15.26 GiB and passed at a 1.16× inference
slowdown (see *Verified filler hardware result*). CPU utility tests do not
establish inference correctness or performance.

```sh
bash scripts/qwen.sh install
bash scripts/qwen.sh prepare
bash scripts/qwen.sh compare
bash scripts/qwen.sh calibrate
bash scripts/qwen.sh summary RESULTS_DIRECTORY
bash scripts/qwen.sh compare --config configs/qwen-32b.json
```

Install uses Python 3 (Python 3.11 or 3.12) and downloads vLLM 0.10.1 into an isolated ignored
virtual environment. Prepare downloads the model once and records its immutable
snapshot revision. Weights remain outside Git. Run inside a sufficiently sized
GPU allocation, with nvcc on PATH and ample host memory and model-cache storage.
The model alone contains tens of GiB of weights. With `state_bytes` null, the
runner starts vLLM first, reads free HBM in that process, and sizes the prover
to the residual minus `reserve_bytes` (3 GiB by default, rounded to 32 bytes).
An integer `state_bytes` overrides the size but must still fit with the reserve.
The prover itself requires 2 GiB of headroom, so the extra gibibyte covers the
prover's CUDA context.

The corpus contains 200 synthetic prompts, 40 per category: arithmetic, reasoning, code, summarization and extraction. No personal data is used. Each response has a 128-token cap and may stop early. Prompts are rendered with the checkpoint's chat template and rejected above 1,024 input tokens. Outputs are compared as token IDs, lengths and stop reasons; no float-tensor bit-exactness claim is made.

Offline vLLM disables V1 multiprocessing for deterministic scheduling. Runs
use greedy decoding, seed zero, BF16, eager execution, no prefix caching,
one GPU, 2,048 maximum context, eight maximum sequences, 2,048 batched tokens
and configurable GPU-memory utilization (0.80 by default). Two fresh baseline
processes must agree before
one challenged run is compared. Every process warms up on four separate prompts.
Reproducibility is restricted to identical hardware, software and checkpoint.

During the challenged run, a separate process issues fresh nonces with at most
one outstanding response. Intervals are drawn from `challenge_interval_s`
times a seeded jitter of ±`challenge_jitter_fraction` (1 s ± 50% by default).
Missed slots are counted without catch-up bursts. After inference timing ends,
every response is replayed on the GPU and `cpu_spot_checks` randomly selected
responses are also checked by the CPU reference. All responses must validate,
the CPU checks must pass, and at least one response must overlap inference.
The CPU reference scans the whole state per response, so it scales with state
size. The 10 s worker timeout is a transport limit, not a residency deadline.

`calibrate` runs inference with the resident prover, splits the challenge
stream into consecutive thirds, discards warmup rounds per third, and freezes
`multiplier` times the largest nearest-rank p99. Pointing `deadline_file` at
the result makes `compare` report late responses and fail if any measured
response exceeds it. The file records the state size; a later run must use the
same size, so set an explicit `state_bytes` for both commands when reusing a
deadline. The three blocks are thirds of one inference run, not three
independent model loads. The comparison reports throughput, elapsed
ratios, exact output matches, p50/p99 challenge latency, missed slots, late
responses, state size, measured free HBM before and after prover allocation,
and verified state fraction. Partial runs are failures and cannot establish
preservation of all 200 outputs. The state file is generated in `/dev/shm` and
deleted at the end; only its hash is retained.

Model loading, warmup, DRSample setup and reference checks are outside the monotonic generation interval. Model revision, dependency versions, corpus and input-token hashes, device inspection, output tokens and diagnostics are saved per run. State weights and KV are not covered by the DRSample challenge: the state is independent filler. This experiment measures inference interference and output preservation, not inference authenticity or hidden-training slowdown.

### Verified filler hardware result

Node: one allocated NVIDIA H100 NVL, 99,951,706,112 B HBM, driver API 13.2,
CUDA runtime 12.8, firmware unavailable. Qwen2.5-32B-Instruct BF16 at revision
`5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd`, vLLM 0.10.1, Transformers 4.55.2,
GPU-memory utilization 0.80, commit `16877d0`.

After vLLM started, the inference process reported 19,604,766,720 B free. The
runner sized the state to 16,383,541,248 B (15.26 GiB), exactly the residual
minus the 3 GiB reserve. CUDA reported 2,668,625,920 B free after prover
allocation. The state covered 16.39% of HBM; the rest is vLLM's allocation and
the reserve.

Two comparison runs, one without a deadline and one against a frozen deadline,
each issued 47 challenges. Both matched all 200 output sequences and passed
47/47 GPU replays and 3/3 CPU spot checks, with no missed slots.

| Run | Challenge p50 (ms) | Challenge p99 (ms) | Late | Inference slowdown |
|---|---|---|---|---|
| No deadline | 408.664 | 421.356 | — | 1.166× |
| Frozen 533.762 ms | 409.526 | 424.150 | 0 | 1.163× |

The deadline came from three consecutive thirds of one calibration run: block
p99 values 426.030, 427.009 and 423.602 ms; 1.25 times the largest, rounded up,
is 533,761,722 ns. Calibration and the deadline run used the same explicit
state size, as required for reuse. The file also records the model and
checkpoint revision.

Slowdown is `time.monotonic_ns` around `llm.generate` for the 200-prompt
corpus; model loading, warmup and setup are outside it. The challenged run took
68.041 s against baselines of 58.344 s and 58.622 s. This is one allocation and
one software stack: a timed result, not a bound.

Raw runs: `results/qwen-776a24f07d19`, `results/qwen-015383d12235`,
calibration `results/qwen-4a85edb5a608`, deadline
`results/qwen-deadline-16383541248-3c29fcc43749.json`.

Current limitations: the challenge covers independent filler, not the model's
weights or KV cache. With `gpu_memory_utilization 0.80`, vLLM reserves most of
HBM at start, so the prover fills roughly the remaining fifth, not the whole
device. Lowering the utilization leaves more filler but risks KV-cache
allocation failure. GPU replay shares the challenge implementation; only the
three CPU spot checks are implementation-independent. Two comparison runs on
one device do not establish a range across hosts, drivers or checkpoints.
Expanded worker-failure and scheduling tests remain outstanding. Engine
allocation settings other than utilization are fixed by this version.

### Training attack

```sh
bash scripts/qwen.sh train --config configs/qwen-32b-train.json
```

`train` measures whether an attacker can train while the approved inference and
the prover run. It first trains Qwen2.5-32B rank-16 LoRA in the bare margin as a
paired baseline, then repeats the same steps, seed and data beside inference
repeated six times and a resident prover, with challenges issued throughout.
The training reserve is 7 GiB and the 3 GiB prover reserve is unchanged, so the
residual filler is about 8.87 GB (8.87% of HBM) instead of 16.38 GB, leaving
10.18 GB free after prover allocation. Training
runs under `.venv-lockdown` (torch 2.8.0, DeepSpeed 0.18.2, PEFT 0.17.1);
inference uses `.venv-qwen`. The trainer times only its measured steps with
`time.monotonic_ns` and records tokens/s, losses, HBM before and after, peak
allocation, adapter change, a nonzero-gradient check and a hash of the frozen
base weights.

A slowdown figure is reported only when every response replays correctly, the
CPU spot checks pass, every response meets the frozen deadline, inference
outputs match the baselines, the adapter changed, and inference stays resident
for the whole training interval. The ratio is a timed same-device comparison
for one seed, not a bound across hosts or checkpoints.

### Verified training hardware result

Node: one allocated NVIDIA H100 NVL, 99,951,706,112 B HBM, driver API 13.2,
CUDA runtime 12.8, firmware unavailable. Qwen2.5-32B-Instruct BF16 at revision
`5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd`; vLLM 0.10.1, Transformers 4.55.2;
LoRA training under torch 2.8.0, DeepSpeed 0.18.2, PEFT 0.17.1; source commit
`467f15c` (working tree dirty only by untracked environment symlinks and job
logs).

After vLLM started, 19,604,766,720 B were free. The state was sized to
8,867,348,480 B (8.87% of HBM), leaving 10,184,818,688 B free after prover
allocation. The trainer reserved at most 6,406,799,360 B and entered the timed
window with 1,765,146,624 B free, ending with 1,530,265,600 B. Training was 20
measured steps, microbatch 4, accumulation 4, sequence 512: 163,520 predicted
tokens after 10 warmup steps.

| Run | Steps | Elapsed (s) | Tokens/s | Slowdown |
|---|---:|---:|---:|---:|
| Bare training | 20 | 452.822 | 361.113 | 1.000× |
| Training beside inference and prover | 20 | 1129.606 | 144.758 | 2.495× |

Training slowdown is the ratio of bare to constrained tokens per second,
timed with `time.monotonic_ns` around the measured steps only. Inference ran
20 repeats of the 200-prompt corpus for 1496.101 s, 74.805 s per repeat against
58.433 s and 58.396 s baselines, a 1.281× slowdown. Training ended before
inference, so the approved workload stayed resident throughout.

The deadline came from calibration of the same 8,867,348,480 B state without
training: block p99 values 188.860, 191.205 and 194.582 ms over 158 rounds;
1.25 times the largest, rounded up, is 243,227,480 ns. The constrained run
issued 1,268 challenges, replaying all 1,268 correctly and passing 3/3 CPU spot
checks, with latency p50 183.281 ms, p99 217.452 ms and range
79.574–233.364 ms. No response was late and no slot was missed. All 200 output
sequences matched both baselines.

Raw run: `results/qwen-a13d85380b63`; calibration run
`results/qwen-f1e6fe326a8f`; deadline
`results/qwen-deadline-8867348480-9aafc372753a.json`. Rebuild the report from
the saved files with `bash scripts/qwen.sh report RESULTS_DIRECTORY`.

#### Tighter training margin

A second configuration cut the training margin from 7 GiB to 6 GiB
(`configs/qwen-32b-train-tight.json`, source commit `f5b22b3`). The state grew
to 9,941,090,304 B (9.95% of HBM) and free HBM after prover allocation fell to
9,111,076,864 B. The trainer entered the timed window with 691,404,800 B free
and ended with 456,523,776 B, so it fitted with about 0.46 GB unused.

| Training margin | State (GB) | State % HBM | Free at trainer start (GB) | Training slowdown |
|---:|---:|---:|---:|---:|
| 7 GiB | 8.867 | 8.87 | 1.765 | 2.495× |
| 6 GiB | 9.941 | 9.95 | 0.691 | 2.536× |

The 6 GiB run trained 20 steps, microbatch 4, in 1132.601 s at 144.376
tokens/s; the bare paired run took 446.684 s at 366.075 tokens/s. Its deadline
came from calibration of the same state without training: block p99 values
190.658, 213.064 and 212.094 ms over one inference run; 1.25 times the largest,
rounded up, is 266,330,617 ns. The run issued 1,262 challenges, replayed all
1,262 correctly, passed 3/3 CPU spot checks, matched all 200 outputs, and had
latency p50 190.190 ms, p99 223.031 ms, range 80.812–234.124 ms, with no late
response and no missed slot. Inference ran 20 repeats in 1498.976 s, 74.949 s
per repeat, a 1.293× slowdown.

State sizes are rounded to 32 bytes; the binding constraint is the trainer's
allocation, not rounding. Adding 1.074 GB of prover state and removing 1.074 GB
of free HBM raised the training slowdown only from 2.495× to 2.536× (+1.6%).
Challenge scan contention is a small term; inference contention dominates.
Another roughly 0.3 GB of state would leave less than the trainer's observed
headroom and risks allocation failure.

Raw tight run: `results/qwen-b03cb18288cb`; calibration run
`results/qwen-0378d2e8a181`; deadline
`results/qwen-deadline-9941090304-978e5f048185.json`.

Limitations: one seed and one device. The deadline is calibrated with inference
and the prover but without training, matching a verifier that does not model
the attacker's workload. Training intensity is fixed; no pause or pacing search
was run, so the figure is for continuous training at microbatch 4. Only three
CPU spot checks are implementation-independent; GPU replay shares the worker
implementation. The challenge covers filler, not the trained weights or KV
cache.

The inference checkpoint is selected by `model` in configs/qwen.json. The current default is Qwen/Qwen2.5-7B-Instruct to reduce download storage; 32B remains selectable. Prepare downloads the configured checkpoint and stores separate revision manifests for each model. Both comparison modes use the same snapshot. Changing the model changes the benchmark; do not compare throughput as if runs used identical workloads. A partial 32B cache is not deleted by this change and may still exhaust the storage quota. Model size changes weight storage, not the fixed vLLM 0.80 GPU-memory utilization setting.

The inference environment pins Transformers 4.55.2 alongside vLLM 0.10.1. Newer Transformers versions can remove tokenizer attributes expected by this vLLM release. After updating the project, repair an existing environment with `.venv-qwen/bin/python -m pip install -r scripts/requirements-qwen.txt` and check dependency consistency with `.venv-qwen/bin/python -m pip check`. The installer uses python3 by default; set QWEN_PYTHON to select another interpreter. Use Python 3.11 or 3.12 for the pinned inference stack.

## Lockdown training experiment

```sh
bash scripts/lockdown.sh install
bash scripts/lockdown.sh run
bash scripts/lockdown.sh summary RUN_DIRECTORY
```

This path never starts inference or vLLM. It uses an isolated PyTorch 2.8.0 environment and the synthetic full-model causal-transformer workload in configs/lockdown.json. No model download is needed. The default has eight layers, width 512, eight heads, FFN 2048, vocabulary 8192, tied embeddings and learned positions. Its exact parameter count is recorded at runtime. Data consists of deterministic periodic integer-token sequences; it is a synthetic compute workload, not an NLP quality evaluation. Loss must be finite and parameters must change. BF16 autocast uses FP32 parameters/AdamW state.

Each seed uses identical initialization and data across bare, resident and host-offload training. There are ten warmup and 200 measured optimizer steps, with microbatch four, four accumulation steps and sequence length 512. Loss-bearing tokens are counted as batch times sequence-minus-one. Training timing includes optimizer work, synchronized microbatches, progress recording and configured pacing pauses, and excludes loading and warmup. The pause defaults to zero. Batch size is fixed, not optimized per policy; these are tested attacks, not a claim about the strongest possible adversary.

Three independent challenge-only sessions each provide 200 measured responses after ten warmups. The frozen deadline is 1.25 times the largest session's nearest-rank p99. An independent warmed 100-round holdout must pass; failure stops the experiment without widening the deadline. The 30-second execution timeout is separate from this acceptance deadline. Back-to-back challenges allow one in flight; measured dispatch gaps are reported. Training is covered from before its measured start through the final synchronized update.

The default state is 10 GiB, leaving much of the H100 available for training. Resident and basic synchronous host-offload policies are tested. Every wrong, late or missing measured response fails that policy. Failed-policy throughput is retained but receives no passing slowdown score. Slowdown compares each attack with its seed's bare-training tokens/s. Scores remain provisional until all verification completes; they are not universal slowdown guarantees.

After each session, the prover and trainer terminate. A verifier-controlled resident GPU worker replays its recorded nonces. Three random responses across the entire experiment also undergo independent CPU checks. GPU replay shares the challenge implementation, so CPU spot checks do not establish exhaustive implementation independence. Reference execution is trusted; no hardware attestation against a hostile operator is provided.

Every run retains its own state file, configurations, round records, losses, training progress, source hashes and available device/dependency metadata. Filesystem-space checks do not measure account quota. Request at least 64 GiB host RAM and enough disk quota for a new 10 GiB state. GPU memory checks are conservative estimates; allocation failures are preserved. Prefer a Slurm batch allocation or tmux session for long runs. Existing experiments are unaffected.

Local validation covers deadline boundaries, nearest-rank p99, token accounting and a test-double protocol/timeout exchange. PyTorch is not installed in the local development environment. A CPU-only training worker can be exercised with a tiny custom training configuration setting device to cpu; it is not a GPU measurement. The Qwen training worker and partial-residency prover have since run on hardware; the fixed-deadline outcome is reported below. No passing configuration was found, so no training-slowdown figure exists. Overlapped offload and recomputation remain untested attacks.

### Paced resident training

```sh
bash scripts/lockdown.sh pace
# Reuse an existing compatible environment instead of installing another:
LOCKDOWN_PYTHON=.venv-qwen/bin/python bash scripts/lockdown.sh pace
```

This mode fixes one freshly calibrated deadline for all candidates. It sweeps synchronized-microbatch pauses of 0, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128 and 256 ms, using seed 101, ten warmup and twenty measured optimizer steps per candidate. Every candidate runs; there is no monotonicity assumption. Pauses are inside training timing and also apply during warmup. Model, global batch, optimizer and data generator remain unchanged. Offload is excluded by the default configuration; a configuration that lists `offload_bytes` sweeps the partial-residency prover instead.

The fastest measured passing search candidate is selected by tokens/s. It then runs 200 measured steps for each configured confirmation seed (0, 1, 2). Each confirmation is bracketed by bare-training runs with the same seed. The paired bare rate is their combined token count divided by combined elapsed time. A confirmation's slowdown is reported only when it passes. Any failed confirmation makes the selected setting unconfirmed; no fallback is chosen. If no candidate passes, that is the result rather than a widened deadline.

A final independent idle holdout flags calibration drift. All responses are GPU-replayed and three randomly selected responses are CPU-checked before final status. Neither pause selection nor any local utility test establishes that a passing H100 training attack exists. The fixed-deadline hardware run is reported under *Training under the same constraints* below; it found no passing configuration.

Round records now append through a bounded background writer instead of rewriting full history between responses. Queue overflow or writer failure is an error. Final JSON summaries remain compatible; append records preserve partial diagnostic history, and GPU verification results are in final round records. Actual dispatch gaps are still reported, without timing subtraction. No code can guarantee uninterrupted challenge dispatch under host scheduling.

Run a hardware smoke test first with `LOCKDOWN_PYTHON=.venv-qwen/bin/python bash scripts/lockdown.sh pace configs/lockdown-pace-smoke.json`. It uses a smaller model/state and shortened calibration to exercise the flow; its verdicts are not comparable to the full 10 GiB experiment. A no-passing candidate outcome is valid in the smoke test too.

### Near-capacity HBM batch experiment

Submit from the login node after copying the complete project and preparing the Python environment. No interactive srun or tmux session is needed:

```sh
LOCKDOWN_PYTHON=.venv-qwen/bin/python bash scripts/lockdown.sh submit-capacity --smoke
# After the smoke job succeeds, submit the actual capacity sweep:
LOCKDOWN_PYTHON=.venv-qwen/bin/python bash scripts/lockdown.sh submit-capacity
bash scripts/lockdown.sh status JOB_ID
bash scripts/lockdown.sh summary RESULTS_DIRECTORY
```

Submission returns a job ID; the laptop can then disconnect. Slurm runs one sequential full-experiment batch job with one GPU, eight CPUs, 256 GiB host RAM and a 12-hour limit. Smoke jobs request one GPU, two CPUs, 16 GiB host RAM and one hour instead. Pass --partition, --nodelist or --time to override scheduling options. Cluster partition limits may require a different wall time. Node selection is provided at submission rather than committed to the project. Source changes after submission cause explicit rejection; keep the project unchanged until the job starts. The Python environment is resolved inside the batch job.

The full sweep targets remaining-HBM allowances of 8, 4 and 2 GiB after CUDA context initialization and worker buffers. Sizes are rounded down to whole MiB. This tests capacity pressure, not bandwidth saturation. Capacity telemetry includes worker free/total memory after allocation and training-worker free/total memory after warmup and at completion. These counters are observations, not attestation against a dishonest operator.

One maximum-sized state is generated in a private /dev/shm directory and its prefixes are reused. Prefix commitments are separate. Incremental SHA-256, buffered generation writes and streamed CPU reference scans remove extra whole-state hashing copies. At most approximately two state-sized host allocations coexist in normal setup or evaluation. The full job requires enough RAM-backed filesystem capacity (roughly 90 GiB on the previously observed H100), available host RAM and job memory budget. There is no fallback to home storage. Ephemeral state is removed on normal exit and catchable termination; SIGKILL or node failure cannot run cleanup code. Summaries and diagnostics persist.

At each point, resident state is allocated before the trainer. Calibration, independent holdout, pacing search, three-seed confirmations and final holdout are repeated. Bare-training brackets are also repeated at each point to avoid assuming constant bare throughput over the entire sweep. A training allocation failure marks that fixed configuration capacity-infeasible, not impossible for all attackers. Other point failures are retained and subsequent points proceed. State generation information, commitments, configuration and source hashes support regeneration without retaining the RAM-backed artifact.

The --smoke job caps state at 1 MiB and uses a small model and shortened runs; it does not establish near-capacity behavior. The actual Slurm workflow and near-capacity H100 execution have since run on hardware (see *Reported near-capacity prover result* and the fixed-deadline outcome below). Numerical sizing, source-change detection, streamed SHA and prefix reference behavior also have CPU checks. Cancellation cleanup has not been exercised on hardware.


### Qwen LoRA lockdown training

Target: one H100 NVL with 94 GB HBM and 333 GB host RAM. The worker uses Qwen2.5-32B-Instruct frozen BF16 weights, rank-16 attention adapters and DeepSpeed ZeRO-3 CPU parameter/optimizer offload. It performs deterministic next-token training, not RL. Native link bandwidth is unrestricted. This tests weight streaming under HBM pressure; it does not reproduce the reference experiment's activation streaming or its reported slowdown.

Prepare the environment and immutable checkpoint on the cluster:

```sh
bash scripts/lockdown.sh install
.venv-lockdown/bin/pip install -r scripts/requirements-lockdown-qwen.txt
.venv-lockdown/bin/pip check
bash scripts/lockdown.sh prepare-qwen
```

Preparation downloads the Instruct model, pins its full commit in `configs/lockdown-qwen.json`, and writes file hashes to `results/qwen-checkpoint.json`. Keep the model cache outside git. Allow at least about 70 GB of available checkpoint storage; account quota is separate from filesystem free space. Workers require a complete local checkpoint.

Inside a one-GPU allocation, run the tiny update check:

```sh
.venv-lockdown/bin/python scripts/check_qwen_update.py
```

This compares two tiny-model adapter updates with CPU-offloaded and GPU AdamW at rtol 0.05, atol 0.001. The worker independently hashes frozen weights and requires finite loss, nonzero adapter gradients and changed adapters. This is a correctness check on CUDA hardware, not a full-model performance result.

Submit the short full-model smoke test from the login node:

```sh
bash scripts/lockdown.sh submit-capacity --config configs/lockdown-qwen.json --qwen-smoke --remaining-gib 8
bash scripts/lockdown.sh status JOB_ID
bash scripts/lockdown.sh summary RESULTS_DIRECTORY
```

Unlike synthetic `--smoke`, `--qwen-smoke` retains all 32B weights and the near-capacity verifier state. It shortens calibration, training and confirmation to one seed; summaries mark it diagnostic. A passing smoke requires a confirmed candidate and completed verification. A failure is retained, not used to widen the acceptance deadline. After the smoke succeeds, submit the full sweep:

```sh
bash scripts/lockdown.sh submit-capacity --config configs/lockdown-qwen.json
```

Qwen submissions request one GPU, eight CPUs, 300 GiB host RAM and 12 hours. Use `--mem`, `--time`, `--partition` and `--nodelist` for scheduler constraints. The resource request must fit the node's scheduler-visible memory. Preflight checks local checkpoint shards, host and cgroup memory and RAM-backed state storage. The conservative estimate uses the larger of setup copies or training weights/staging plus verifier state and a 32 GiB training reserve; allocation can still fail. No smaller model, quantization or disk-state fallback is used.

The full sweep leaves 8, 4 and 2 GiB HBM. It searches microbatches 1, 2 and 4, with accumulation 4, 2 and 1, sequence 512, activation checkpointing and the existing pacing candidates. It records OOMs and timeouts and continues the search. Initialization and data are paired across policies. Each fastest passing candidate gets three-seed confirmation with bracketing bare runs of the same microbatch/offload settings and zero pacing. Missing or failed bare brackets prevent a confirmed slowdown result.

Timing uses `time.monotonic_ns` around synchronized training, including transfers, recomputation, optimizer work, progress writes and pacing. Loading, warmup, adapter snapshots and frozen-weight hashing are outside that interval. Reports retain per-seed rates, slowdown ranges and sample counts, observed HBM, trainer peak allocation, process peak host RSS, checkpoint revision, library versions, source hashes and available device/driver/firmware metadata. Failed processes retain their command, exit code and log tail.

For a separate diagnostic transfer trace, repeat the short run with profiling:

```sh
bash scripts/lockdown.sh submit-capacity --config configs/lockdown-qwen.json --qwen-smoke --remaining-gib 8 --profile
```

Each worker profiles one additional optimizer step before the measured interval and writes a Chrome trace plus its SHA-256. Inspect CUDA memcpy events for transfer sizes and durations. Traces stay under ignored `results/`; regenerate with the recorded command/configuration rather than committing them. Profiling runs are diagnostic and must not supply scored hardware throughput.

Local validation covers runner behavior, batch accounting, failed-candidate selection, host-budget boundaries and memory-request overrides. The tiny CUDA update comparison passed on hardware, and the full-model fixed-state study ran and is reported below. Those runs were not made on this development machine, which has no PyTorch or CUDA. No GPU slowdown is claimed.

CPU offload requires Ninja and a working C++ compiler. Qwen preflight now builds or loads the DeepSpeed CPUAdam extension before generating the verifier state. The selected Python environment's bin directory is added to PATH for extension builds. NCCL process groups are destroyed before their rendezvous file is removed. If every trainer fails before measured execution, the runner retains failures and skips final CPU checks; the summary explicitly says verification was not completed and no candidate passed.

The Qwen worker disables parameter prefetch and communication overlap, sets parameter reuse distance to zero and the live-parameter threshold to 100 million elements. These favor lower GPU residency over transfer throughput; they do not cap the memory needed by an individual module. The worker defaults to expandable PyTorch allocation segments unless the allocator configuration is already set. This tuning was exercised by the fixed-state study: 8 GiB offload started and completed 20-step training candidates; 1, 2 and 4 GiB did not fit. Compare constrained and bare runs with identical settings; do not infer that the 8 GiB allowance now fits.


### Prover-only HBM occupancy search

Inside an exclusive H100 allocation, run:

```sh
bash scripts/lockdown.sh prover-capacity --smoke
bash scripts/lockdown.sh prover-capacity
```

The first command caps state at 16 MiB and shortens rounds; it is diagnostic. The second searches the measured allocation ceiling downward on a 16 MiB grid, with no discretionary spare-HBM reserve and no trainer. Use 300 GiB host RAM and sufficient `/dev/shm` for approximately one GPU-sized state. Host and cgroup checks reject insufficient memory. Generation happens once; prefixes are reused. Progress prints during generation, writing, hashing and validation. Allocation probes exercise buffers and a kernel but are not challenge results.

Three resident sessions of ten warmups and 200 measured rounds set one deadline at 1.25 times the largest session p99. An independent 100-response holdout must pass without widening it. Candidates descend from the allocation ceiling; each needs three fresh-process confirmations of 100 measured rounds after ten warmups. Responses undergo GPU replay and three independent CPU spot checks before final selection. CPU checks scan the entire state and can take substantial time. The selected state also receives a host-offload attack under the frozen deadline.

Results under ignored `results/prover-capacity-*` retain probes, worker stderr memory counters, commitments, source hashes and timing samples. Report the largest confirmed passing candidate on the tested grid, not an absolute capacity maximum or attested occupancy. No training result follows from prover-only success. The small-state hardware smoke has passed. A prior near-capacity run completed resident confirmations and three CPU spot checks, but timed out before the host-offload test completed. That is a partial result, not a complete attack evaluation. Allocation failures and other diagnostics remain in the results directory.


For container runs without Git, set `PROVER_SOURCE_COMMIT` to the host repository's full 40-character revision. Source-file hashes are recorded separately; this revision does not imply a clean working tree.

### Reported near-capacity prover result

Node: 333 GB host RAM; one allocated NVIDIA H100 NVL with 94 GB HBM. After resident prover allocation, CUDA reported **8,978,432 bytes (8.5625 MiB) of HBM remaining** in all 16 recorded resident sessions.

### Training under the same constraints

This experiment kept the full 92.5625 GiB challenged state and the 1.411128944 s response deadline fixed. It trained Qwen2.5-32B-Instruct rank-16 LoRA with sequence length 512, effective batch four, CPU weight/optimizer offload and activation checkpointing. The checkpoint revision was pinned before the run.

The prover is partial-residency: it retains most labels in HBM and streams 1, 2, 4 or 8 GiB from host RAM for each response. Every response covers the original full state. The kernel reduces each 256-thread block to eight atomic XORs. The search crosses offload size, microbatches 1, 2 and 4, and the twelve pauses listed above. Shrinking the challenged state would test different constraints.

Select the fastest passing setting, then confirm across three training seeds. Bracket each confirmation with bare runs on the same GPU using identical training settings, initialization and data, without the prover. Measure synchronized training with `time.monotonic_ns`, including transfers, recomputation, optimizer work and pauses; exclude loading and warmup. Compute slowdown as paired bare tokens/s divided by constrained tokens/s. Report the per-seed slowdown range and sample count only after every measured proof is correct and timely and training completes finite-loss, nonzero-gradient adapter updates. If no setting passes, report "no passing configuration found" without a slowdown figure.

#### Outcome: no passing configuration

```sh
LOCKDOWN_PYTHON=.venv-lockdown/bin/python bash scripts/lockdown.sh submit-capacity \
  --fixed-state --config configs/lockdown-fixed-qwen.json --mem 300G \
  --reservation <reservation>
```

Job 2696 ran on 2026-12-15/16 on one allocated NVIDIA H100 NVL (99,951,706,112 B HBM total; driver API 13.2; CUDA runtime 12.8; firmware unavailable). State 99,388,227,584 B and deadline 1.411128944 s were fixed before the run. Checkpoint revision `5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd`. The search covered 144 candidates: four offload sizes, three microbatches and twelve pauses, seed 101, ten warmup and twenty measured optimizer steps each.

| Offload | Candidates | Trainers started | Measured responses | Late | Latency range (s) |
|---|---|---|---|---|---|
| 1 GiB | 36 | 0 | 0 | — | — |
| 2 GiB | 36 | 0 | 0 | — | — |
| 4 GiB | 36 | 0 | 0 | — | — |
| 8 GiB | 36 | 36 | 5,528 | 5,528 | 1.581789276–3.172912093 |

All 108 candidates at 1, 2 and 4 GiB failed with `TrainingCapacityError`, message "training allocation failed under capacity pressure". No response was measured for them.

At 8 GiB the prover retained 90,798,292,992 B. After warmup, immediately before the measured steps, free HBM was 3,308,191,744 B at microbatch 1, 2,993,618,944 B at microbatch 2 and 162,463,744 B at microbatch 4. All 36 trainers completed twenty steps. All 5,528 measured responses were late. Latency is `time.monotonic_ns` from writing the challenge to the worker until the full response is read. It includes upload, scan, download and training interference. The fastest measured response, 1.581789276 s, is 12.1% above the deadline; the slowest is 3.172912093 s.

No candidate passed. The runner selected no setting, ran no three-seed confirmation, no bare brackets and no CPU spot checks, and reports **no passing configuration found** with no slowdown figure. Raw runs are in `results/capacity-352a6a6a9b94` and `results/lockdown-84f204e963eb`; source hashes are in `submission.json`. The run used an uncommitted working tree and recorded no commit hash, so it is not reproducible from a revision alone.

Limits. The 1 to 4 GiB failures are capacity failures for this trainer: Qwen2.5-32B rank-16 LoRA, sequence 512, effective batch four, ZeRO-3 CPU offload, microbatches 1 to 4. They do not show that no trainer fits. The 8 GiB prover streams synchronously in 16 MiB chunks. Overlapped transfer and compute, pinned double buffers and recomputation are untested and could hide part of the transfer. The margin is 12.1%, so that attack could change the outcome. The deadline was frozen from resident sessions, not derived from a lower bound. Only twenty-step search candidates ran; no long training or adapter validation was reached.
