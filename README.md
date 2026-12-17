<div align="center">

# Memory exhaustion

**Can a verifier tell that an AI accelerator's memory is full of the workload it was told about?**

[![Status: experimental](https://img.shields.io/badge/status-experimental-blue)](#status)
[![Stack: Rust + CUDA](https://img.shields.io/badge/stack-Rust%20%2B%20CUDA-blue)](#decisions)
[![Results: H100 timings](https://img.shields.io/badge/results-H100%20timings-blue)](#how-results-are-reported)
[![Licence: not chosen](https://img.shields.io/badge/licence-not%20chosen-lightgrey)](#repository)
[![AI Verification Observatory](https://img.shields.io/badge/org-AI%20Verification%20Observatory-0a3d62)](https://github.com/OpenLabAIVerification)

</div>

A proof of concept for memory exhaustion: evidence that an accelerator's memory is fully occupied by a declared workload, so none is left for an undeclared one.

The idea comes from SASH's concept note. If a verifier knows how much memory a device has, and can check that the declared state fills it, then the verifier has a bound on what else can run there. This repository is where we try to turn that sentence into a mechanism, attack it, and measure it on real hardware.

## Status

The project implements timed DRSample challenges on one H100.
See [H100 experiment](#h100-experiment) for commands and limitations.


The program completed 1 GiB and 10 GiB H100 timing experiments.
These separate the tested implementations by latency; they do not establish
a lower bound on occupied VRAM. Formal occupancy claims remain open.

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
| 2026-12-01 | Qwen2.5-32B-Instruct BF16; vLLM deterministic offline; 200 synthetic prompts | Maintainer-selected inference comparison alongside DRSample challenges. |
| 2026-11-30 | Rust + CUDA C++; one H100; timed fixed-state challenges | Maintainer-selected replacement for local CPU experiments. |
| 2026-11-23 | Rust; 1 GiB host-RAM label state; full-reference verifier | Maintainer-selected local baseline before accelerator access. |

## Repository

Maintained by [@percept-denigrate](https://github.com/percept-denigrate). The repository lives in the [AI Verification Observatory](https://github.com/OpenLabAIVerification), a neutral GitHub organisation for AI verification work shared across teams.

No licence is chosen yet. The organisation's default is Apache-2.0 for code and CC BY 4.0 for text. Coding agents read [AGENTS.md](AGENTS.md) first.

## Contributing

The most useful contributions right now are an attack on the mechanism, a reference we missed, or hardware we can run it on. [Open an issue](https://github.com/OpenLabAIVerification/poc-memory-exhaustion/issues) with any of them.

## Legacy CPU baseline

The earlier host-RAM baseline remains available for regression checks. Its
measurements are omitted here; they do not establish H100 behavior. The active
experiment uses fixed DRSample labels and timed GPU challenges below.

## DRSample implementation

Branch `fix/retention-bound` preserves the original baseline in commit b4e3433.
The replacement is incomplete. `src/pebble.rs` implements a sequential two-tier
game, independent trace replay and bounded exact shortest-path search for at
most 12 nodes. Red capacity includes a newly computed result alongside its
parents. Stores and loads copy labels; deletion is free; recomputation is allowed.
This convention is not asserted to match the published parallel-ROM reduction.
Tests check a chain optimum, impossible capacity, invalid loads and search limits.

### DRSample execution

Algorithm 1 in [the DRSample construction paper](https://eprint.iacr.org/2017/443)
uses one-based vertices: vertex 1 is a source, vertex 2
has parent 1. Later vertices have parent v-1 and v-r. Sample exponent
uniformly from 1 through floor(log2(v))+1; set g=min(v-1,2^exponent).
Sample integer r uniformly from max(ceil(g/2),2) through g, inclusive.
Internally vertices are zero based and parent edges point toward children.
This resolves the pseudocode's inconsistent edge orientation using its
GetParent definition and initial chain edge.

The sampler uses separate SHA-256 domains 40 and 41, a public 32-byte
seed, zero-based u64 little-endian node index and rejection counter.
Rejection sampling avoids modulo bias. It instantiates, rather than reproduces
information-theoretically independent randomness. Label domain 42 hashes
seed, node index and ordered parent-label concatenation. These 32-byte labels
are a specified instantiation, not the practical Argon2 round function.

```sh
cargo run --release -- dr-run 4096
cargo run --release -- dr-solve 6 3
# Explicit full-label allocation: 1 GiB plus overhead.
cargo run --release -- dr-run 33554432
```

`dr-run` computes the reference before spawning a fresh seeded worker.
The reported interval includes process launch, graph generation and evaluation,
output receipt and process exit. The reference allocation is released before
worker launch. It then compares a sequential last-use greedy evaluator against
the reference. Peak live-label bytes exclude HashMap allocation, keys, allocator
capacity and node-index metadata; they are not measured resident memory.
This greedy policy is not yet the full parallel greedy attack from the 2019 paper.
`dr-solve` uses a fixed all-zero seed and costs compute=1, transfer=10;
search stops after 100,000 expanded states and reports incomplete explicitly.

The large budgeted executor, published parallel attack and independent sampler
validation remain outstanding. No physical occupancy or bandwidth lower bound
is claimed from the CPU tools.

## H100 experiment

Rust generates a fixed DRSample state and independently checks challenge
responses. CUDA C++ scans state on one GPU. This is an experimental full-state
challenge, not a proof that every accepted response read the full state in HBM.
The program output from H100 hardware runs is recorded below. Raw run
artifacts have not yet been imported from the cluster.

```sh
cargo test
bash scripts/h100.sh run 1m
```

The configuration selects state size, worker paths, policies, deadlines and
round counts. Increase nodes to 2097152 for 64 MiB or 33554432 for 1 GiB;
update state_bytes and state/result paths accordingly. Existing result directories
are rejected to preserve records. Setup presently duplicates label buffers in
host memory; include that overhead when sizing large states.

The state commitment is SHA-256 of raw labels in node order. For every node,
hash `0x32 || commitment[32] || nonce[32] || index_u64_le || label[32]` and XOR
the resulting 32-byte digests. Indices are global across chunks. Each round sends
`round nonce_hex` and receives `round digest_hex`. READY includes state size
and commitment. The worker's supplied commitment is checked against the CPU
reference; the reference digest is checked bit for bit after receipt.

Implemented policies: full device residency using cudaMalloc; synchronous
16 MiB pageable-host offload chunks; and CPU-only response. Offload is a simple
baseline, not the strongest overlapping-transfer attack. Both GPU modes retain
an additional host state copy. Device allocation requires 2 GiB free reserve.
Allocation telemetry reports explicit buffers, not an attested residency measure.

The verifier uses monotonic dispatch-to-full-response timing with bounded reads.
Reference checking occurs afterward and leaves gaps; no continuous occupancy
claim is made. The initial 10 s deadline is exploratory. CUDA event intervals
exclude challenge upload and response download; full verifier timing includes
them. All measurements are separate from setup and reference computation.

Still outstanding: GPU recomputation, retained-fraction sweeps, pinned double
buffers and overlapping transfers, full hardware metadata,
three setup-seed orchestration and independently archived hardware validation.
Do not interpret the transfer-only S-BT expression as a DRSample bound: local
recomputation and CPU-only answering remain alternatives. No soundness theorem
for the XOR response is claimed. The new CUDA/Rust path is an initial backend,
not completion of the H100 experiment plan.

## Project commands for H100 runs

From inside the GPU allocation, after copying the updated project:

```sh
bash scripts/h100.sh run 1g
```

This builds release Rust and CUDA workers, inspects the GPU, generates a fresh
1 GiB state file and runs resident, offload and CPU-only policies. It prints
results as rounds complete and a summary automatically. The profile uses three
warmups and ten measured rounds per policy, with a 120,000 ms exploratory
deadline. CPU reference checks run between rounds, outside response timing.
These checks can make the complete experiment take several minutes.

Use `run 1m` or `run 64m` for smaller states. The corresponding profiles live
in configs/h100-1m.json, configs/h100-64m.json and configs/h100-1g.json.
The 1 GiB state setup temporarily holds several copies in host RAM; worker
and reference copies also require host RAM. Leave several GiB of host headroom.

Every invocation creates a unique directory under results and refuses to
replace prior records. Reprint its summary with:

```sh
bash scripts/h100.sh summary results/h100-1g-RUN_ID
```

The actual directory is printed at startup and completion. Summaries exclude
warmups, report sample counts and latency ranges, and mark partial runs as
incomplete. Setup and worker failures retain outputs and return nonzero status.
Partial round records remain available. A loose exploratory deadline is not a
residency guarantee; stronger offload and recomputation remain outstanding.

CUDA is taken from PATH or /usr/local/cuda/bin/nvcc. Rust, Python 3.11 or newer,
and an available H100 are required. Commands resolve project paths from the
script location; summary paths are relative to the project root or absolute.
Validate runner changes with `python3 scripts/test_h100_project.py`.

## Reported H100 results: 1 GiB state

The program produced this summary for the 1 GiB H100 run. The state held
1,073,741,824 bytes of DRSample labels. Each policy completed ten measured
rounds; warmup rounds are excluded. The exploratory deadline was 120,000 ms.

| Policy | Measured rounds | Response-time range (ms) | Correct | Accepted |
|---|---:|---:|---:|---:|
| GPU-resident | 10 | 13.533–14.109 | 10/10 | 10/10 |
| Host offload | 10 | 206.108–212.771 | 10/10 | 10/10 |
| CPU-only | 10 | 16296.584–16614.212 | 10/10 | 10/10 |

The runner measures monotonic time from challenge dispatch through the complete
response. Setup and CPU reference checks are outside that interval. Resident
holds all labels in HBM; offload holds labels in host RAM and uses a 16 MiB
device staging buffer; CPU-only computes from host RAM without GPU execution.
The separate verifier retains a host reference. These are policy allocations,
not measured or attested memory-residency totals.

These runs show latency separation between the tested implementations.
They do not establish a resident-byte lower bound. The deadline permits all
three policies to finish. Optimized offload, partial residency and recomputation
remain untested; the summary does not establish behavior across setup seeds.

Provenance is incomplete: raw round records, setup seed, exact device variant,
driver, firmware and CUDA versions, measured commit and source hashes have not
been imported from the cluster. The table preserves the program output
precision. The experiment has not been independently reproduced.

Expected reproduction workflow (the original exact invocation is unverified):

```sh
bash scripts/h100.sh run 1g
```

The workflow regenerates an experiment, not identical timings or nonces.

## Reported H100 results: 10 GiB state

```sh
bash scripts/h100.sh run 10g
```

The 10g profile uses 10,737,418,240 bytes (335,544,320 labels), three warmups
and ten measured rounds for each of the existing three policies. The exploratory
response deadline is 600,000 ms; setup and reference timeouts are 1,800 s.
The completed run is reported below. It requires 10 GiB for the resident
GPU label allocation plus the existing 2 GiB reserve and small buffers.
Request 64 GiB of host RAM for the allocation and more than 10 GiB free disk
space for state and records. Setup and reference hashing make temporary copies.
Each invocation retains its own 10 GiB state file in its unique results folder.

CPU reference checking runs after every GPU response as well as every CPU-only
response. Linear extrapolation from the reported 1 GiB measurements suggests
roughly two to three hours for the full workflow; this is an estimate, not a
hardware timing result. Request an allocation long enough for setup and all
rounds. Partial records remain available if the scheduler ends the job.

The program produced the following summary for the completed 10 GiB H100 run. The state
contained 10,737,418,240 bytes of labels. There were ten measured rounds per
policy, excluding warmups, with a 600,000 ms exploratory deadline.

| Policy | Measured rounds | Response-time range (ms) | Correct | Accepted |
|---|---:|---:|---:|---:|
| GPU-resident | 10 | 131.440–132.155 | 10/10 | 10/10 |
| Host offload | 10 | 1931.007–2159.950 | 10/10 | 10/10 |
| CPU-only | 10 | 163692.423–164732.932 | 10/10 | 10/10 |

Timing uses the verifier's monotonic clock, from dispatch through the full
response; setup and reference checks are excluded. Reference checks leave gaps
between challenges. These ranges show separation for the tested implementations,
not a VRAM residency bound or behavior across independent setup seeds. The
exploratory deadline accepts all three policies. No actual per-process GPU
memory telemetry was included in the program summary.

The completed run's raw rounds, device inspection, software and firmware
versions, commit, source hashes and setup seed have not been imported. The
experiment targets one H100; do not infer the completed run's exact device
variant or software versions from earlier allocations. The workflow command
above is known, but its exact invocation and build are not independently
verified here.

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

The corpus contains 200 synthetic prompts, 40 per category: arithmetic,
reasoning, code, summarization and extraction. No personal data is used.
Each response has a 128-token cap and may stop early. Prompts are rendered
with the checkpoint's chat template and rejected above 1,024 input tokens.
Outputs are compared as token IDs, lengths and stop reasons; no float-tensor
bit-exactness claim is made.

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

Model loading, warmup, DRSample setup and reference checks are outside the
monotonic generation interval. Model revision, dependency versions, corpus and
input-token hashes, device inspection, output tokens and diagnostics are saved
per run. State weights and KV are not covered by the DRSample challenge: the
state is independent filler. This experiment measures inference interference
and output preservation, not inference authenticity or hidden-training slowdown.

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

The inference checkpoint is selected by `model` in configs/qwen.json. The
current default is Qwen/Qwen2.5-7B-Instruct to reduce download storage; 32B
remains selectable. Prepare downloads the configured checkpoint and stores
separate revision manifests for each model. Both comparison modes use the same
snapshot. Changing the model changes the benchmark; do not compare throughput
as if runs used identical workloads. A partial 32B cache is not deleted by this
change and may still exhaust the storage quota. Model size changes weight
storage, not the fixed vLLM 0.80 GPU-memory utilization setting.

The inference environment pins Transformers 4.55.2 alongside vLLM 0.10.1.
Newer Transformers versions can remove tokenizer attributes expected by this
vLLM release. After updating the project, repair an existing environment with
`.venv-qwen/bin/python -m pip install -r scripts/requirements-qwen.txt` and
check dependency consistency with `.venv-qwen/bin/python -m pip check`.
The installer uses python3 by default; set QWEN_PYTHON to select another
interpreter. Use Python 3.11 or 3.12 for the pinned inference stack.
