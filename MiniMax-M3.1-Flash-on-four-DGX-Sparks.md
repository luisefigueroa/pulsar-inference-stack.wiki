# MiniMax M3.1 Flash on four DGX Sparks

One serving recipe for MiniMax's MiniMax-M3.1-Flash, a mixture-of-experts model with 128 routed experts (4 active for each token) and sparse attention, from its official checkpoint. It runs on four DGX Spark GB10 nodes with tensor parallelism 4 over a switchless RoCE v2 ring, with the model's DSpark draft for speculative decoding and the full 1,048,576-token context. The image is the official vLLM MiniMax-M3.1-Flash image with one upstream file replaced, the reasoning parser. The recipe passed 4 of the 5 baseline-v2 criteria on November 16, 2026; its soak was stopped by a host-memory guard, so the run is incomplete. It answered correctly at every context length from 8K to 1,037,796 tokens, and four 262K-token sessions at the same time. The recipe is proposed for the Pulsar catalog.

## Publication status

[Stack PR #122](https://github.com/luisefigueroa/pulsar-inference-stack/pull/122) proposes the recipe, spec `949f8d18…`, with its incomplete baseline-v2 run, as catalog state `candidate`. [Stack PR #123](https://github.com/luisefigueroa/pulsar-inference-stack/pull/123) adds the image's provenance and credits. The image is `ghcr.io/luisefigueroa/minimax-m31-flash-vllm-tp4` at manifest `268b14f1…`. Passing or failing baseline-v2 is an evaluation result, not a catalog classification.

## At a glance

| Item | Four-Spark recipe (TP4) |
|---|---|
| Model | `MiniMaxAI/MiniMax-M3.1-Flash`, revision `ce7f4df8`; 128 routed experts, 4 active; sparse attention; checkpoint about 252 GB with the DSpark draft |
| Hardware | 4 × NVIDIA DGX Spark GB10, cabled as a ring over RoCE v2 (no switch) |
| Parallelism | Tensor parallelism 4; pipeline parallelism 1; NCCL ring algorithm |
| Configured context | 1,048,576 tokens, including prompt and output |
| Configured concurrency | Up to 8 sequences (`--max-num-seqs 8`) |
| KV cache | fp8, a fixed 25 GiB pool (`--kv-cache-memory-bytes 26843545600`), about 1.1M tokens shared by all sessions |
| Batch iteration | 2,048 tokens, chunked prefill |
| Input | Text only (`--language-model-only`) |
| Chat defaults | Thinking on; `minimax_m3` reasoning and tool-call parsers; automatic tool choice |
| Speculative decoding | DSpark draft from the model repository, 3 tokens |
| Runtime | Official vLLM MiniMax-M3.1-Flash arm64 image plus the upstream reasoning parser; Marlin MoE; CUDA graphs; FlashInfer autotune off |
| Measurement status | Baseline-v2 incomplete (4 of 5 pass); context ladder to 1,037,796 tokens; four concurrent 262K sessions; single-session speed probe |

Model capabilities: [upstream model card](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/blob/ce7f4df87d2e05262f5775f373dac4772f134041/README.md). Serving settings: the pinned spec listed under [Exact recipe identity](#exact-recipe-identity).

## Objectives and tradeoffs

The objective is a chat and tool service at the model's full 1M-token context on DGX Spark, with acceptable speed for one long session while other sessions use the service.

Each of the four nodes holds about 59 GiB of model memory. On a four-node ring, Pulsar starts a recipe of three or more nodes only on the whole ring, so the recipe uses all four nodes. Over a ring without a switch, NCCL must use its ring algorithm (`NCCL_ALGO=Ring`).

The KV pool is fixed at 25 GiB, which holds one 1M-token session or several shorter ones. Four 1M-token sessions do not fit in the memory of the four nodes. The batch iteration is 2,048 tokens, not 8,192: with the larger step, a session that answers almost stops while the service reads another session's long prompt. With 2,048, it keeps about 3.5 tokens per second, and prefill was not slower in our tests.

On DGX Spark, the GPU shares one pool of unified memory with the host. The recipe limits first-start kernel compilation with `MAX_JOBS=2` and `FLASHINFER_NVCC_THREADS=1`, and turns FlashInfer autotune off.

The image's own reasoning parser sent the reasoning of a streamed response as content. The recipe's image replaces that one file with the upstream file from [vLLM #64111](https://github.com/vllm-project/vllm/pull/64111); no other file changes.

See [vLLM argument definitions](https://docs.vllm.ai/en/latest/cli/serve/) for context, sequence and cache semantics.

## Measured results

All results below apply to the exact spec listed under [Exact recipe identity](#exact-recipe-identity). They were measured from November 14 to 16, 2026, against the running service, with no other client. They do not constitute a sustained production-stability claim.

### Baseline-v2 suite

Pulsar's baseline-v2 suite has five graded criteria: snapshot-manifest identity (zero unmatched files), a serving-integration smoke (health, warmup and a completion), a GSM8K subset (100 questions from the pinned dataset, greedy, reasoning on, accuracy at least 0.5), a performance snapshot (all required concurrency levels complete) and a one-hour soak at concurrency 8 with zero request errors. Greedy repeatability is a retained diagnostic, not a graded criterion.

| Criterion | Four-Spark recipe (run `904d127f…`) |
|---|---|
| Snapshot-manifest identity | pass |
| Serving-integration smoke | pass |
| GSM8K subset, 100 questions, temperature 0, reasoning on, 4,096 completion tokens | **93/100**, 0 request errors |
| Performance snapshot | pass (table below) |
| Soak, concurrency 8, at least 3,600 s | **incomplete**: stopped after about one minute by the host-memory guard (below) |
| Retained diagnostic: greedy repeatability, 30 captures | divergent: 26/30 identical |

The GSM8K questions are the first 100 of the test split in SHA-256 order from [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866), revision `740312add88f781978c0658806c59bc2815b9866`, graded by the final number.

**Why the soak is incomplete.** The operator ran the suite with a guard that stops it when any node has less than 15 GiB of available host memory. When the soak started 8 concurrent requests, the first node fell to 11.42 GiB and stayed under 15 GiB for about 2.5 minutes. The memory of its serving container stayed at 10.2 to 13.2 GiB; on GB10, GPU allocations are not charged to the container, so engine allocations at a batch of 8 are the probable cause, but this was not isolated. No swap was used, the other three nodes stayed above 19 GiB, and the service stayed healthy, with every rank unchanged. No request failed.

Performance snapshot, 512 input tokens and 256 output tokens per request, median values:

| Concurrency | Requests | TTFT (s) | Decode (tokens/s) | Aggregate (tokens/s) |
|---:|---:|---:|---:|---:|
| 1 | 4 | 0.43 | 39.4 | 37.4 |
| 2 | 4 | 0.45 | 29.6 | 52.6 |
| 4 | 8 | 0.58 | 27.3 | 91.8 |
| 8 | 16 | 0.83 | 20.3 | 147.9 |

Decode speed is the per-request median over the generated tokens; aggregate is the total generated tokens divided by the level's wall time. These are single short campaigns, not confidence intervals.

The snapshot's prompts are synthetic: each asks the model to repeat a word sequence, at temperature 0. How many drafted tokens DSpark accepts depends on the text, and acceptance was not measured on this workload, so these figures do not give the speed on ordinary text. For one session on prompts made from technical documentation, see [Single-session speed](#single-session-speed): 29.5 to 39.1 tokens per second.

### Long context

A context ladder sent one request at each length, each prompt with 20 planted values and 3 hidden sentences to recall, thinking off. Every rung passed: all 20 values and 3 sentences were returned, and the server counted the planned prompt length.

| Prompt length (tokens) | Time to first token (s) | Decode (tokens/s) |
|---:|---:|---:|
| 8,192 | 4.4 | 43.6 |
| 16,384 | 8.3 | 41.6 |
| 32,768 | 16.9 | 40.3 |
| 65,536 | 34.6 | 40.0 |
| 131,072 | 72.6 | 37.4 |
| 262,144 | 150.0 | 36.9 |
| 524,288 | 329.6 | 33.6 |
| 1,037,796 | 764.1 | 28.5 |

At the longest rung the prompt was read at about 1,358 tokens per second (12.7 minutes), and the KV pool was 94 % used. This ladder is a Workbench long-context diagnostic, not a named benchmark such as RULER.

### Concurrent long sessions

Four requests of about 262,000 tokens each (1,048,382 tokens together) were sent at the same time. All four returned every planted value and hidden sentence, in 602 seconds together. The service reads one prompt at a time: the first tokens arrived after 148, 298, 447 and 596 seconds. While a prompt was read, a session that already answered decoded at about 3.5 tokens per second; the last session decoded at 37.6 tokens per second.

### Single-session speed

A custom probe in the shape of Artificial Analysis' speed tests sent one request at a time, with thinking on and temperature 0, on prompts made from technical documentation. It is not the Artificial Analysis benchmark, and its figures are not theirs. Speeds count reasoning and answer tokens with the `o200k_base` tokenizer.

| Workload | Output speed (tokens/s) | Time to first token, cold |
|---|---|---|
| 1K prose | 29.5 to 31.3 | 0.8 s |
| 1K code | 31.0 to 36.5 | 0.8 s |
| 1K structured output | 37.0 to 39.1 | 0.8 s |
| 10K summary | 35.0 to 38.9 | 5.3 s |
| 100K summary | 31.5 to 35.1 | 53.5 s |

Two sessions were run, with output limits of 6,000 and 16,000 tokens. Many answers reached the limit, so few requests have the full shape of the Artificial Analysis method. The cold times come from the first session; the second sent the same prompts and was served partly from the prefix cache.

### API behaviour

With thinking on, a streamed response returns the reasoning separately from the answer. This depends on the replaced parser file in the recipe's image; the base image sends the reasoning as content. Reasoning and the answer share the request's `max_tokens` budget, so a small cap can end the response before the answer. Tool calls were not measured on this page.

### Known differences and limits

- **Host memory on the first node:** at 8 concurrent requests the first node's available memory fell under 15 GiB (minimum 11.42 GiB). Keep other work off that node, or use fewer concurrent sequences, until the cause is known.
- **Repeatability:** greedy outputs differed in 4 of 30 captures. DSpark speculation is a plausible contributor; it was not isolated.
- **Prefill between sessions:** the service reads one long prompt at a time, and other sessions slow to about 3.5 tokens per second while it does.
- **Capacity:** the 25 GiB KV pool holds about 1.1M tokens for all sessions together.
- **Ring:** the recipe needs all four nodes of the ring and a Pulsar Stack with ring support.

### Operating headroom

| Measure | Four-Spark recipe |
|---|---|
| Model memory per node (engine log) | 59.06 GiB |
| Start to ready (`./pulsar start` call to return) | about 6.7 minutes |
| Available host memory during the baseline run, lowest | first node 11.42 GiB; others 19.47 to 24.24 GiB |
| Swap | 0 on all nodes |

### Remaining coverage

| Area | Current coverage |
|---|---|
| Stability | No complete soak; the one-hour soak at concurrency 8 stopped at the memory guard |
| Accuracy | GSM8K subset only; no long-context, coding or agentic benchmark on this recipe |
| Performance | Baseline snapshot at concurrency 1 to 8 and a single-session probe; no sustained-throughput or tail-latency result |
| Long context | Ladder to 1,037,796 tokens with one request; four concurrent 262K requests |
| Speculation | DSpark with 3 tokens only; acceptance not measured on these workloads |
| Tools | Parser configured; tool calls not measured |

Check for subsequently published catalog results:

```sh
./pulsar models results 949f8d185c94b3ba15a78ad9e6151a22d9b8b70ef20d036c5f18ef38cd9a1d8f
```

## Serve with Pulsar

Start from the public Stack checkout with the [installation prerequisites](https://github.com/luisefigueroa/pulsar-inference-stack/blob/fe7d4862ad562198be0befcb8d29316a73c2e54c/docs/OPERATIONS.md#installation-prerequisites) installed, and run each operation separately.

### 1. Confirm topology and select the recipe

```sh
SPEC=949f8d185c94b3ba15a78ad9e6151a22d9b8b70ef20d036c5f18ef38cd9a1d8f
./pulsar topology setup
./pulsar topology show
./pulsar models show "$SPEC"
```

The recipe needs four confirmed DGX Spark nodes cabled as a RoCE v2 ring, and uses all four.

### 2. Obtain and prepare model files

Replace `NODE` with a confirmed hostname for the model's source copy:

```sh
./pulsar model acquire "$SPEC" --snapshot target --node NODE --yes
./pulsar model prepare "$SPEC" --yes
```

The checkpoint, with the DSpark draft, is about 252 GB.

### 3. Check and stage the image

```sh
./pulsar image check "$SPEC"
./pulsar image stage "$SPEC" --pull --plan
./pulsar image stage "$SPEC" --pull --yes
```

### 4. Start and use the service

```sh
./pulsar start "$SPEC" --dry-run
./pulsar start "$SPEC"
./pulsar status "$SPEC"
```

Use the API URL and served model name reported by Pulsar. To require an API key, follow Pulsar's [start guidance](https://github.com/luisefigueroa/pulsar-inference-stack/blob/fe7d4862ad562198be0befcb8d29316a73c2e54c/docs/OPERATIONS.md#check-prerequisites-and-start) before starting.

When finished:

```sh
./pulsar stop "$SPEC"
```

## Exact recipe identity

- Spec: `949f8d185c94b3ba15a78ad9e6151a22d9b8b70ef20d036c5f18ef38cd9a1d8f`
- Model revision: `ce7f4df87d2e05262f5775f373dac4772f134041`
- Image: `ghcr.io/luisefigueroa/minimax-m31-flash-vllm-tp4@sha256:268b14f1473ed4ec040dd0e9247018014f8507d540920da2f8c75d30c89a9950` (arm64); base `vllm/vllm-openai@sha256:5d76347628973fb80519a919a2f2740b6645b62cba3fe2bd87b25f111bd0e948`
- Baseline-v2 run: `904d127f10644eb8a09416666dc5aee5` (incomplete)
- NCCL settings: `NCCL_ALGO=Ring`, `NCCL_NET=IB`, `NCCL_IB_DISABLE=0`, `NCCL_IB_MERGE_NICS=0`, `NCCL_IB_QPS_PER_CONNECTION=4`, `NCCL_IB_SUBNET_AWARE_ROUTING=1`, `NCCL_IB_SUBNET_PREFIX_LEN=24`, `NCCL_NET_PLUGIN=none`, `NCCL_DEBUG=WARN`

Catalog: proposed by [Stack PR #122](https://github.com/luisefigueroa/pulsar-inference-stack/pull/122). Measurements were taken by Pulsar Stack's baseline-v2 observer through its public CLI and by the Workbench's baseline-v2 producer and diagnostics.

Execution overrides produce a different recipe identity. Measurements apply only to the recipe and workload they record.
