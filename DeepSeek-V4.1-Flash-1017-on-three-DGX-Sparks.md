# DeepSeek-V4.1-Flash-1017 on three DGX Sparks

A long-context, text-only serving recipe for coding, chat and tool-using applications. It runs DeepSeek's DeepSeek-V4.1-Flash-1017 through vLLM across three DGX Spark GB10 systems with DSpark speculative decoding. On greedy requests with synthetic prompts, it decodes about three to four times faster on a single stream than a measured variant of the same recipe without speculation. The recorded gain on other workloads is smaller, about 1.5 to 2 times (see [Baseline-v2 suite](#baseline-v2-suite)), and no decode speed was measured on sampled or natural text. The recipe passed Pulsar's baseline-v2 suite on October 19, 2026. A second DSpark recipe serves the model's native 1,048,576-token context with the same image and also passed baseline-v2 that day. Both recipes are in the Pulsar catalog.

## Publication status

Both DSpark recipes are in the Pulsar catalog, each with its baseline-v2 evidence. [Stack PR #63](https://github.com/luisefigueroa/pulsar-inference-stack/pull/63) added the 500K recipe, spec `154ea172…`, on October 19, 2026. [Stack PR #66](https://github.com/luisefigueroa/pulsar-inference-stack/pull/66) added the 1M-context recipe, spec `e5957c46…`, alongside it the same day. Both have catalog state `candidate` and share one image, published at `ghcr.io/luisefigueroa/deepseek-v41-flash-vllm-tp3`. The comparison recipe without speculation is measured here for reference and is not in the catalog. Passing baseline-v2 is an evaluation result, not a catalog classification.

## At a glance

| Item | 500K recipe (DSpark) | 1M-context recipe (DSpark) | Comparison recipe (no speculation) |
|---|---|---|---|
| Model | `deepseek-ai/DeepSeek-V4.1-Flash-1017`, revision `1bae0e10`; sparse MoE with Engram memory tables | same | same |
| Hardware | 3 × NVIDIA DGX Spark GB10, connected over RoCE v2 | same | same |
| Parallelism | Tensor parallelism 3; pipeline parallelism 1 | same | same |
| Configured context | 500,000 tokens, including prompt and generated output | **1,048,576 tokens** | 500,000 tokens |
| Model's native context | 1,048,576 tokens | same | same |
| Configured concurrency | `--max-num-seqs 1`; one request decodes at a time, others queue | same | same |
| KV-cache budget | 1.75 GiB per GPU, DeepSeek `fp8_ds_mla` format; 1.14 × one 500K request | **3,380 MiB per GPU**; 1.04 × one 1,048,576-token request | 2 GiB per GPU; 1.31 × one 500K request |
| Batch iteration | 256 tokens (vLLM clamps scheduled tokens to this under speculation) | same | 256 tokens |
| Engram tables | Disk-backed: two 31.5 GiB tables per rank stay on NVMe and are staged per step | same | same |
| Input mode | Text only (`--language-model-only`) | same | same |
| Chat defaults | Thinking on at reasoning effort 75; `deepseek_v41` reasoning and tool-call parsers; automatic tool choice | same | same |
| Sampling defaults | Temperature `1.0`, top-p `1.0` | same | same |
| Speculative decoding | DSpark (the checkpoint's bundled draft stages), 5 speculative tokens, probabilistic drafting, standard rejection sampling, adaptive verification off | same | None |
| Runtime | vLLM, eager execution, prefix caching off, FlashInfer sampler off; five Python-only overlay layers | same image | vLLM, same settings, base image only |
| Measurement status | Baseline-v2 pass plus long-context probes and acceptance below | Baseline-v2 pass plus a 1M-token probe and an eight-rung context ladder below | Baseline-v2 pass plus long-context probes below |

Model capabilities: [upstream model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/README.md). Serving settings: the pinned specs listed under [Exact recipe identity](#exact-recipe-identity).

## Objectives and tradeoffs

The objective is useful 500K-token serving on three Sparks with operating headroom on the first node, which also hosts the model's source copy. The 500,000-token cap leaves margin below the model's native limit.

The 1M-context recipe changes only two settings: the context limit, raised to the native 1,048,576 tokens, and the KV pool, raised to 3,380 MiB per GPU. The pool is sized to admit one full-length request with about 3 % to spare. It spends that headroom: the first node idles about 2.6 GiB lower than under the 500K recipe. Use it only when a request needs more than 500,000 tokens.

The recipe fixes a small explicit **KV-cache budget per GPU** instead of letting vLLM profile one, serves **one sequence at a time**, limits each batch iteration to **256 tokens**, disables prefix caching, runs in eager mode and keeps the two Engram tables on disk. These settings trade throughput for memory headroom: the loaded model takes 97.3 GiB of each node's 128 GiB of unified memory, 2.7 GiB of it the DSpark draft, and the first node also carries the host-side processes.

The one-sequence setting means aggregate throughput does not rise with concurrency; concurrent requests queue. Speculative decoding therefore shows its gain as a shorter time per request and shorter queues, not as more aggregate tokens per second. Verification is lossless by construction: the greedy outputs on the long-context probes below were identical, token for token, to the comparison recipe's, and the acceptance counters are the evidence that the draft is correct.

The recipe gives up 0.25 GiB of KV budget per GPU, relative to the comparison recipe, to the draft model's weights and activations. Its 1.75 GiB pool still admits one full 500K request (87 % KV use measured at 498,885 prompt tokens).

See [vLLM argument definitions](https://docs.vllm.ai/en/latest/cli/serve/) for context, sequence and KV-cache semantics, and the [DSpark paper](https://arxiv.org/abs/2607.05147) for the drafting method.

## Measured results

All results below apply to the exact specs listed under [Exact recipe identity](#exact-recipe-identity), measured on October 18 and 19, 2026 (the context ladder on October 29) against the running three-node service, with every rank observed before and after each run. They do not constitute catalog qualification or a sustained production-stability claim.

### Baseline-v2 suite

Pulsar's baseline-v2 suite has five graded criteria: snapshot-manifest identity (zero unmatched files), a serving-integration smoke (health, warmup and a completion), a GSM8K subset (100 questions from the pinned dataset, greedy, reasoning on, accuracy at least 0.5), a performance snapshot (all required concurrency levels complete) and a one-hour soak at concurrency 8 with zero request errors. Greedy repeatability is a retained diagnostic, not a graded criterion.

| Criterion | 500K recipe (run `db638d70…`) | 1M-context recipe (run `b380677c…`) | Comparison recipe (run `66162be4…`) |
|---|---|---|---|
| Snapshot-manifest identity | pass | pass | pass |
| Serving-integration smoke | pass | pass | pass |
| GSM8K subset, 100 questions, temperature 0, reasoning on, 4,096 completion tokens | **95/100**, 0 request errors | **96/100**, 0 request errors | **97/100**, 0 request errors |
| Performance snapshot | pass (table below) | pass (table below) | pass (table below) |
| Soak, concurrency 8, at least 3,600 s | **266 requests, 0 errors** in 3,605 s | **263 requests, 0 errors** in 3,605 s | **182 requests, 0 errors** in 3,605 s |
| Retained diagnostic: greedy repeatability, 30 captures | 30/30 identical | 30/30 identical | 30/30 identical |

The GSM8K questions are the first 100 of the test split in SHA-256 order from [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866), revision `740312add88f781978c0658806c59bc2815b9866`, graded by the final number. Both recipes missed the same three questions. The 500K recipe also missed two others: an earlier spec with the identical engine and the same rendered prompts missed only one of them, so these differences are run-to-run variation in long greedy reasoning traces rather than an accuracy change. The 1M-context recipe missed the same three plus one of those two.

Performance snapshot, 512 input tokens and 256 output tokens per request, median values:

| Concurrency | Requests | DSpark TTFT (s) | DSpark decode (tokens/s) | DSpark aggregate (tokens/s) | Comparison TTFT (s) | Comparison decode (tokens/s) | Comparison aggregate (tokens/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 0.96 | 60.5 | 49.6 | 0.87 | 15.0 | 14.4 |
| 2 | 4 | 6.06 | 61.5 | 50.2 | 18.55 | 15.1 | 14.4 |
| 4 | 8 | 16.15 | 61.3 | 50.2 | 53.66 | 15.2 | 14.5 |
| 8 | 16 | 36.63 | 61.3 | 49.9 | 124.57 | 15.0 | 14.4 |

The 1M-context recipe on the same workload:

| Concurrency | Requests | TTFT (s) | Decode (tokens/s) | Aggregate (tokens/s) |
|---:|---:|---:|---:|---:|
| 1 | 4 | 1.00 | 59.6 | 48.5 |
| 2 | 4 | 6.29 | 59.0 | 47.9 |
| 4 | 8 | 16.95 | 58.3 | 47.7 |
| 8 | 16 | 38.30 | 58.4 | 47.9 |

Its per-request decode is 1.5 to 5 % below the 500K recipe's in this one run, which does not separate the cause.

TTFT at concurrency above one is dominated by queueing, because one sequence decodes at a time. Decode speed is the per-request median over the generated tokens; aggregate is the total generated tokens divided by the level's wall time.

The snapshot's prompts are synthetic: each asks the model to repeat a word sequence, at temperature 0. How many drafted tokens DSpark accepts depends on the text, so the DSpark figures in both tables do not give the speed on ordinary text. Acceptance was not recorded for this workload. It was 3.47 tokens per step on sampled requests and 5.32 to 5.58 on the greedy probes (see [DSpark acceptance](#dspark-acceptance)). No decode speed was measured on sampled or natural text.

Two baseline criteria compare the recipes on other workloads, by wall time and not by decode speed. The GSM8K subset, greedy natural-language reasoning, took 848 s on the 500K recipe and 1,679 s on the comparison recipe. The soak sends sampled requests at temperature 0.7 with random-word prompts of 64 to 4,096 words, and the 500K recipe completed 266 requests against 182 in the same hour. Both figures include prefill.

### Long-context probes

Private diagnostics outside the graded suite, single stream, greedy, thinking off. Each prompt is synthetic filler with 20 key–value pairs and three needles (start, middle and end); the control rungs also compare decode-time logprobs with prefill-time logprobs at several split points.

| Probe | 500K recipe (DSpark) | Comparison recipe |
|---|---|---|
| 8K control, 7,966 prompt tokens | 20/20 keys, 3/3 needles; TTFT 17.0 s; decode 37.7 tokens/s; inter-token median 21.6 ms | 20/20, 3/3; TTFT 16.3 s; decode 13.3 tokens/s; inter-token median 68.7 ms |
| 64K control, 63,916 prompt tokens | 20/20, 3/3; TTFT 121.1 s; decode 52.7 tokens/s; inter-token median 17.2 ms; KV peak 12 % | not run |
| 499K long, 498,885 prompt tokens | 20/20, 3/3; **TTFT 1,085.9 s**; decode 53.5 tokens/s; inter-token median 17.8 ms; KV peak 86.7 % | 20/20, 3/3; **TTFT 1,022.5 s**; decode 15.2 tokens/s; inter-token median 67.3 ms; KV peak 75.9 % |
| Decode-versus-prefill logprob agreement | 12 splits at 8K and 4 at 64K, maximum delta 3.2e-6, no argmax mismatch | 12 splits at 8K, maximum delta 2.4e-6, no argmax mismatch |
| Greedy output on the same prompts | the same 212 tokens as the comparison recipe, token for token, at 8K and at 499K | 212 tokens at 8K and at 499K |

Prefill runs at about 460 to 530 prompt tokens per second in both recipes; the DSpark recipe's time to first token is about 6 % longer at 499K because the draft model also prefills. No request was preempted in any probe.

The 1M-context recipe, same probe design:

| Probe | 1M-context recipe (DSpark) |
|---|---|
| 8K control, 7,966 prompt tokens | 20/20 keys, 3/3 needles; TTFT 16.7 s; decode 37.5 tokens/s; output identical, token for token, to the 500K recipe's |
| 1M long, 1,046,914 prompt tokens | 20/20, 3/3; **TTFT 2,497 s (41.6 minutes)**; decode 54.3 tokens/s; inter-token median 19.2 ms; KV peak 96.1 %; no preemption |

Prefill slows to about 419 prompt tokens per second at 1M, because the sparse indexer scores each query against a compressed history that grows with the context. Decode speed does not change with context length.

On October 29, 2026, an eight-rung context ladder measured the 1M-context recipe with one request per rung: the target size doubles from 8,192 tokens, and the last rung, 1,037,834, sits just below the configured limit. It uses the same prompt design, greedy with thinking off and at most 256 output tokens, and is likewise a private diagnostic outside the graded suite. Pulsar's status check reported the service running, healthy and verified before the first rung and after every rung.

| Rung (prompt tokens) | TTFT (s) | Prefill (prompt tokens/s) | Decode (tokens/s) | Inter-token median (ms) | KV peak |
|---:|---:|---:|---:|---:|---:|
| 8,088 | 18.6 | 435 | 61.6 | 17.4 | 1.3 % |
| 16,323 | 30.3 | 539 | 51.5 | 17.7 | 2.1 % |
| 32,700 | 60.8 | 538 | 54.2 | 17.3 | 3.6 % |
| 65,501 | 121.2 | 541 | 52.1 | 17.7 | 6.6 % |
| 130,992 | 250.5 | 523 | 61.2 | 17.4 | 12.5 % |
| 262,132 | 518.5 | 506 | 61.4 | 17.9 | 24.6 % |
| 524,245 | 1,098.6 | 477 | 53.6 | 18.2 | 48.6 % |
| 1,037,813 | **2,408.9 (40.1 minutes)** | 431 | 57.0 | 19.0 | 95.5 % |

Every rung retrieved all 20 keys in order and all three needles, stopped on its own after 211 tokens, and had no preemption. At the first rung, 12 decode-versus-prefill logprob comparisons had a maximum delta of 4.1e-6 and no argmax mismatch. Prefill held near 540 prompt tokens per second from 16K to 64K and then slowed with the context, to 431 at the last rung, in line with the 1M probe above; from 16K on, each doubling took 2.0 to 2.2 times as long. Decode stayed between 51 and 62 tokens per second with no trend in context length, and the last rung's KV peak is close to the 1M probe's 96.1 %.

### DSpark acceptance

With five speculative tokens, each verification step accepts between one and six tokens. Counters from the service's metrics endpoint, bracketed per phase:

| Phase | Verification steps | Draft tokens accepted | Mean accepted length (tokens per step) | Acceptance by draft position 1–5 |
|---|---:|---:|---:|---|
| 8K control (greedy, retrieval-heavy) | 41 | 177 / 205 | 5.32 | 100 / 93 / 88 / 83 / 68 % |
| 64K control (greedy) | 38 | 174 / 190 | 5.58 | 100 / 100 / 95 / 87 / 76 % |
| 499K long (greedy) | 39 | 173 / 195 | 5.44 | 100 / 100 / 92 / 79 / 72 % |
| 1M long (greedy, 1M-context recipe) | 39 | 173 / 195 | 5.44 | 100 / 97 / 90 / 82 / 74 % |
| API behaviour checks (sampled, reasoning and tool calls) | 66 | 163 / 330 | 3.47 | 82 / 58 / 44 / 35 / 29 % |

The greedy retrieval prompts are an upper band. The sampled phase, at 3.47 accepted tokens per step, is the more representative figure and is close to the upstream vLLM reference for this model family (3.57). Position-1 acceptance near 100 % on greedy prompts and 82 % on sampled traffic, with a smooth decay, is the signature of a correct drafter; a mis-mapped draft would show near zero at position 1.

### API behaviour

Six checks against the chat completions API passed on all three recipes: the default reasoning effort, reasoning split into `reasoning` content, reasoning in streamed deltas, thinking disabled per request, a tool call, and a tool round trip. The DSpark recipe streams several tokens per delta (about 5.4 on average) and the `deepseek_v41` parsers handled that.

The DSpark recipes' image also carries three upstream vLLM frontend fixes the comparison recipe's image lacks:

- **Reasoning effort words** render at DeepSeek's documented values (`low` 50, `high` and `xhigh` 75, `max` 100). Before the fix, `high` rendered 50. The server default is the integer 75 and is unchanged. (vLLM #58316)
- **Tool parameters without the `string=` attribute** keep their value instead of being dropped. (vLLM #56271)
- **Tool calls without the `calls` wrapper** are returned as tool calls instead of raw markup, and text after a tool block is dropped in streaming as it already was in non-streaming responses. (vLLM #55954)

### Known differences and limits

- On GB10 the attention output projection stays in BF16; DeepSeek's reference quantizes it to FP8 with a kernel that needs SM100-class hardware.
- The prompt encoder in this vLLM version differs from the 1017 reference encoder in edge cases: tool namespaces are not supported; a user turn that holds only tool results drops the current turn's reasoning when the request sends no tools; structured tool-result blocks are flattened to text; and the efforts `minimal` and `medium` are rejected.
- Prefix caching is off, so multi-turn conversations re-prefill their history.

### Operating headroom

Memory on the three nodes was sampled four times per second throughout the 500K recipe's trial, from the service swap through the end of its baseline-v2 run (90,438 samples). The first node's available memory never fell below **2.86 GiB** (about 100 s into the 64K prefill, briefly) and stayed above 3.34 GiB during the 499K probe; the other two nodes stayed above 7.9 and 6.5 GiB; swap use peaked at 7.0 GiB on the first node; no out-of-memory kill occurred. The comparison recipe's first-node minimum during its own 499K probe was 6.19 GiB. These were measured with the maintainer's tooling also running on the first node, under the default host policy.

The 1M-context recipe leaves the first node about 2.6 GiB less memory at idle. Across its 1M probe its available memory fell to **1.49 GiB** for a moment while the prompt was built, and during its baseline-v2 run to **1.44 GiB** in the gate phase; it stayed above 2.80 GiB through the soak. Swap use peaked at 6.6 GiB, the other two nodes stayed above 4.6 GiB, and no out-of-memory kill occurred. Pulsar's launch memory check passed with only 0.59 and 0.94 GiB to spare on the first node at its two starts. Other memory use on that node can make a start refuse or push a long request into swap.

Through the context ladder, sampled four times per second, the first node's available memory stayed above **3.88 GiB** and the other two nodes' above 6.70 and 5.53 GiB. Swap use peaked at 5.84 GiB on the first node, and no out-of-memory kill occurred.

### Remaining coverage

| Area | Current coverage |
|---|---|
| Stability | One-hour soaks at concurrency 8 with zero errors on all three recipes (266, 263 and 182 requests); no longer soak and no failure-rate result |
| Accuracy | GSM8K subset only; no long-context reasoning benchmark such as AA-LCR, and no coding or agentic benchmark on these exact recipes |
| Performance | Single-sequence recipes: per-request decode and queueing behaviour measured; no multi-sequence throughput |
| Latency | Time to first token and inter-token medians at 8K, 64K and 499K, and on the 1M-context recipe at every doubling from 8K to 1M; one request per size, no tail-latency qualification |
| Speculation | Single-stream speedup measured on the greedy probes and on the snapshot's synthetic prompts; on other workloads only the GSM8K wall time and the soak's request count compare the recipes; acceptance measured on the greedy probes and on sampled API checks; decode speed on sampled or natural text not measured; adaptive verification, block rejection and CUDA graphs not used or measured |
| Operating headroom | First-node minimum available memory measured during the probes and soak as above; no guarded-serving enforcement in this recipe |

Check for subsequently published catalog results:

```sh
./pulsar models results 154ea1726af4dd9f4a9e4ef14be4d476d0c7082ff0851b6e5ab19e8921dd8b3f
./pulsar models results e5957c46d433180640165d888f7543ee31cb81dfb725e93b6259a4c83827dc60
```

## Serve with Pulsar

Start from the public Stack checkout with the [installation prerequisites](https://github.com/luisefigueroa/pulsar-inference-stack/blob/9eb08e78fb3815e0df7c9f6f7533917adc719e21/docs/OPERATIONS.md#installation-prerequisites) installed, and run each operation separately.

### 1. Confirm topology and select the recipe

```sh
SPEC=154ea1726af4dd9f4a9e4ef14be4d476d0c7082ff0851b6e5ab19e8921dd8b3f
./pulsar topology setup
./pulsar topology show
./pulsar models show "$SPEC"
```

For the 1M-context recipe, set `SPEC=e5957c46d433180640165d888f7543ee31cb81dfb725e93b6259a4c83827dc60` instead. Both recipes use the same model files and image.

Confirm the intended three serving nodes and RoCE connectivity. Pulsar uses the first required number of confirmed nodes for ordinary multi-node serving.

### 2. Obtain and prepare model files

Replace `NODE` with a confirmed hostname for the model's source copy:

```sh
./pulsar model acquire "$SPEC" --snapshot target --node NODE --yes
./pulsar model prepare "$SPEC" --plan
./pulsar model prepare "$SPEC" --yes
```

The DSpark draft stages ship inside the same checkpoint; no separate snapshot is needed. The checkpoint is about 475 GiB.

### 3. Check and stage the image

```sh
./pulsar image check "$SPEC"
```

If the pinned image is missing:

```sh
./pulsar image stage "$SPEC" --pull --plan
./pulsar image stage "$SPEC" --pull --yes
```

### 4. Start and use the service

```sh
./pulsar start "$SPEC" --dry-run
./pulsar start "$SPEC"
./pulsar status "$SPEC"
```

Loading takes about eight minutes. Use the API URL and served model name reported by Pulsar. `READY` means the launch test completion succeeded; benchmark accuracy and sustained stability require separate evaluation. The dry run's memory check is tight on these nodes: it needs about 116.75 GiB free per node. For the 1M-context recipe it warns below 118.30 GiB and refuses below 115.30 GiB.

When finished:

```sh
./pulsar stop "$SPEC"
```

For this three-node recipe, omit `--node` from preparation, image, start, status and stop commands. Keep it when selecting the source-copy location for acquisition.

## Exact recipe identity

500K recipe (DSpark):

- Spec: `154ea1726af4dd9f4a9e4ef14be4d476d0c7082ff0851b6e5ab19e8921dd8b3f`
- Model revision: `1bae0e1088993b9b82de08f59de5be5a34e42170`
- Image: `ghcr.io/luisefigueroa/deepseek-v41-flash-vllm-tp3@sha256:b0a66ba6b2762bdd7b9d04708e52aef1e170b296d2ef3fa4a37dfb62e8b0cc7d` (tag `dspark-005`). It is the comparison recipe's base image plus five Python-only layers: four make vLLM's DSpark draft path work at tensor parallelism 3 (the draft's vocabulary padding is derived from the target configuration and its attention-sink slices follow the padded heads; the draft receives the target's head-padding overrides; the fused-MoE bookkeeping accepts the draft's 128 experts on three ranks; the draft loader reads every checkpoint shard), and one carries the three frontend fixes above. No compiled artifact changed.
- Baseline-v2 run: `db638d7043e34c5698e9f8b453bbe566`
- Catalog: added by [Stack PR #63](https://github.com/luisefigueroa/pulsar-inference-stack/pull/63); documentation checked against Stack commit [`9eb08e7`](https://github.com/luisefigueroa/pulsar-inference-stack/commit/9eb08e78fb3815e0df7c9f6f7533917adc719e21), where `./pulsar models show` and `./pulsar models results` report this spec and its verified run.

1M-context recipe (DSpark):

- Spec: `e5957c46d433180640165d888f7543ee31cb81dfb725e93b6259a4c83827dc60`
- Model revision: `1bae0e1088993b9b82de08f59de5be5a34e42170`
- Image: the 500K recipe's image, digest `sha256:b0a66ba6…`
- Baseline-v2 run: `b380677cc1f74b63a9e2cf408303793b`
- Catalog: added by [Stack PR #66](https://github.com/luisefigueroa/pulsar-inference-stack/pull/66); documentation checked against Stack commit [`769a40d`](https://github.com/luisefigueroa/pulsar-inference-stack/commit/769a40df13d117d2fd145b32ef2485eb99fc1390), where `./pulsar models show` and `./pulsar models results` report this spec and its verified run.
- The spec differs from the 500K recipe's only in `--max-model-len` (1,048,576) and `--kv-cache-memory-bytes` (3,544,186,880).

Comparison recipe (no speculation):

- Spec: `99fa6970056c21cc10746e8e4e1205f7a8aa9c785017ee3acbc1c191a993fe79`
- Model revision: `1bae0e1088993b9b82de08f59de5be5a34e42170`
- Image: `pulsar-local/deepseek-v4-1-flash-native-tp3@sha256:ac2e8e95b28f3856d1a74be2f111a44ad131fd69b7e32ff2bb2850d16c18a71a` (local build, not published)
- Baseline-v2 run: `66162be4317548ef80776a00a6a7af89`
- The two specs differ in `--kv-cache-memory-bytes`, `--speculative-config` and the image digest.

Both images carry vLLM's Python sources at upstream commit `e47aa780` with Pulsar's image patch `866549db…` on the vLLM nightly base `8a728663` (CUDA 13.0, arm64). Measurements were taken by Pulsar Stack's baseline-v2 observer through its public CLI and by the Workbench's baseline-v2 producer.

Execution overrides produce a different recipe identity. Measurements apply only to the recipe and workload they record.
