# NVIDIA Nemotron 3.5 Super VL on one and two DGX Sparks

Two serving recipes for NVIDIA's Nemotron 3.5 Super VL, a 120B-parameter (12B active) Mamba-2–Transformer hybrid mixture-of-experts vision-language model, quantized to NVFP4. Both run the official vLLM v0.32.0 image with the model's native multi-token-prediction (MTP) head for speculative decoding and the native 1,048,576-token context. One recipe fits the model on a single DGX Spark GB10; the other splits it across two Sparks with tensor parallelism over RoCE v2, which makes a single request decode about 1.6 times faster. Both passed Pulsar's baseline-v2 suite on October 29 and 30, 2026, and both are in the Pulsar catalog.

## Publication status

Both recipes are in the Pulsar catalog, each with its baseline-v2 evidence. [Stack PR #87](https://github.com/luisefigueroa/pulsar-inference-stack/pull/87) added the one-Spark recipe, spec `6c1066bd…`, and the two-Spark recipe, spec `27dc06de…`, on October 30, 2026. Both have catalog state `candidate` and use the public image `vllm/vllm-openai` at tag `v0.32.0`. Passing baseline-v2 is an evaluation result, not a catalog classification.

## At a glance

| Item | One-Spark recipe | Two-Spark recipe (TP2) |
|---|---|---|
| Model | `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4`, revision `da5b2650`; 120B total, 12B active; 40 Mamba-2, 40 MoE and 8 attention layers; C-RADIO vision encoder | same |
| Hardware | 1 × NVIDIA DGX Spark GB10 | 2 × NVIDIA DGX Spark GB10, connected over RoCE v2 |
| Parallelism | none | Tensor parallelism 2; pipeline parallelism 1 |
| Configured context | 1,048,576 tokens (the model's native limit), including prompt and output | same |
| Configured concurrency | Up to 8 sequences (`--max-num-seqs 8`) | same |
| KV cache | fp8, 4.29M tokens; 4.09 × one 1,048,576-token request | fp8, 17.8M tokens; 17.02 × one 1,048,576-token request |
| Batch iteration | 8,192 tokens, chunked prefill | same |
| Input | Text and images; the model card's video settings are configured but untested | same |
| Chat defaults | Thinking on (chat template `enable_thinking`); `nemotron_v3` reasoning and `qwen3_coder` tool-call parsers; automatic tool choice | same |
| Sampling defaults | Temperature `1.0`, top-p `0.95`, from the checkpoint's generation configuration | same |
| Speculative decoding | Native MTP head, 5 speculative tokens | same |
| Runtime | vLLM v0.32.0 official image; CUDA graphs and `torch.compile`; prefix caching with Mamba `align` mode and shared-prefix checkpoints; fp16 Mamba state cache with stochastic rounding | same, plus NCCL over InfiniBand/RoCE |
| Measurement status | Baseline-v2 pass and API checks below | Baseline-v2 pass and API checks below |

Model capabilities: [upstream model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4/blob/da5b2650a835292c678994a1fa3fb653250fb508/README.md). Serving settings: the pinned specs listed under [Exact recipe identity](#exact-recipe-identity).

## Objectives and tradeoffs

The objective is a multi-user chat, tool and vision service at the model's full context on DGX Spark, measurable by the fixed baseline-v2 suite.

The model card's DGX Spark quick start serves one sequence at a time with a separate LiLiCorr drafter. These recipes instead use the model's built-in MTP head, which needs no extra download, and allow up to 8 sequences, because baseline-v2 measures concurrency 1 to 8 and runs its soak at 8. The other engine settings follow the model card: `--gpu-memory-utilization 0.75`, a batch iteration of 8,192 tokens, its Mamba cache settings (with the `align` cache mode its MTP commands use), its video sampling settings and `--trust-remote-code`.

On DGX Spark, the GPU shares one pool of unified memory with the host. vLLM's 0.75 share is about 91 GiB of the node's 121.7 GiB, which leaves about 30 GiB for everything else, including FlashInfer's first-start kernel compilation and autotuning. Both recipes therefore limit that compilation with `MAX_JOBS=2` and `FLASHINFER_NVCC_THREADS=1`, and set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. An otherwise identical one-Spark recipe without these settings was killed by the host's out-of-memory killer during autotuning and never served.

The two-Spark recipe splits every layer across two GPUs. Each Spark holds half of the weights (37.1 GiB instead of 70.0 GiB) and reads half of them for each token, while the two synchronize over RoCE at every layer. In these measurements the split made single-request decode about 1.6 times faster (1.4 times per request at concurrency 8) and quadrupled the KV capacity. It is less efficient per node: at concurrency 8 the two Sparks produced 306.7 tokens per second together, while one Spark alone produced 224.9. Choose the two-Spark recipe for per-request speed and long-context capacity, and the one-Spark recipe for the most throughput per node. Tensor parallelism 3 is not possible for this model, because its attention heads, KV heads, Mamba heads and experts are all powers of two.

See [vLLM argument definitions](https://docs.vllm.ai/en/latest/cli/serve/) for context, sequence and cache semantics.

## Measured results

All results below apply to the exact specs listed under [Exact recipe identity](#exact-recipe-identity), measured on October 29 and 30, 2026 against the running service, with every rank observed before and after each run. They do not constitute a sustained production-stability claim.

### Baseline-v2 suite

Pulsar's baseline-v2 suite has five graded criteria: snapshot-manifest identity (zero unmatched files), a serving-integration smoke (health, warmup and a completion), a GSM8K subset (100 questions from the pinned dataset, greedy, reasoning on, accuracy at least 0.5), a performance snapshot (all required concurrency levels complete) and a one-hour soak at concurrency 8 with zero request errors. Greedy repeatability is a retained diagnostic, not a graded criterion.

| Criterion | One-Spark recipe (run `90458019…`) | Two-Spark recipe (run `704bf20b…`) |
|---|---|---|
| Snapshot-manifest identity | pass | pass |
| Serving-integration smoke | pass | pass |
| GSM8K subset, 100 questions, temperature 0, reasoning on, 4,096 completion tokens | **96/100**, 0 request errors | **95/100**, 0 request errors |
| Performance snapshot | pass (table below) | pass (table below) |
| Soak, concurrency 8, at least 3,600 s | **1,195 requests, 0 errors** in 3,608 s | **1,675 requests, 0 errors** in 3,606 s |
| Retained diagnostic: greedy repeatability, 30 captures | divergent: 0/30 identical, 5 identical texts | divergent: 0/30 identical, 6 identical texts |

The GSM8K questions are the first 100 of the test split in SHA-256 order from [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866), revision `740312add88f781978c0658806c59bc2815b9866`, graded by the final number. Both recipes missed the same two questions; the one-Spark recipe missed two others and the two-Spark recipe three others. Because greedy outputs are not repeatable on either recipe (see [Known differences and limits](#known-differences-and-limits)), the one-question difference is run-to-run variation rather than an accuracy change.

Performance snapshot, 512 input tokens and 256 output tokens per request, median values:

| Concurrency | Requests | One Spark TTFT (s) | One Spark decode (tokens/s) | One Spark aggregate (tokens/s) | Two Sparks TTFT (s) | Two Sparks decode (tokens/s) | Two Sparks aggregate (tokens/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 0.65 | 57.6 | 50.6 | 0.46 | 90.1 | 78.0 |
| 2 | 4 | 0.30 | 49.7 | 94.2 | 0.34 | 72.0 | 131.9 |
| 4 | 8 | 0.99 | 40.4 | 140.2 | 0.51 | 57.6 | 201.5 |
| 8 | 16 | 1.45 | 33.4 | 224.9 | 0.67 | 45.5 | 306.7 |

Decode speed is the per-request median over the generated tokens; aggregate is the total generated tokens divided by the level's wall time. The two-Spark recipe's aggregate throughput is 36 to 54 % higher at every level, and its time to first token is lower except at concurrency 2. These are single short campaigns, not confidence intervals.

### API behaviour

Seven checks against the chat completions API passed on both recipes:

- **Default thinking:** with no request options, reasoning is returned separately in the message's `reasoning` field and the answer in `content`.
- **Thinking off:** `chat_template_kwargs: {"enable_thinking": false}` returns only the answer.
- **Medium effort:** `chat_template_kwargs: {"enable_thinking": true, "medium_effort": true}` returned the same answer with fewer completion tokens on the test prompt (65 instead of 110 on one Spark, 57 instead of 118 on two).
- **Streaming:** in a streamed response, reasoning arrived in `reasoning` deltas, separate from the answer in `content`.
- **Tool calls:** a non-streamed tool call with valid JSON arguments, a round trip that returns a tool result and receives the final answer, and a streamed tool call.
- **Image input:** the colour of a generated single-colour image was identified correctly.

Reasoning and the answer share the request's `max_tokens` budget, so a small cap can end the response before the answer. The model card recommends temperature 0.6 for vision requests; the server applies the checkpoint's 1.0 unless the client sets it.

### Known differences and limits

- **KV cache precision:** vLLM selects an fp8 KV cache from the checkpoint's quantization scheme, but the checkpoint provides no KV scales, so a scale of 1.0 is used. Its effect beyond the GSM8K subset is unmeasured.
- **Repeatability:** greedy outputs differed between two captures of the same 30 prompts on both recipes. The fp16 Mamba state cache with stochastic rounding (the model card's setting) and speculative decoding are plausible contributors; neither was isolated.
- **Speculative decoding with images:** the MTP head does not receive image embeddings, so it drafts from text alone on image prompts.
- **Video:** the model card's video settings are configured, but video input was not tested.
- **Long context:** the 1,048,576-token limit is declared and fits by the startup log, but no request above the baseline's short prompts was run.

### Operating headroom

| Measure | One-Spark recipe | Two-Spark recipe |
|---|---|---|
| Model weights loaded per node | 70.0 GiB in 455 s | 37.1 GiB in 131 to 134 s |
| First health after the container started | about 13 minutes | 451 s (7.5 minutes) |
| Pulsar launch memory check, need per node | 89.00 GiB | 54.00 GiB |
| Available host memory on the first node after start (one reading) | about 15 GiB | about 14 GiB |

Available host memory was read once after start; it was not sampled through the runs. Every serving rank was unchanged, without a restart, from before to after each baseline-v2 run, including the soak.

### Remaining coverage

| Area | Current coverage |
|---|---|
| Stability | One-hour soaks at concurrency 8 with zero errors (1,195 and 1,675 requests); no longer soak and no failure-rate result |
| Accuracy | GSM8K subset only; no long-context, vision, coding or agentic benchmark on these exact recipes |
| Performance | Baseline performance snapshot at concurrency 1 to 8; no sustained-throughput or tail-latency qualification |
| Long context | Not exercised above the baseline's prompts |
| Speculation | Native MTP only; acceptance not characterized on representative workloads; the model card's LiLiCorr drafter not measured |
| Operating headroom | One-off host-memory readings only; no sampled minimum |

Check for subsequently published catalog results:

```sh
./pulsar models results 6c1066bd2007917b90c586dc56fba5fe0e4b52ca877b3b7e8c11c266a5cd8d9a
./pulsar models results 27dc06de6e33042b164c8a4a2400cd02ec43e642e7ba8e116b905a5e72dd68b2
```

## Serve with Pulsar

Start from the public Stack checkout with the [installation prerequisites](https://github.com/luisefigueroa/pulsar-inference-stack/blob/911930fa888390829448fbcf7af8fcd88fcfbd5c/docs/OPERATIONS.md#installation-prerequisites) installed, and run each operation separately.

### 1. Confirm topology and select the recipe

For one Spark:

```sh
SPEC=6c1066bd2007917b90c586dc56fba5fe0e4b52ca877b3b7e8c11c266a5cd8d9a
```

For two Sparks:

```sh
SPEC=27dc06de6e33042b164c8a4a2400cd02ec43e642e7ba8e116b905a5e72dd68b2
```

Then:

```sh
./pulsar topology setup
./pulsar topology show
./pulsar models show "$SPEC"
```

Both recipes use the same model files and image. For two Sparks, confirm RoCE connectivity between the nodes; Pulsar uses the first two confirmed nodes for ordinary multi-node serving.

### 2. Obtain and prepare model files

Replace `NODE` with a confirmed hostname for the model's source copy:

```sh
./pulsar model acquire "$SPEC" --snapshot target --node NODE --yes
```

Then prepare the files on the serving node or nodes. For one Spark, pass the serving node; for two Sparks, omit `--node` and Pulsar copies and verifies the files on the second node:

```sh
./pulsar model prepare "$SPEC" --node NODE --yes   # one Spark
./pulsar model prepare "$SPEC" --yes               # two Sparks
```

The checkpoint is about 75 GB.

### 3. Check and stage the image

```sh
./pulsar image check "$SPEC"                # add --node NODE for one Spark
```

If the pinned image is missing, pull it by digest:

```sh
./pulsar image stage "$SPEC" --pull --plan  # add --node NODE for one Spark
./pulsar image stage "$SPEC" --pull --yes
```

Pull with `--pull` rather than copying the image between nodes: a copied image did not keep the pinned registry digest.

### 4. Start and use the service

```sh
./pulsar start "$SPEC" --dry-run            # add --node NODE for one Spark
./pulsar start "$SPEC"
./pulsar status "$SPEC"
```

Use the API URL and served model name reported by Pulsar. For one Spark, `./pulsar start` returned after about 7.7 minutes in our starts while the model was still loading, and the service became healthy at about 13 minutes; wait and check `./pulsar status` before sending requests. For two Sparks, `READY` arrived after about 7.5 minutes. A two-Spark start refuses while exited containers from an earlier multi-node service remain on the nodes; stop that service first with `./pulsar stop`. To require an API key, follow Pulsar's [start guidance](https://github.com/luisefigueroa/pulsar-inference-stack/blob/911930fa888390829448fbcf7af8fcd88fcfbd5c/docs/OPERATIONS.md#check-prerequisites-and-start) before starting.

Thinking can be turned off for one request. Set `API_BASE` to the `url` that `./pulsar start` prints, which ends in `/v1`:

```sh
curl "$API_BASE/chat/completions" -H 'Content-Type: application/json' -d '{
  "model": "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4",
  "messages": [{"role": "user", "content": "What is 17 * 23?"}],
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

When finished:

```sh
./pulsar stop "$SPEC"                       # add --node NODE for one Spark
```

## Exact recipe identity

One-Spark recipe:

- Spec: `6c1066bd2007917b90c586dc56fba5fe0e4b52ca877b3b7e8c11c266a5cd8d9a`
- Model revision: `da5b2650a835292c678994a1fa3fb653250fb508`
- Image: `vllm/vllm-openai@sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34` (tag `v0.32.0`, multi-architecture index; arm64 on GB10)
- Baseline-v2 run: `90458019732042a692a2770f038c32ca`

Two-Spark recipe (TP2):

- Spec: `27dc06de6e33042b164c8a4a2400cd02ec43e642e7ba8e116b905a5e72dd68b2`
- Model revision and image: as for the one-Spark recipe
- Baseline-v2 run: `704bf20bacb24413a2d91dac5fada1c4`
- The spec differs from the one-Spark recipe's in geometry (2 nodes, tensor parallelism 2, RoCE v2), host networking, InfiniBand device access, `--distributed-executor-backend mp`, and NCCL settings (`NCCL_NET=IB`, `NCCL_IB_DISABLE=0`, `NCCL_IB_QPS_PER_CONNECTION=4`, `NCCL_IB_SUBNET_AWARE_ROUTING=1`, `NCCL_IB_SUBNET_PREFIX_LEN=24`, `NCCL_DEBUG=WARN`).

Catalog: both added by [Stack PR #87](https://github.com/luisefigueroa/pulsar-inference-stack/pull/87); documentation checked against Stack commit [`911930f`](https://github.com/luisefigueroa/pulsar-inference-stack/commit/911930fa888390829448fbcf7af8fcd88fcfbd5c), where `./pulsar models show` and `./pulsar models results` report each spec and its verified run. Measurements were taken by Pulsar Stack's baseline-v2 observer through its public CLI and by the Workbench's baseline-v2 producer.

Execution overrides produce a different recipe identity. Measurements apply only to the recipe and workload they record.
