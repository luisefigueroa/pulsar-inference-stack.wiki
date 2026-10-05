# MiMo-V2.6-Flash-RL on two DGX Sparks

A long-context, text-only serving recipe for coding, chat, and tool-using applications. It runs Xiaomi’s MiMo-V2.6-Flash-RL through vLLM across two DGX Spark GB10 systems.

## At a glance

| Item | This recipe |
|---|---|
| Model | `XiaomiMiMo/MiMo-V2.6-Flash-RL`, sparse MoE with 309B total / 15B activated parameters |
| Hardware | 2 × NVIDIA DGX Spark GB10, connected over RoCE v2 |
| Parallelism | Tensor parallelism 2; pipeline parallelism 1 |
| Configured context | 500,000 tokens, including prompt and generated output |
| Model’s native context | Approximately 1 million tokens |
| Configured concurrency | `--max-num-seqs 2`; available KV capacity still constrains the workload |
| Input mode | Text only; multimodal serving disabled |
| Chat defaults | Thinking enabled; `mimo` reasoning and tool-call parsers; automatic tool choice |
| Sampling defaults | Temperature `1.0`, top-p `0.95` |
| Speculative decoding | Bundled DFlash draft, 7 speculative tokens, draft TP2 |
| Runtime | Marlin MoE, `TRITON_ATTN_DIFFKV` attention, eager execution |
| Measurement status | Completed AA-LCR and C1/C2 performance diagnostics below; other results are added as verified data becomes available |

Model capabilities: [upstream model card](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/blob/5711b268169967567844e1e560e8a3966da959b1/README.md). Serving settings: [pinned Pulsar spec](https://github.com/luisefigueroa/pulsar-inference-stack/blob/8681bf81348cddf4a6fa6564be5d64ce7a46b4ff/releases/1559076fd5af3001369b871b3ce983bf199ac0053c674e119a4a6acabd2ec435.json).

## Objectives and tradeoffs

The objective is useful long-context serving on two Sparks while retaining operating headroom. The 500,000-token cap deliberately leaves margin below the model’s native context limit.

The recipe fixes a **6.25 GiB BF16 KV-cache budget per GPU** and a **104 GiB container memory limit per node**. It limits each batch iteration to 1,024 tokens, disables prefix caching and asynchronous scheduling, and uses eager execution. These are configured budgets and execution choices; they do not establish measured free memory or latency.

The two-sequence setting does **not** establish capacity for two simultaneous 500,000-token contexts. Request lengths share available KV capacity. Prompt and generated tokens share each request’s context limit.

There is no separately configured output-token or thinking-token budget. Client limits and remaining context still apply. DFlash is configured to accelerate decoding; speedup depends on the workload and must be measured.

See [vLLM argument definitions](https://docs.vllm.ai/en/latest/cli/serve/) for context, sequence and KV-cache semantics.

## Measured results

As of October 5, 2026, the completed long-context and performance diagnostics below apply to this exact spec. Other benchmark coverage remains incomplete. These diagnostic results do not constitute catalog qualification or a sustained production-stability claim.

### AA-LCR v1.1 long-context reasoning

The full local pass completed on October 5 with **73/100 correct (73%)**. All 100 responses completed with normal stops, no truncation and no capture flags; the total generation run took **4 hours, 51 minutes, 18 seconds**, not a per-request latency measurement. The exact spec and both serving ranks remained consistent through the recorded checkpoints and final health check.

| Comparison | Correct / total | Accuracy |
|---|---|---|
| Full local dataset, one fresh pass | 73/100 | 73% |
| Original pilot’s same 20 questions, fresh responses on this spec | 14/20 | 70% |
| Historical pilot on the previous serving configuration | 12/20 | 60% |
| AA reference captured October 4, 2026 | Three repeats of 100 questions | 74% |

The dataset was [AA-LCR v1.1](https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR/tree/9a77ef56b717057ade24ceab4d273712a0b4f19e), revision `9a77ef56b717057ade24ceab4d273712a0b4f19e`. All questions ran in CSV order, with reference answers kept separate from generation inputs. Requests used thinking enabled, temperature **1.0**, top-p **0.95**, concurrency **1**, a **65,536-token completion ceiling** and a **3,600-second request deadline**. No named model reasoning effort, separate thinking budget or seed was supplied.

Actual native prompts totaled **10,457,619 tokens**. The largest prompt plus its completion allowance was **184,733 tokens**, within the configured context. Completion usage totaled **192,687 tokens**, including **167,307 reasoning tokens**. This workload is not a 500,000-token retrieval test and does not establish C2 throughput.

The dated reference is from [AA’s MiMo comparison](https://artificialanalysis.ai/models/comparisons/mimo-v2-6-flash-vs-mimo-v2-6-pro). The local score is one percentage point lower. Local grading used an assistant applying the published rubric, whereas AA uses three repeats and a fixed judge. Exact MiMo-specific AA sampling settings and provider weight revision were not established; this is a calibration comparison, not an exact reproduction. See [AA’s methodology](https://artificialanalysis.ai/methodology/intelligence-benchmarking).

The primary **73/100** preserves the frozen official keys. Publication of the detailed benchmark report and supporting evidence is pending; this page provides the verified summary and test settings.

The historical pilot used the previous parser/default configuration and retains its own recipe identity. Differences in serving defaults, sampling outcomes and grading prevent attributing the matched-subset improvement to one cause. The image and QKV requantization path remained unchanged; this benchmark does not establish causation from QKV rounding, padding or speculative decoding.

### C1/C2 performance repeat

Completed October 5, 2026 on effective spec `1559076fd5af3001369b871b3ce983bf199ac0053c674e119a4a6acabd2ec435`, model revision `5711b268169967567844e1e560e8a3966da959b1`, and image digest `sha256:4c87d448318a2f887b6b2cfe65e1dcca1d5859f0e8dcc8c3f6923d28c02d4dd8` — the recipe documented here. **60/60 measured responses were eligible**, plus **nine warmups** excluded from the statistics. This was one session with ten measured prompts per condition. C2 requests ran in synchronized pairs, with both responses finishing before the next pair started.

| Target input tokens | Concurrency | Median TTFT (s) | Median completion (s) | Median output (tokens/s) | Aggregate (tokens/s) |
|---|---:|---:|---:|---:|---:|
| 1K | 1 | 0.83 | 85.97 | 28.64 | 28.14 |
| 1K | 2 | 1.43 | 110.87 | 20.15 | 39.49 |
| 10K | 1 | 6.57 | 115.46 | 28.80 | 27.45 |
| 10K | 2 | 10.06 | 159.00 | 21.23 | 38.66 |
| 100K | 1 | 117.85 | 359.07 | 18.99 | 12.69 |
| 100K | 2 | 172.56 | 515.01 | 13.75 | 16.28 |

Inputs and reported output counts use `o200k_base`; input lengths were within five percent of their targets. Eligible answers met minimum lengths of 1,000, 1,500 and 2,000 tokens for the 1K, 10K and 100K conditions respectively. Requests explicitly enabled thinking, temperature **1.0**, top-p **0.95**, a **32,768-native-token completion ceiling** and **3,600-second request deadline**; the six conditions shared a six-hour generation budget. No model reasoning effort, separate thinking budget or seed was supplied. These client limits differ from the AA-LCR test above.

TTFT includes the first reasoning or answer token. Median output speed includes reasoning and answer text, excluding the entire first text event; DFlash can emit multiple tokens in that event. Completion latency ends at the stream’s `[DONE]` event. Aggregate throughput divides measured output tokens by condition wall time, including prefill, client overhead and synchronized-wave tails.

All six drivers exited successfully. Before/after checks confirmed the same spec, service, image and both rank boots. The final snapshot was healthy and idle with **zero cumulative preemptions**; the sampler was stopped and post-cleanup health verified. These observations cover this campaign, not a general soak qualification.

This single-session local C2 test does not reproduce AA’s parallel-request conditions or rolling observation windows. It measures neither answer correctness nor DFlash speedup, and the 100K input conditions do not establish 500K capacity. Output speed was **0.7%–14.5% below the historical pilot**, without an established cause. Publication of the detailed performance report and supporting evidence is pending.

### Remaining coverage

| Area | Current coverage |
|---|---|
| Stability | 100 requests completed under the AA-LCR conditions above, with service continuity checks; no sustained soak guarantee or general failure-rate result published |
| Accuracy | Completed AA-LCR diagnostic above; other exact-recipe quality benchmarks remain to be added |
| Performance | Completed C1/C2 throughput table above at 1K, 10K and 100K inputs; no controlled DFlash speedup measurement |
| Latency | Completed median TTFT and stream-completion latency above; no inter-token or broader workload/tail-latency qualification |
| Operating headroom | No exact-recipe peak-memory or minimum-free-memory measurement published here |

[PR #36](https://github.com/luisefigueroa/pulsar-inference-stack/pull/36) published this as a spec-only contribution, with `state` and `review` unset. This revision adds tool, reasoning, thinking and sampling defaults to the previous 500K recipe. Results from earlier configurations, upstream evaluations or other recipes retain their own identities and test conditions; they do not automatically qualify this revision.

Check for subsequently published catalog results:

```sh
./pulsar models results 1559076fd5af3001369b871b3ce983bf199ac0053c674e119a4a6acabd2ec435
```

## Serve with Pulsar

Start from the public Stack checkout with the [installation prerequisites](https://github.com/luisefigueroa/pulsar-inference-stack/blob/8681bf81348cddf4a6fa6564be5d64ce7a46b4ff/docs/OPERATIONS.md#installation-prerequisites) installed. Run each operation separately and inspect its result before continuing.

### 1. Confirm topology and select the recipe

```sh
SPEC=1559076fd5af3001369b871b3ce983bf199ac0053c674e119a4a6acabd2ec435
./pulsar topology setup
./pulsar topology show
./pulsar models show "$SPEC"
```

Confirm the intended two serving nodes and RoCE connectivity. Pulsar uses the first required number of confirmed nodes for ordinary multi-node serving.

### 2. Obtain and prepare model files

Replace `NODE` with a confirmed hostname for the model’s source copy:

```sh
./pulsar model acquire "$SPEC" --snapshot target --node NODE --yes
./pulsar model prepare "$SPEC" --plan
./pulsar model prepare "$SPEC" --yes
```

The DFlash checkpoint is bundled under `target/dflash`; no separate snapshot download is needed. A verified archive can be [restored instead](https://github.com/luisefigueroa/pulsar-inference-stack/blob/8681bf81348cddf4a6fa6564be5d64ce7a46b4ff/docs/OPERATIONS.md#acquire-or-restore-every-required-snapshot).

### 3. Check and stage the image

```sh
./pulsar image check "$SPEC"
```

If the pinned image is missing:

```sh
./pulsar image stage "$SPEC" --pull --plan
./pulsar image stage "$SPEC" --pull --yes
```

For independent access to the runtime, see the [MiMo container image page](https://github.com/luisefigueroa/pulsar-inference-stack/wiki/MiMo-V2.6-Flash-container-image), including the pinned download, upstream differences and credits.

### 4. Start and use the service

Configure API authentication before launch if required, following [the API guide](https://github.com/luisefigueroa/pulsar-inference-stack/blob/8681bf81348cddf4a6fa6564be5d64ce7a46b4ff/docs/OPERATIONS.md#send-your-first-api-request).

```sh
./pulsar start "$SPEC" --dry-run
./pulsar start "$SPEC"
./pulsar status "$SPEC"
```

Use the API URL and served model name reported by Pulsar. `READY` means the launch test completion succeeded; benchmark accuracy and sustained stability require separate evaluation.

When finished:

```sh
./pulsar stop "$SPEC"
```

For this two-node recipe, omit `--node` from preparation, image, start, status and stop commands. Keep it when selecting the source-copy location for acquisition or restoration.

## Exact recipe identity

- Spec: `1559076fd5af3001369b871b3ce983bf199ac0053c674e119a4a6acabd2ec435`
- Model revision: `5711b268169967567844e1e560e8a3966da959b1`
- Image: `ghcr.io/luisefigueroa/mimo-v26-flash-vllm@sha256:4c87d448318a2f887b6b2cfe65e1dcca1d5859f0e8dcc8c3f6923d28c02d4dd8`
- Documentation checked against Stack commit: [`8681bf8`](https://github.com/luisefigueroa/pulsar-inference-stack/commit/8681bf81348cddf4a6fa6564be5d64ce7a46b4ff)

Execution overrides produce a different recipe identity. Measurements apply only to the recipe and workload they record.