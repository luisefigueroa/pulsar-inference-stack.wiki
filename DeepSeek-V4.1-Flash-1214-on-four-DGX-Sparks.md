# DeepSeek V4.1 Flash 1214 on four DGX Sparks

This Flare recipe targets long coding sessions on four DGX Sparks. In one test, the model retrieved both markers from a **1,040,004-token uncached prompt** after an hour of four-client traffic. In a separate test, four clients repeated a 99,994-token coding prompt with a warm cache. The median across 12 streams was **51.98 output tokens/s**. Neither test established capacity for four simultaneous full windows.

## Publication status

[Stack PR #274](https://github.com/luisefigueroa/pulsar-inference-stack/pull/274) added [spec `ff067153…`](https://github.com/luisefigueroa/pulsar-inference-stack/blob/a1253c573fea337ccbe7ea77b5dccd1eeeca715d/releases/ff06715326f507b96d40c8481ca574aefa784799f6cced8ef0ab95e3fdc27281.json) on December 23, 2026. Its state is **candidate**, with no review designation. The catalog contribution contains the serving spec only. The measurements below are diagnostics.

## At a glance

| Setting | Flare on four Sparks |
| --- | --- |
| Model | DeepSeek V4.1 Flash 1214, packaged by Local Inference Lab |
| Hardware | Four DGX Spark GB10 systems, RoCE v2 ring, two links per pair of neighbours |
| Parallelism | Tensor parallelism 4, pipeline parallelism 1 |
| Runtime | [Pulsar Flare 0.7.7](https://github.com/luisefigueroa/pulsar-inference-stack/blob/a1253c573fea337ccbe7ea77b5dccd1eeeca715d/docs/IMAGE_PROVENANCE_FLARE_0_7_7.md), Linux ARM64 |
| Package precision | CSF expert scales, NVFP4 draft head, FP8 Markov head and BF16 MLA, as declared by the package |
| Speculative decoding | Seven fixed multi-token prediction draft tokens |
| Context and cache | 1,048,576 tokens per request, four slots, 4,194,304 shared cache tokens reported at runtime |
| API port | Catalog default 8000. The sustained trials used 8100. Both required authentication. |
| Measurement status | GSM8K 95.15%, warm streaming, four-client stability, short requests with up to eight clients, long-context retrieval, coding and tool checks, service recovery. No baseline-v2 qualification. |

## Objectives and tradeoffs

The target was one long conversation with room for three additional requests. The tests covered coding and concurrent retrieval separately. Flare sizes the shared cache from concurrency in this recipe. The context limit includes the prompt and generated output. A larger shared budget does not increase the per-request limit.

For repeated prompts near 100,000 tokens, one client saw a median 92.37 output tokens/s. With four clients, total throughput reached 180.54 tokens/s while median output per stream fell to 51.98 tokens/s. Choose the single-stream figure to estimate interactive speed under similar cache conditions. Use the aggregate figure to estimate total output across clients.

## Measured results

The tests ran from December 21 through December 23, 2026 UTC on the configuration above. All results refer to the published package and runtime digest. The original trial and a later diagnostic reused prepared files and existing publisher trust.

### Baseline-v2 suite

The recipe has no baseline-v2 qualification result. This package fixes temperature at 1.0. The baseline GSM8K stage requires zero. The full GSM8K diagnostic below used a different prompt, grader and request settings.

### GSM8K grade-school math word problems

On December 22, 2026, spec `ff067153…` scored **95.15% (1,255/1,319)** in one pass over the full test set. The service passed both Stack checks. The recorded label is “GSM8K via NeMo Gym at e27be8e6: Gym's prompt and verifier, Workbench requests, sampling and repeats as recorded”.

| Measure | Flare on four Sparks |
| --- | ---: |
| Accuracy over planned attempts | 95.15% (1,255/1,319) |
| 95% Wilson interval | 93.9%–96.2% |
| Accuracy over completed attempts | 95.15% (1,255/1,319) |
| Accuracy per repeat | 95.15% in the only pass |
| Grades by category | 1,255 right, 64 wrong, 0 no complete box, 0 no verifier result |
| Truncated, timed out or failed | 0 truncated, 0 timeouts, 0 errors, 0 infrastructure failures |
| Incomplete, interrupted or unrun attempts | 0 in each category |
| Requests sent again after a server failure | 0 attempts, 0 retries |
| Run time | 0.4 h at concurrency four |

**Manual review.** Of the 64 misses, 24 expressed the reference number with a percent sign (22), a euro sign (1) or clock notation (1). Two more expressed equivalent durations in different units. These observations leave the verifier score unchanged. A wrong grade alone does not identify an arithmetic error.

**Method.** The test used all 1,319 questions from OpenAI’s [grade-school-math test split](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl) in file order. The adapter pinned the revision that `master` named on December 3, 2026. It used the reference after `####`, removed thousands separators and formatted whole numbers without a decimal point.

[NeMo Gym at `e27be8e6`](https://github.com/NVIDIA-NeMo/Gym/tree/e27be8e644b414501fe6eb9b905386a07685a2f6) supplied the prompt and `math_with_judge` verifier. Math-Verify 0.8.0 used symbolic grading with the judge off. The last `\boxed{}` had to be complete and nonempty. Every boxed value had to match the reference. Different boxed values scored as wrong.

Pulsar Workbench sent the requests with thinking enabled, temperature 1.0, top-p 1.0 and no template override. Each request allowed 32,768 output tokens and 3,600 seconds. Up to four requests ran together. This diagnostic uses its own request loop. It establishes neither a baseline-v2 pass nor a producer score.

### Warm streaming performance

Each condition used one warmup wave and three measured waves of identical synthetic coding prompts. Four-client waves overlapped. The test used default thinking, temperature 1.0, top-p 1.0, a 4,096-token output cap and a 240-second timeout. All 40 streams completed, including ten warmups. No request needed a retry.

| Input tokens | Clients | Measured streams | Output per stream (tokens/s) | Aggregate (tokens/s) | First text (s) | First answer (s) | End to end (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 974 | 1 | 3 | 96.56 | 94.91 | 0.057 | 6.596 | 8.293 |
| 974 | 4 | 12 | 53.91 | 183.47 | 0.167 | 10.914 | 12.834 |
| 99,994 | 1 | 3 | 92.37 | 91.36 | 0.061 | 4.392 | 5.945 |
| 99,994 | 4 | 12 | 51.98 | 180.54 | 0.176 | 8.948 | 11.329 |

Input lengths exclude the template. The table uses o200k tokens and per-stream medians, except for aggregate throughput. Output includes reasoning. The decode interval excludes the first received block. Aggregate throughput divides all measured output by elapsed batch time. First text can include reasoning. First answer measures the wait for visible answer text.

Only two native prompt tokens per measured request were uncached. These rates do not predict cold prompt processing or grade coding accuracy.

### Four-client stability and long-context retrieval

The first one-hour run completed 784 measured requests but failed its final idle assertion. That assertion required enough immediately free cache for a full window. The runner did not save the final sample. Later samples showed idle slots with cache pages still occupied.

The retest checked idleness separately from retrieval capacity. Four clients repeated twelve synthetic prompts with the same sampling and output cap as the streaming test. After four warmups, all **803 measured streams** completed normally. The client loops overlapped for 3,605 seconds. All four slots returned to idle.

A separate request started about 219 seconds after the idle sample. It retrieved both new markers from **1,040,004 native input tokens** with zero cache hits. It generated 34 tokens and finished in 78.7 seconds. Changing the order of tool schema keys had added one token to the planned input. The test used the verified count. The delay leaves immediate full-window admission untested.

### Short requests on the restored service

On December 23, a separate diagnostic used the same four-slot recipe after restoration. The initial loopback health check failed. Health, warmup and completion passed on the configured interface. The model snapshot matched all 202 files before and after testing.

One synthetic sweep requested 512 input tokens and 256 output tokens per request. The table excludes warmups. This benchmark used the server’s completion token counts. The warm coding test used o200k tokens and different prompts. Compare rows within this table only.

| Clients | Requests | Median time to first token (ms) | Median decode per stream (tokens/s) | Aggregate (tokens/s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 171.5 | 187.17 | 142.04 |
| 2 | 4 | 53.8 | 99.65 | 176.75 |
| 4 | 8 | 213.3 | 79.59 | 241.91 |
| 8 | 16 | 3,049.2 | 85.15 | 282.26 |

Eight clients shared four slots. Aggregate throughput rose from 241.91 to 282.26 tokens/s as client count doubled from four to eight. Median time to first token rose from 213.3 ms to 3,049.2 ms. The test does not establish eight simultaneous decoding slots.

A separate eight-client load test completed 2,166 requests in 3,605.32 seconds with zero request errors. The diagnostic skipped the zero-temperature GSM8K stage.

### API behaviour

On December 21, one series of eight serial requests covered streaming and ordinary arithmetic with thinking enabled and disabled. Both automatic tool calls selected the expected arguments. Both continuations returned the expected synthetic results. A separate arithmetic request with automatic tool choice returned reasoning and a final answer without calling a tool.

A separate 25-request coding conversation included 12 correct synthetic file selections. All 13 returned expressions passed 1,152 checks each. The last prompt contained 137,047 native tokens. This controlled task used publisher defaults. It does not establish general coding accuracy.

### Known differences and limits

The signed package determines the parsers. This Stack recipe fixes the speculative decoding settings. The operator can change the port, concurrency and shared cache at launch. This adapter has no separate per-request context setting.

An early Restart stopped the service but failed the port check before relaunch. A recovery Start restored service. After [the Restart repair](https://github.com/luisefigueroa/pulsar-inference-stack/pull/266), one Restart passed. Readiness returned about 28 minutes after the listener disappeared. The test did not continuously measure HTTP availability. A separate Stop and restoration also passed.

### Operating headroom

Across the one-hour retest and the separate retrieval, the lowest sampled available host memory on any rank was 14.27 GiB. Neither monitoring window showed swap use or an out-of-memory event. The interval between the two windows was outside continuous monitoring. Other workloads can change memory availability.

### Remaining coverage

| Area | Limits of this evidence |
| --- | --- |
| Accuracy | One full GSM8K diagnostic. Zero-temperature baseline-v2 qualification remains unavailable for this configuration. |
| Context | One fresh near-limit retrieval. Four simultaneous full windows and immediate admission after sustained traffic remain untested. |
| Performance | Repeated warm inputs. Cold interactive latency across different prompt lengths remains unmeasured in this sweep. |
| Deployment | The trials reused model files and trust settings. They did not establish provisioning from an empty site. |

## Serve with Pulsar

1. Follow the [Flare installation guide](https://github.com/luisefigueroa/pulsar-inference-stack/blob/a1253c573fea337ccbe7ea77b5dccd1eeeca715d/docs/OPERATIONS.md#review-a-flare-installation). Confirm four GB10 nodes in saved ring order with two RoCE links between neighbours. Keep rank zero on the controller.
2. Review the publisher, signing identity and terms. Configure each rank’s site files and system call filter. Configure a private API key on rank zero.
3. Select the full spec ID below in the catalog. Run the site check from the Stack checkout.

   ```sh
   ./pulsar flare check --spec ff06715326f507b96d40c8481ca574aefa784799f6cced8ef0ab95e3fdc27281 --check-site --json
   ```

4. Review the [image record](https://github.com/luisefigueroa/pulsar-inference-stack/blob/a1253c573fea337ccbe7ea77b5dccd1eeeca715d/docs/IMAGE_PROVENANCE_FLARE_0_7_7.md) and [GHCR package](https://github.com/users/luisefigueroa/packages/container/package/pulsar-flare). Preview image staging and confirm the pinned digest on every rank.
5. Acquire or restore the model snapshot. Preview Prepare for all four ranks. Review any access grants separately before applying them.
6. Review the launch settings and Start dry run. Resolve blockers before Start. Verify authentication and the test completion after launch.

## Exact recipe identity

| Object | Identifier |
| --- | --- |
| Catalog spec | `ff06715326f507b96d40c8481ca574aefa784799f6cced8ef0ab95e3fdc27281` |
| Model in the signed deployment | `deepseek-ai/DeepSeek-V4.1-Flash-1214` |
| Export | [Local Inference Lab, DeepSeek-V4.1-Flash-1214-FLARE](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-FLARE/tree/79c2f091a92f8eb7546073173ed1f48033bb423b) |
| Export revision | `79c2f091a92f8eb7546073173ed1f48033bb423b` |
| Deployment | `gb10-tp4-cluster` |
| Snapshot | 202 files, 516,910,078,831 bytes |
| Flare source | [NVIDIA Flare 0.7.7](https://github.com/NVIDIA/hyperflare-inference/tree/7af47681272586bf3d106b432e8cfc7f54444a2a) |
| Runtime | `ghcr.io/luisefigueroa/pulsar-flare@sha256:fce380424023efcd302023fef581f6528be429ccde767609f6ac9cea06d97b6c` |
