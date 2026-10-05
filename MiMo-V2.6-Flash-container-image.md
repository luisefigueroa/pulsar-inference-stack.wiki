# MiMo V2.6 Flash container image

An ARM64 vLLM serving image with MiMo-specific loading fixes, an adapted InstantTensor loader, and explicit draft-loader configuration support. It is built on the official vLLM v0.30.0 image. Model weights are downloaded separately.

## Download

[Open the public GHCR package](https://github.com/luisefigueroa/pulsar-inference-stack/pkgs/container/mimo-v26-flash-vllm).

- Image: `ghcr.io/luisefigueroa/mimo-v26-flash-vllm`
- Tag: `v030-dflash-load-config-001`
- Platform: `linux/arm64`
- Pinned manifest: `sha256:4c87d448318a2f887b6b2cfe65e1dcca1d5859f0e8dcc8c3f6923d28c02d4dd8`

Pull the exact image:

```sh
docker pull --platform linux/arm64 ghcr.io/luisefigueroa/mimo-v26-flash-vllm@sha256:4c87d448318a2f887b6b2cfe65e1dcca1d5859f0e8dcc8c3f6923d28c02d4dd8
```

The digest identifies the exact artifact even if a tag changes. Pulling downloads the runtime; serving also requires model files, compatible NVIDIA GPU support, and a serving configuration appropriate to the hardware.

## What differs from the upstream image

The starting point is the official [`vllm/vllm-openai:v0.30.0`](https://hub.docker.com/r/vllm/vllm-openai) Linux/arm64 image. Pulsar adds three groups of changes:

1. **MiMo model-loading fixes.** Carries the upstream fused-FP8 QKV sharding fix, BF16 MoE router/MXFP4 support, and QKV pairing-state fix across weight-loading calls. These address MiMo weight interpretation and loading correctness; credit belongs to the upstream authors below.
2. **InstantTensor loader and memory-budget adaptation.** Bundles ScitiX InstantTensor 0.2.0 and adapts its Python memory-budget selection for the GB10 loading path. The adaptation allows the loader to use the host-available-memory budget selected by the recipe. The inherited InstantTensor native library is unchanged.
3. **Explicit V2 DFlash draft-loader selection.** Adapts the load-configuration selection from vLLM PR #57312 so the draft-loading path honors an explicit draft loader configuration, including a separate safetensors/lazy strategy. This is a partial adaptation: it does not include the PR’s unrelated IPC daemon work or default changes.

Downloading the unmodified vLLM base gives the upstream runtime. This pinned image adds the loader changes above; the image itself does not select a complete serving recipe or include model checkpoints.

## Base identity and ancestry

Verified official upstream base:

```text
docker.io/vllm/vllm-openai@sha256:4864d46625cbc3307623e29ac742030655e27249feba7b97ec925ce4cc4dfb56
```

The base identifies vLLM commit `ced6857afa0ea7b2e3f0846a62e1394e90f15607`. The [upstream Dockerfile](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/docker/Dockerfile) describes its NVIDIA CUDA runtime base and PyTorch manylinux build stage.

The retained image history records CUDA 13.0.2 and Ubuntu 24.04 ancestry. The exact original lower NVIDIA image manifest was not recorded, so no digest is claimed for that ancestor. The pinned vLLM manifest above is the verified upstream image identity.

## Credits and source changes

Thanks to the **vLLM Team and contributors** for the serving runtime and model implementations, **NVIDIA** for CUDA and the container ancestry, **Ubuntu and Debian contributors** for system components, and **ScitiX/InstantTensor contributors** for the loader.

| Incorporated or adapted change | Authors | Source commit |
| --- | --- | --- |
| [MiMo fused FP8 QKV sharding, vLLM #57508](https://github.com/vllm-project/vllm/pull/57508) | `vllmellm` | [`211e252`](https://github.com/vllm-project/vllm/commit/211e252d0b4f8429f9b15fc52bdfed07782c7f70) |
| [MiMo BF16 router and MXFP4 support, vLLM #57784](https://github.com/vllm-project/vllm/pull/57784) | `Zyann7`; co-author `Abatom` | [`9b2f34c`](https://github.com/vllm-project/vllm/commit/9b2f34cad446f73b1699e8236ec0b611a65f48af) |
| [QKV pairing across loading calls, vLLM #58142](https://github.com/vllm-project/vllm/pull/58142) | `vllmellm` | [`77e5264`](https://github.com/vllm-project/vllm/commit/77e52645e9baba15d6b9cd7e09a12e70628b8237) |
| [Draft load-configuration selection, vLLM #57312](https://github.com/vllm-project/vllm/pull/57312), partially adapted | `liusy58`; co-author `Isotr0py` | [`c723a83`](https://github.com/vllm-project/vllm/commit/c723a831a81cb4ff89ea6d61b2d15109306ed1bc) |

InstantTensor 0.2.0 is based on upstream commit [`1b124d2`](https://github.com/scitix/InstantTensor/tree/1b124d2a8a37d19907640b62aeea2235666c7162). Pulsar’s work integrates these changes and adapts the Python memory-budget and draft-loader selection described above.

## Components, licenses and notices

The bundled projects and their contributors retain their own licenses and notices:

| Component | Included version | Upstream license reference |
| --- | --- | --- |
| vLLM | 0.30.0 plus the changes above | [Apache-2.0](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/LICENSE) |
| InstantTensor | 0.2.0 with Python adaptation | [Apache-2.0](https://github.com/scitix/InstantTensor/blob/1b124d2a8a37d19907640b62aeea2235666c7162/LICENSE) |
| PyTorch | 2.13.0+cu130 | [PyTorch license](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| FlashInfer | 0.6.18.post1 | [Apache-2.0](https://github.com/flashinfer-ai/flashinfer/blob/main/LICENSE) |
| Hugging Face Transformers | 5.17.0 | [Apache-2.0](https://github.com/huggingface/transformers/blob/main/LICENSE) |
| Triton | 3.7.1 | [MIT](https://github.com/triton-lang/triton/blob/main/LICENSE) |
| NVIDIA container and CUDA components | CUDA 13.0.2 ancestry | [Container license](https://developer.nvidia.com/ngc/nvidia-deep-learning-container-license) and [CUDA terms](https://docs.nvidia.com/cuda/eula/index.html) |

The image retains `/NGC-DL-CONTAINER-LICENSE` and packaged license files for the listed main software components. Consult the notices shipped with the exact artifact for the applicable versions. Each component’s own terms continue to govern it; this page is a selected provenance and credit record, not an exhaustive dependency-license inventory. Model checkpoints are separate and retain their own licenses and attribution.