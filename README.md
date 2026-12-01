# Amazon-FMR/Ergo on Tinfoil (8× NVIDIA B300)

This repository builds, validates, and signs a measured Tinfoil confidential-compute deployment of **Amazon-FMR/Ergo** (`1.1T` total / `55B` active MoE, native MXFP8) with **DSpark** speculative decoding on Maple's dedicated 8× NVIDIA B300 node (`titanium-5` / `i03`).

## Pinned Inputs

- **Target weights:** `Amazon-FMR/Ergo-mxfp8@badd2eca7a6b08fac13d11766c3b207084f7737c` (`1,167,266,164,621` B, ungated, schema-1 Modelwrap `b33575d489873f556998a3f4876feb558f8f8b6ab4740a123d8b5cfdfcd85125_1167266316288_29df18d0-d482-558e-882a-8ec02d7fb020`)
- **DSpark draft weights:** `Amazon-FMR/Ergo-dspark@dd6ea892381880c614a3b6167efb37ebd6dc781f` (`6,476,228,114` B, ungated, schema-1 Modelwrap `8573212d0331f05ac87d8e3bd83f82967b0901d40b58a4e7d997cdac6c2967f4_6476242944_08419352-342f-570a-9c2d-8a2eb5579c0e`)
- **Upstream vLLM runtime (`linux/amd64`):** `vllm/vllm-openai:amazon-fmr-ergo@sha256:ff45b54f0a0b04ff40c4d7f114dffe4110003767d275907331e310dab360ed37` (`ai.vllm.build.commit=7fd7b0f9381ec3f4582b0e756eeffe720b6ce6be`, CUDA `13.2.1`, Python `3.14`, `flashinfer-python==0.7.6`)
- **Tinfoil sidecar (`v0.0.1`):** `ghcr.io/tinfoilsh/inference-sidecar@sha256:65ce23d6560c46a1e8614ede187fcbf9798b267aa33878905b4872404787f47d`
- **CVM runtime:** `cvm-version: 0.14.17` (`120` vCPUs, `512 GiB` RAM, `8` GPUs, closed airgap egress)
- **Served model name:** `ergo`

See [STAGING_RUNBOOK.md](STAGING_RUNBOOK.md) for the staged bring-up and cutover procedure.

## Configuration Arms

| File | Role | MoE Backend | All2All / AllReduce & Batching |
|---|---|---|---|
| [tinfoil-config.yml](tinfoil-config.yml) | **Arm B (v0.2.0 Active Release)** | `deep_gemm_mega_moe` | MegaMoE-managed dispatch/combine + FlashInfer TRT-LLM allreduce (`VLLM_ALLREDUCE_USE_FLASHINFER=1`), `max_num_seqs=128`, `max_num_batched_tokens=16384`, `gpu_memory_utilization=0.92`, DSpark `k=5` |
| [configs/arm-a-deepgemm.yml](configs/arm-a-deepgemm.yml) | **Arm A (v0.1.0 CC-Safe Baseline)** | `deep_gemm` | `--all2all-backend allgather_reducescatter`, pure NCCL allreduce (`VLLM_ALLREDUCE_USE_FLASHINFER=0`), `max_num_seqs=64`, `max_num_batched_tokens=8192`, `gpu_memory_utilization=0.90`, DSpark `k=3` |
| [configs/arm-a2-marlin.yml](configs/arm-a2-marlin.yml) | **Arm A2 (Zero-JIT Fallback)** | `marlin` | `--all2all-backend allgather_reducescatter`, pure NCCL allreduce (`VLLM_ALLREDUCE_USE_FLASHINFER=0`), `max_num_seqs=64`, `max_num_batched_tokens=8192`, `gpu_memory_utilization=0.90`, DSpark `k=3` |
| [configs/arm-b-megamoe.yml](configs/arm-b-megamoe.yml) | **Arm B (Mirrored Reference)** | `deep_gemm_mega_moe` | Identical to `tinfoil-config.yml` (`v0.2.0`) |

See [CHANGES.md](CHANGES.md) for the full confidential-compute rationale and exact diff against upstream `Ergo.yaml`, plus the day-0 dependency cooldown authorization.

## Authentication & Security Posture

- Releases declare required `VLLM_API_KEY` and `METRICS_API_KEY` workload secrets.
- Native vLLM bearer authentication protects `/v1/models`, `/v1/chat/completions`, and `/v1/responses`.
- [`maple_metrics_auth.py`](maple_metrics_auth.py) (stdlib-only pure ASGI middleware, installed by [`scripts/install_metrics_auth.py`](scripts/install_metrics_auth.py)) requires `METRICS_API_KEY` on every path spelling under `/metrics` and passes all other scopes untouched. `VLLM_USE_RUST_FRONTEND=0` is enforced so the Python middleware always runs, and `METRICS_API_KEY` also protects the built-in guest endpoints `/.well-known/tinfoil-metrics` and `/.well-known/metrics`.
- [`scripts/patch_kv_cache_zeroing.py`](scripts/patch_kv_cache_zeroing.py) patches `vllm/v1/kv_cache_interface.py` at build time (ported from `tinfoilsh/inference`) so every newly allocated KV cache block is zeroed unconditionally across all pools.
- The Tinfoil shim (`upstream-port: 8001`, `authenticated: false`) exposes only `/v1/chat/completions`, `/v1/models`, `/v1/responses`, `/health`, and `/metrics`. `/tokenize` and `/v1/messages` are not exposed.
- Closed airgap networking (no `networks` / `cvm-network` / egress allowlist), `read_only: true`, `ENV PYTHONNOUSERSITE=1`, no `cvm_admin`, no `--trust-remote-code`, `HF_HUB_OFFLINE=1`, `FLASHINFER_NO_DOWNLOAD=1`.

## Local Validation

```bash
# Run unit tests (metrics guard, Dockerfile pins, CC invariants, placeholder/release modes)
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v

# Pre-Modelwrap validation (explicitly allows REPLACE_AFTER_MODELWRAP_* placeholders)
python3 check_config.py --allow-placeholders --config tinfoil-config.yml
python3 check_config.py --allow-placeholders --config configs/arm-a2-marlin.yml
python3 check_config.py --allow-placeholders --config configs/arm-b-megamoe.yml

# Strict release validation (rejects placeholders)
python3 check_config.py --config tinfoil-config.yml
python3 check_config.py --config configs/arm-a-deepgemm.yml
python3 check_config.py --config configs/arm-a2-marlin.yml
python3 check_config.py --config configs/arm-b-megamoe.yml
python3 check_config.py --require-pinned-image --config tinfoil-config.yml
```

## Release & Attestation Verification

The source `tinfoil-config.yml` names `ghcr.io/mapleprivacylabs/inference-ergo:build-required`. Running the **Tinfoil Release** workflow (`tinfoil-release.yml`) builds the reproducible image (`SOURCE_DATE_EPOCH=0`), pushes it to GHCR, pins its exact `@sha256:` digest on a release-only commit, tags `vX.Y.Z`, and triggers **Tinfoil Release - Publish** (`tinfoil-release-publish.yml`) to measure, attest, and publish the release via `tinfoilsh/measure-image-action`.

To verify a published release, inspect `tinfoil-config.yml` at the release tag (checking both weight revisions, Modelwrap tuples, container image digest, and CC env/CLI flags), verify the GitHub/Sigstore attestation against `MaplePrivacyLabs/inference-ergo` and the release tag, and verify the endpoint against the exact published measurement digest.
