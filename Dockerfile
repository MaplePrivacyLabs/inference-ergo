# syntax=docker/dockerfile:1.6
# Reproducible (SOURCE_DATE_EPOCH=0) Tinfoil confidential-compute image for
# Amazon-FMR/Ergo-mxfp8 + Amazon-FMR/Ergo-dspark on 8x NVIDIA B300 (SM103).
#
# Base image notes (verified from OCI manifest + build history):
# - vllm/vllm-openai:amazon-fmr-ergo (linux/amd64) built from vLLM commit
#   7fd7b0f9381ec3f4582b0e756eeffe720b6ce6be (CUDA 13.2.1, Python 3.14,
#   NCCL 2.31.2, flashinfer-python 0.7.6 with SM103 static tile scheduler
#   fix ceb7af3, and pre-baked FlashInfer cubins from `flashinfer download-kernels`).
# - DeepGEMM (Inferact/DeepGEMM@0739d45809f477caf064297bdde4e058fc120847)
#   JIT-compiles SM103 kernels at runtime into DG_JIT_CACHE_DIR under the
#   writable /root tmpfs (40 GiB) with zero egress required. For zero-JIT
#   fallback, deploy configs/arm-a2-marlin.yml.
# - Layers Tinfoil's static inference-sidecar (v0.0.1) at /opt/tinfoil/inference-sidecar,
#   Maple's stdlib-only /metrics bearer guard (maple_metrics_auth.py), and Tinfoil's
#   unconditional KV cache block-zeroing patch (patch_kv_cache_zeroing.py).
ARG VLLM_BASE_IMAGE=vllm/vllm-openai:amazon-fmr-ergo@sha256:ff45b54f0a0b04ff40c4d7f114dffe4110003767d275907331e310dab360ed37
ARG SIDECAR_IMAGE=ghcr.io/tinfoilsh/inference-sidecar@sha256:65ce23d6560c46a1e8614ede187fcbf9798b267aa33878905b4872404787f47d

FROM ${SIDECAR_IMAGE} AS sidecar
FROM ${VLLM_BASE_IMAGE}

# /root is a writable exec tmpfs at runtime, so Python must not import
# user site-packages from it (PYTHONNOUSERSITE=1).
ENV PYTHONNOUSERSITE=1 \
    VLLM_CONFIDENTIAL_COMPUTE=1 \
    VLLM_DISABLE_UVA=1 \
    HF_HUB_OFFLINE=1 \
    FLASHINFER_NO_DOWNLOAD=1

COPY maple_metrics_auth.py scripts/install_metrics_auth.py scripts/patch_kv_cache_zeroing.py /tmp/
RUN python3 -B /tmp/install_metrics_auth.py && \
    python3 -B /tmp/patch_kv_cache_zeroing.py && \
    rm /tmp/install_metrics_auth.py /tmp/patch_kv_cache_zeroing.py /tmp/maple_metrics_auth.py

COPY --from=sidecar /inference-sidecar /opt/tinfoil/inference-sidecar
ENTRYPOINT ["/opt/tinfoil/inference-sidecar", "vllm", "serve"]
