# Ergo Dedicated Staging & Cutover Runbook (`titanium-5` / `i03`)

This runbook covers zero-downtime preparation, Modelwrap packing, staged bring-up (Arm A → Arm A2 fallback → Arm B perf A/B), OpenSecret backend/attestation wiring, and mandatory driver `595.71.05` observability on Maple's dedicated 8× NVIDIA B300 Tinfoil node (`titanium-5` / `i03.tfinf.maple.ai`, UUID `3d713686-a7d6-443a-b8ab-abe1cdc047a1`).

> **CRITICAL AVAILABILITY WARNING — NO SHARED FALLBACK FOR ERGO:**
> Unlike Kimi (which seamlessly falls back to Tinfoil's shared fleet during node faults), **Amazon-FMR/Ergo has NO shared-Tinfoil fallback**. On `cvmimage v0.14.17` with NVIDIA driver `595.71.05`, `i03` experienced two fatal all-GPU-loss events (Nov 21 and Nov 30 03:53 UTC) and all three B300 nodes experienced 300s RPC stalls (Nov 25/27/29). External synthetic generation probing and pre-restart diagnostic capture (Section 5) are **mandatory** before routing production traffic.

---

## Phase 1: Zero-Downtime Traffic Shift of Kimi Off `titanium-5`

`titanium-5` (`i03`) currently serves stock Kimi `v0.2.5` at 99% dedicated / 1% shared Tinfoil. Shift Kimi 100% onto shared Tinfoil before repurposing `titanium-5`:

1. **Shift Kimi routing weight to 100% shared Tinfoil:**
   - Edit `Maple/services/opensecret/src/provider_registry.rs` (lines `204-219`): change Kimi routing weights from `99` (`maple-i03`) / `1` (shared Tinfoil) to `0` (`maple-i03`) / `100` (shared Tinfoil).
   - Deploy the OpenSecret config change and confirm Kimi requests succeed via shared Tinfoil.
2. **Verify `i03` is fully drained:**
   - Query `https://i03.tfinf.maple.ai/metrics` (with `Authorization: Bearer <METRICS_API_KEY>`) and `https://i03.tfinf.maple.ai/.well-known/tinfoil-metrics` until `vllm:num_requests_running == 0` and `vllm:num_requests_waiting == 0` for at least 5 minutes.
3. **Record rollback snapshot:**
   - Note the currently deployed Kimi release digest/tag (`MaplePrivacyLabs/inference-kimi-k3-1-pro` `v0.2.5`, pinned in `Maple/services/opensecret/src/maple_inference.rs:199-208`) so `titanium-5` can be reverted in one deploy if needed.

---

## Phase 2: Disk Budget Check & Modelwrap Packing on `titanium-5`

Do **not** embed any secrets, tokens, or private keys in configs or logs. Both Ergo HF repositories are public and ungated (`gated: false`).

1. **Check host disk capacity:**
   - `titanium-5` is contracted with `15.2 TB` NVMe host disk (not reported by the Tinfoil HTTP API; confirm free space via host/Tinfoil operator tooling).
   - **Size budget:**
     - `Amazon-FMR/Ergo-mxfp8@badd2eca7a6b08fac13d11766c3b207084f7737c`: `1,167,266,164,621` B (`~1.17 TB` / `1,087 GiB`)
     - `Amazon-FMR/Ergo-dspark@dd6ea892381880c614a3b6167efb37ebd6dc781f`: `6,476,228,114` B (`~6.48 GB` / `6.03 GiB`)
     - Combined pack footprint: `~1.18 TB` final (~`2.4 TB` peak during packing if downloading + wrapping on the same volume).
   - `titanium-5` has previously held two `1.56 TB` packs simultaneously, so packing Ergo alongside the existing Kimi pack is expected to fit; if free disk is below `3.5 TB`, prune stale unused packs first (keeping Kimi's pack if fast rollback is desired and space permits).
2. **Generate Modelwrap packs for both pinned revisions:**
   - Pack target model: `Amazon-FMR/Ergo-mxfp8` at exact commit `badd2eca7a6b08fac13d11766c3b207084f7737c` (schema `1`).
   - Pack draft model: `Amazon-FMR/Ergo-dspark` at exact commit `dd6ea892381880c614a3b6167efb37ebd6dc781f` (schema `1`).
   - Record the exact output tuples (`<64-hex-root>_<bytes>_<uuid>`) and verify `schema: 1` for both.
3. **Substitute placeholders in this repository:**
   - Replace all four placeholder tokens across `tinfoil-config.yml`, `configs/arm-a2-marlin.yml`, and `configs/arm-b-megamoe.yml`:
     - `REPLACE_AFTER_MODELWRAP_ERGO_MXFP8_HASH_BYTES_UUID` → `<target_mpk_tuple>`
     - `REPLACE_AFTER_MODELWRAP_ERGO_MXFP8_HASH` → `<target_64_hex_root>`
     - `REPLACE_AFTER_MODELWRAP_ERGO_DSPARK_HASH_BYTES_UUID` → `<dspark_mpk_tuple>`
     - `REPLACE_AFTER_MODELWRAP_ERGO_DSPARK_HASH` → `<dspark_64_hex_root>`
   - Remove `--allow-placeholders` from `.github/workflows/ci.yml`.
   - Run strict local validation before committing:
     ```bash
     PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v
     python3 check_config.py --config tinfoil-config.yml
     python3 check_config.py --config configs/arm-a2-marlin.yml
     python3 check_config.py --config configs/arm-b-megamoe.yml
     ```

---

## Phase 3: Build, Attest, and Staged Bring-Up (Arm A → Arm A2 → Arm B)

### 3.1 Create Repo & Cut `v0.1.0` (Arm A — CC-Safe Default)

1. Create `MaplePrivacyLabs/inference-ergo` on GitHub and push `main` (after Phase 2 placeholder substitution).
2. **Confirm the Validate (`ci.yml`) workflow succeeds on `main`:**
   - The workflow automatically reclaims `ubuntu-latest` runner disk before building the ~`9.97 GB` compressed image, verifies `install_metrics_auth.py` (confirming the exact `version("vllm")` log line), and verifies `patch_kv_cache_zeroing.py` cleanly patches `vllm/v1/kv_cache_interface.py`.
   - Note: `shm_size` is deliberately omitted from `tinfoil-config.yml` because `cvmimage v0.14.17` (`tinfoil/internal/containers/containers.go:521-528,748-758`) defaults `/dev/shm` to 50% of CVM RAM (`256 GiB`), not Docker's 64 MB default.
3. Dispatch **Tinfoil Release** (`tinfoil-release.yml`) with `version: v0.1.0`:
   - Reclaims runner disk, builds reproducibly with `SOURCE_DATE_EPOCH=0`, pushes `ghcr.io/mapleprivacylabs/inference-ergo:0.1.0`, pins the exact `@sha256:` digest in `tinfoil-config.yml`, tags `v0.1.0`, and automatically dispatches **Tinfoil Release - Publish** (`tinfoil-release-publish.yml`) to measure, attest, and publish.
4. Deploy `v0.1.0` to `titanium-5` with required workload secrets `VLLM_API_KEY` and `METRICS_API_KEY` configured in Tinfoil's secret store.

### 3.2 Arm A Bring-Up Verification Gates

1. **Boot & readiness monitoring:**
   - Monitor `/.well-known/tinfoil-boot-stages`, `/.well-known/tinfoil-containers`, and `/.well-known/tinfoil-attestation`.
   - Cold start sequence: Modelwrap dm-verity mount → `fastsafetensors` load (`~1.17 TB`) → DeepGEMM SM103 JIT into `/root/.cache/deep_gemm` → FlashInfer cubin load → CUDA graph capture (`1..4096`). Budget `25–60 min` on first cold boot (`start_period: 120m`, `VLLM_ENGINE_READY_TIMEOUT_S: 3600`).
2. **Security, metrics parity, & endpoint surface check:**
   - `GET /health` (unauthenticated) → `200 OK`
   - `GET /metrics` (no header / wrong bearer) → `401 {"error":"Unauthorized"}`
   - `GET /metrics`, `GET /.well-known/tinfoil-metrics`, and `GET /.well-known/metrics` (`Authorization: Bearer <METRICS_API_KEY>`) → `200 OK` Prometheus text (confirming 100% metrics parity with Kimi `v0.2.5`)
   - `GET /v1/models` (no header) → `401`
   - `GET /v1/models` (`Authorization: Bearer <VLLM_API_KEY>`) → `200 OK` containing `"id": "ergo"`
   - `POST /tokenize` and `POST /v1/messages` → `404` (blocked at shim)
3. **Functional, SM103 FP8 prefill soak, and quality checks (before any traffic or Arm B testing):**
   - Streaming & non-streaming `/v1/chat/completions` and `/v1/responses`.
   - `developer` role message handling (Ergo's native `chat_template.jinja` maps `developer` → `System`).
   - Tool-calling (`--tool-call-parser ergo`, `--tool-strict-level function`) and reasoning (`--reasoning-parser ergo`) output parsing.
   - Verify DSpark speculative decoding is active and check mean accepted tokens per step in `/metrics`.
   - **SM103 FP8 prefill soak (`FlashInfer#9700`/`#9728`):** Run concurrent long-context FP8 prefill requests (`64k–256k+` prompts across multiple simultaneous streams) to confirm zero tile-scheduler hangs, NaN/garbage outputs, or SM103 FP8 kernel faults under CC-On (`flashinfer-python==0.7.6` carries static tile scheduler fix `ceb7af3`).
   - **Long-context exact-recall & concurrency soak:** Run long-context exact-recall benchmark (target: 100% recall, analogous to Kimi's 90/90 check) + multi-concurrency soak (`12–48` concurrent sessions, 90%+ prefix cache hit rate) and record baseline TTFT, ITL, aggregate tok/s, and `/root` tmpfs usage.
   - **DSpark `k` sweep (`k=0 → 3 → 5 → 8`):** Once `k=3` passes bring-up and recall checks, optionally sweep `num_speculative_tokens` across `0` (baseline without draft), `3`, `5`, and `8` (upstream `Ergo.yaml` `b300_tp8` value) to find the CC throughput/latency optimum on `titanium-5`, always keeping `max(cudagraph_capture_sizes) >= max_num_seqs * (1 + k)` (and including `max_num_seqs * (1 + k)` explicitly; e.g., `64 * 9 = 576` when testing `k=8`).

### 3.3 Arm A2 Fallback Trigger (`configs/arm-a2-marlin.yml`)

Switch to **Arm A2** (`--moe-backend marlin`, zero DeepGEMM JIT) if Arm A encounters any of:
- DeepGEMM SM103 JIT compilation failure, missing CUDA header/toolchain issue, or timeout inside the airgapped CVM.
- Repeated CUDA illegal memory access / Xid fault isolated to DeepGEMM grouped MoE kernels.

Procedure: copy `configs/arm-a2-marlin.yml` into `tinfoil-config.yml` (preserving the real Modelwrap tuples), update `check_config.py`'s default variant for `tinfoil-config.yml` to `arm-a2`, cut `v0.1.1`, and re-run Section 3.2 gates.

### 3.4 Arm B Perf A/B (`configs/arm-b-megamoe.yml`)

Evaluate **Arm B** (`--moe-backend deep_gemm_mega_moe` + `VLLM_ALLREDUCE_USE_FLASHINFER=1` / `VLLM_FLASHINFER_ALLREDUCE_BACKEND=trtllm`) **only after** Arm A has passed all Section 3.2 gates:

1. Promote `configs/arm-b-megamoe.yml` into `tinfoil-config.yml` (with real Modelwrap tuples), adjust `check_config.py` default variant to `arm-b`, and cut `v0.2.0`.
2. Verify clean boot under CC-On (specifically qualifying cross-GPU TMA 1D peer load/store and `st_rel_sys`/`ld_acq_sys` over encrypted Blackwell MPT NVLink P2P inside `deep_gemm_mega_moe` dispatch/combine — note `deep_gemm_mega_moe` uses zero NVLS multicast).
3. Run the identical SM103 FP8 prefill soak, exact-recall suite, concurrency soak, and DSpark `k` sweep (`k=0 → 3 → 5 → 8`, maintaining `cudagraph_capture_sizes >= max_num_seqs * (1 + k)`) from Section 3.2 and compare TTFT, ITL, aggregate tok/s, and stability against Arm A.
4. **Immediate rollback rule:** If Arm B exhibits any CUDA/NCCL error, RPC stall, memory leak, or recall regression, revert `tinfoil-config.yml` to Arm A (`v0.1.0`) immediately.

---

## Phase 4: OpenSecret Backend & Attestation Wiring (Before Routing User Traffic)

Do not route end-user traffic until these downstream changes are reviewed, deployed, and verified:

1. **Attestation pinning (`Maple/services/opensecret/src/maple_inference.rs`):**
   - Add an `ergo` deployment entry (mirroring Kimi at lines `199-208`) pointing to `MaplePrivacyLabs/inference-ergo` and pinning the exact verified release measurement digest from Phase 3.
2. **Provider registry (`Maple/services/opensecret/src/provider_registry.rs`):**
   - Register the `ergo` provider pointing to `i03.tfinf.maple.ai` (Nitro enclave loopback proxy `127.0.0.44:443` → Nitro VSOCK CID `3`, port `8052`, mirroring `maple-i03` at lines `204-219`).
   - Verify OpenSecret request/response translation for `ergo` (tool calls, reasoning content, usage fields, `developer` role).
3. **Infrastructure / Nitro proxy (`os-deploy`):**
   - Confirm `127.0.0.44:443` → CID `3` port `8052` forwarding and `VLLM_API_KEY` / `METRICS_API_KEY` secret references remain valid for `i03.tfinf.maple.ai`.
4. **Canary rollout:**
   - Route internal test accounts first, verify end-to-end attestation + streaming + tool calling + metrics dashboards, then enable user traffic.

---

## Phase 5: Driver `595.71.05` Observability, Alerting & Incident Recovery

Because **Ergo has no shared-Tinfoil fallback**, single-node fault detection and clean evidence capture are mandatory:

1. **External synthetic generation probe (required — do NOT rely solely on `/health`):**
   - During the Nov 21 `i03` engine death, `inference-sidecar` (PID 1 on `:8001`) stayed alive returning HTTP `502` empty body while the wedged `vllm serve` child on `127.0.0.1:18001` never exited, preventing Docker auto-restart.
   - Run an external synthetic probe every **60 seconds** sending a minimal `POST /v1/chat/completions` (`model: "ergo"`, `max_tokens: 1`, `temperature: 0`, `30s` timeout) using `VLLM_API_KEY`.
   - Page on-call immediately on **3 consecutive probe failures** or sustained `500`/`502`/`503` responses, OR if `vllm:e2e_request_latency_seconds` / `vllm:time_per_output_token_seconds` stalls for >`120s` while `vllm:num_requests_running > 0` (catches 300s driver `595.71.05` RPC stalls).
2. **Pre-restart diagnostic capture (ALWAYS run before rebooting `titanium-5`):**
   - Capture and timestamp all five endpoints before issuing any container or CVM restart:
     - `GET https://i03.tfinf.maple.ai/.well-known/tinfoil-metrics` (with `METRICS_API_KEY`)
     - `GET https://i03.tfinf.maple.ai/.well-known/tinfoil-containers`
     - `GET https://i03.tfinf.maple.ai/.well-known/tinfoil-boot-stages`
     - `GET https://i03.tfinf.maple.ai/.well-known/tinfoil-attestation`
     - `GET https://i03.tfinf.maple.ai/metrics` (with `METRICS_API_KEY`)
   - Archive outputs under `code-docs` incident evidence so Tinfoil / NVIDIA can correlate Xid / GPU-loss / RPC-stall signatures on driver `595.71.05`.
3. **Emergency rollback to Kimi `v0.2.5` (if staging is aborted):**
   - Redeploy `MaplePrivacyLabs/inference-kimi-k3-1-pro` tag `v0.2.5` to `titanium-5`.
   - Wait for Kimi `/health` `200 OK` and synthetic completion pass.
   - Restore `provider_registry.rs` Kimi weights back to `99` (`maple-i03`) / `1` (shared Tinfoil).
