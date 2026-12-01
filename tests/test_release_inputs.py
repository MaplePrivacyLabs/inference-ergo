"""Validate Dockerfile pins, CC invariants, placeholder vs release modes, and all three arms."""

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import check_config  # noqa: E402

ACTIVE_CONFIG = (ROOT / "tinfoil-config.yml").read_text()
ARM_A = (ROOT / "configs" / "arm-a-deepgemm.yml").read_text()
ARM_A2 = (ROOT / "configs" / "arm-a2-marlin.yml").read_text()
ARM_B = (ROOT / "configs" / "arm-b-megamoe.yml").read_text()

TARGET_HASH = "b33575d489873f556998a3f4876feb558f8f8b6ab4740a123d8b5cfdfcd85125"
DSPARK_HASH = "8573212d0331f05ac87d8e3bd83f82967b0901d40b58a4e7d997cdac6c2967f4"
TARGET_MPK = f"{TARGET_HASH}_1167266316288_29df18d0-d482-558e-882a-8ec02d7fb020"
DSPARK_MPK = f"{DSPARK_HASH}_6476242944_08419352-342f-570a-9c2d-8a2eb5579c0e"


def with_placeholders(text: str) -> str:
    return (
        text.replace(TARGET_MPK, check_config.TARGET_MPK_PLACEHOLDER)
        .replace(TARGET_HASH, check_config.TARGET_HASH_PLACEHOLDER)
        .replace(DSPARK_MPK, check_config.DSPARK_MPK_PLACEHOLDER)
        .replace(DSPARK_HASH, check_config.DSPARK_HASH_PLACEHOLDER)
    )


def with_pinned_image(text: str) -> str:
    return text.replace(
        check_config.IMAGE_TEMPLATE_LINE,
        f'  image: "{check_config.IMAGE}@sha256:{"a" * 64}" # v0.2.0\n',
    )


ACTIVE_RELEASE = with_pinned_image(ACTIVE_CONFIG)
ARM_A_RELEASE = with_pinned_image(ARM_A)
ARM_A2_RELEASE = with_pinned_image(ARM_A2)
ARM_B_RELEASE = with_pinned_image(ARM_B)


class DockerfileAndBuildInputs(unittest.TestCase):
    def test_dockerfile_pins_verified_vllm_and_sidecar_digests(self):
        dockerfile = (ROOT / "Dockerfile").read_text()
        self.assertIn(f"ARG VLLM_BASE_IMAGE={check_config.UPSTREAM_VLLM_IMAGE}", dockerfile)
        self.assertIn(f"ARG SIDECAR_IMAGE={check_config.SIDECAR_IMAGE}", dockerfile)
        self.assertIn("PYTHONNOUSERSITE=1", dockerfile)
        self.assertIn("python3 -B /tmp/install_metrics_auth.py", dockerfile)
        self.assertIn("python3 -B /tmp/patch_kv_cache_zeroing.py", dockerfile)
        self.assertIn(
            "COPY --from=sidecar /inference-sidecar /opt/tinfoil/inference-sidecar",
            dockerfile,
        )
        self.assertIn(
            'ENTRYPOINT ["/opt/tinfoil/inference-sidecar", "vllm", "serve"]',
            dockerfile,
        )

    def test_dockerignore_keeps_context_minimal(self):
        ignore = (ROOT / ".dockerignore").read_text().split()
        self.assertEqual(
            ignore,
            [
                "**",
                "!Dockerfile",
                "!maple_metrics_auth.py",
                "!scripts/",
                "!scripts/install_metrics_auth.py",
                "!scripts/patch_kv_cache_zeroing.py",
            ],
        )

    def test_installer_pins_verified_vllm_commit_prefix(self):
        installer = (ROOT / "scripts" / "install_metrics_auth.py").read_text()
        self.assertIn('EXPECTED_VLLM_COMMIT_PREFIX = "7fd7b0f"', installer)

    def test_no_kimi_remnants_in_runtime_and_workflow_files(self):
        files = [
            ROOT / "Dockerfile",
            ROOT / "tinfoil-config.yml",
            ROOT / "configs" / "arm-a-deepgemm.yml",
            ROOT / "configs" / "arm-a2-marlin.yml",
            ROOT / "configs" / "arm-b-megamoe.yml",
            ROOT / "maple_metrics_auth.py",
            ROOT / "scripts" / "install_metrics_auth.py",
            ROOT / "scripts" / "patch_kv_cache_zeroing.py",
            ROOT / "check_config.py",
            ROOT / ".github" / "workflows" / "ci.yml",
            ROOT / ".github" / "workflows" / "tinfoil-release.yml",
            ROOT / ".github" / "workflows" / "tinfoil-release-publish.yml",
        ]
        for path in files:
            text = path.read_text().lower()
            for forbidden in ("kimi", "penclaw", "deepseek"):
                with self.subTest(path=path.name, forbidden=forbidden):
                    self.assertNotIn(forbidden, text)


class PlaceholderAndReleaseModes(unittest.TestCase):
    def test_active_config_matches_arm_b_and_variant_detection(self):
        self.assertEqual(ACTIVE_CONFIG, ARM_B)
        self.assertEqual(check_config.detect_variant(ROOT / "tinfoil-config.yml"), "arm-b")
        self.assertEqual(
            check_config.detect_variant(ROOT / "configs" / "arm-a-deepgemm.yml"), "arm-a"
        )
        self.assertEqual(
            check_config.detect_variant(ROOT / "configs" / "arm-a2-marlin.yml"), "arm-a2"
        )
        self.assertEqual(
            check_config.detect_variant(ROOT / "configs" / "arm-b-megamoe.yml"), "arm-b"
        )

    def test_committed_arms_pass_strict_mode_without_placeholders(self):
        check_config.check(ACTIVE_CONFIG)
        check_config.check(ARM_A, variant="arm-a")
        check_config.check(ARM_A2, variant="arm-a2")
        check_config.check(ARM_B, variant="arm-b")
        check_config.check(ACTIVE_RELEASE, require_pinned_image=True)
        check_config.check(ARM_A_RELEASE, require_pinned_image=True, variant="arm-a")
        check_config.check(ARM_A2_RELEASE, require_pinned_image=True, variant="arm-a2")
        check_config.check(ARM_B_RELEASE, require_pinned_image=True, variant="arm-b")

    def test_placeholders_are_allowed_only_with_flag_and_never_on_release(self):
        for text, variant in (
            (ACTIVE_CONFIG, "arm-b"),
            (ARM_A, "arm-a"),
            (ARM_A2, "arm-a2"),
            (ARM_B, "arm-b"),
        ):
            placeholder_cfg = with_placeholders(text)
            with self.subTest(variant=variant):
                check_config.check(placeholder_cfg, allow_placeholders=True, variant=variant)
                with self.assertRaises(ValueError):
                    check_config.check(placeholder_cfg, variant=variant)
                with self.assertRaises(ValueError):
                    check_config.check(
                        with_pinned_image(placeholder_cfg),
                        require_pinned_image=True,
                        allow_placeholders=True,
                        variant=variant,
                    )

    def test_unpinned_source_fails_when_pinned_image_is_required(self):
        with self.assertRaises(ValueError):
            check_config.check(ACTIVE_CONFIG, require_pinned_image=True)
        with self.assertRaises(ValueError):
            check_config.check(ARM_A, require_pinned_image=True, variant="arm-a")

    def test_foreign_image_is_refused(self):
        foreign = ACTIVE_RELEASE.replace(check_config.IMAGE, "ghcr.io/example/other")
        with self.assertRaises(ValueError):
            check_config.check(foreign, require_pinned_image=True)

    def test_mpk_and_model_path_mismatch_is_refused(self):
        bad = ACTIVE_RELEASE.replace(
            f"/tinfoil/mpk/mpk-{TARGET_HASH}",
            f"/tinfoil/mpk/mpk-{'9' * 64}",
        )
        with self.assertRaises(ValueError):
            check_config.check(bad, require_pinned_image=True)

        bad_draft = ACTIVE_RELEASE.replace(
            f"/tinfoil/mpk/mpk-{DSPARK_HASH}",
            f"/tinfoil/mpk/mpk-{'8' * 64}",
        )
        with self.assertRaises(ValueError):
            check_config.check(bad_draft, require_pinned_image=True)


class ConfidentialComputeInvariants(unittest.TestCase):
    def test_cc_security_and_runtime_violations_are_refused(self):
        violations = [
            # Security / egress / privilege violations
            ("  read_only: true\n", "  read_only: true\n  cvm_admin: true\n"),
            ("  read_only: true\n", "  read_only: false\n"),
            ("cvm-version: 0.14.17\n", "cvm-version: 0.14.17\nnetworks:\n  egress: open\n"),
            ("  - /metrics\n", "  - /metrics\n  - /tokenize\n"),
            ("  - /metrics\n", "  - /metrics\n  - /v1/messages\n"),
            ("  authenticated: false\n", "  authenticated: true\n"),
            ("  - --load-format\n", "  - --trust-remote-code\n  - --load-format\n"),
            ("  - VLLM_USE_RUST_FRONTEND: '0'\n", "  - VLLM_USE_RUST_FRONTEND: '1'\n"),
            ("  - METRICS_API_KEY\n", ""),
            # CC GPU / NCCL / UVA / symm_mem / airgap violations
            ("  - VLLM_CONFIDENTIAL_COMPUTE: '1'\n", "  - VLLM_CONFIDENTIAL_COMPUTE: '0'\n"),
            ("  - VLLM_DISABLE_UVA: '1'\n", "  - VLLM_DISABLE_UVA: '0'\n"),
            ("  - NCCL_NVLS_ENABLE: '0'\n", "  - NCCL_NVLS_ENABLE: '1'\n"),
            ("  - VLLM_ALLREDUCE_USE_SYMM_MEM: '0'\n", "  - VLLM_ALLREDUCE_USE_SYMM_MEM: '1'\n"),
            ("  - VLLM_USE_NCCL_SYMM_MEM: '0'\n", "  - VLLM_USE_NCCL_SYMM_MEM: '1'\n"),
            (
                "  - VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC: '0'\n",
                "  - VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC: '1'\n",
            ),
            ("  - VLLM_ENABLE_GEMM_RS: '0'\n", "  - VLLM_ENABLE_GEMM_RS: '1'\n"),
            ("  - HF_HUB_OFFLINE: '1'\n", "  - HF_HUB_OFFLINE: '0'\n"),
            ("  - FLASHINFER_NO_DOWNLOAD: '1'\n", "  - FLASHINFER_NO_DOWNLOAD: '0'\n"),
            (
                "  - PYTORCH_CUDA_ALLOC_CONF: expandable_segments:False\n",
                "  - PYTORCH_CUDA_ALLOC_CONF: expandable_segments:True\n",
            ),
            # Arm A all2all auto-selection trap
            ("  - --all2all-backend\n  - allgather_reducescatter\n", ""),
            (
                "  - --all2all-backend\n  - allgather_reducescatter\n",
                "  - --all2all-backend\n  - flashinfer_nvlink_one_sided\n",
            ),
            # Explicit enable_adaptive_verification: false required (vLLM #54011)
            (
                '"enable_adaptive_verification":false}',
                '"enable_adaptive_verification":true}',
            ),
            (
                ',"enable_adaptive_verification":false}',
                "}",
            ),
            # Explicit pass_config.fuse_allreduce_rms: false required
            (
                '"pass_config":{"fuse_allreduce_rms":false},',
                '"pass_config":{"fuse_allreduce_rms":true},',
            ),
            (
                '"pass_config":{"fuse_allreduce_rms":false},',
                "",
            ),
            # Do not shrink cvmimage v0.14.17's 256 GiB /dev/shm default
            (
                "  gpus: all\n",
                "  gpus: all\n  shm_size: 16g\n",
            ),
            # CUDA graph capture coverage too small for max_num_seqs*(1+k)=256
            (
                "[1,2,4,8,16,24,32,48,64,96,128,192,256,384,512,768,1024,1536,2048,4096]",
                "[1,2,4,8,16,24,32,48,64,96,128,192]",
            ),
            # Wrong repo commit
            (
                "badd2eca7a6b08fac13d11766c3b207084f7737c",
                "0000000000000000000000000000000000000000",
            ),
            # Wrong GPU count
            ("gpus: 8\n", "gpus: 4\n"),
        ]
        for before, after in violations:
            with self.subTest(after=after):
                self.assertIn(before, ARM_A_RELEASE)
                with self.assertRaises(ValueError):
                    check_config.check(
                        ARM_A_RELEASE.replace(before, after),
                        require_pinned_image=True,
                        variant="arm-a",
                    )

    def test_arm_b_rejects_explicit_all2all_backend_and_undersized_cudagraphs(self):
        bad_arm_b = ACTIVE_RELEASE.replace(
            "  - deep_gemm_mega_moe\n",
            "  - deep_gemm_mega_moe\n  - --all2all-backend\n  - allgather_reducescatter\n",
        )
        with self.assertRaises(ValueError):
            check_config.check(bad_arm_b, require_pinned_image=True, variant="arm-b")

        # CUDA graph capture coverage too small for Arm B max_num_seqs*(1+k)=128*6=768
        undersized = ACTIVE_RELEASE.replace(
            "[1,2,4,8,16,24,32,48,64,96,128,192,256,384,512,768,1024,1536,2048,4096]",
            "[1,2,4,8,16,24,32,48,64,96,128,192,256,384,512]",
        )
        with self.assertRaises(ValueError):
            check_config.check(undersized, require_pinned_image=True, variant="arm-b")

        # Arm B must keep FlashInfer TRT-LLM allreduce and CC-safe env guards
        no_trtllm = ACTIVE_RELEASE.replace(
            "  - VLLM_FLASHINFER_ALLREDUCE_BACKEND: trtllm\n",
            "",
        )
        with self.assertRaises(ValueError):
            check_config.check(no_trtllm, require_pinned_image=True, variant="arm-b")

        wrong_k = ACTIVE_RELEASE.replace(
            '"num_speculative_tokens":5',
            '"num_speculative_tokens":3',
        )
        with self.assertRaises(ValueError):
            check_config.check(wrong_k, require_pinned_image=True, variant="arm-b")

    def test_workflows_enforce_strict_mode_and_reclaim_disk(self):
        ci_wf = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
        release_wf = (ROOT / ".github" / "workflows" / "tinfoil-release.yml").read_text()
        publish_wf = (
            ROOT / ".github" / "workflows" / "tinfoil-release-publish.yml"
        ).read_text()
        for wf in (ci_wf, release_wf, publish_wf):
            self.assertNotIn("--allow-placeholders", wf)
        for wf in (release_wf, publish_wf):
            self.assertIn("python3 check_config.py --require-pinned-image", wf)
            self.assertNotIn("inference-kimi", wf)
        for wf in (ci_wf, release_wf):
            self.assertIn("Reclaim runner disk for the vLLM image", wf)
            self.assertIn("docker system prune --all --force", wf)
        self.assertIn("ghcr.io/mapleprivacylabs/inference-ergo@", release_wf)
        self.assertEqual(
            re.findall(r"SOURCE_DATE_EPOCH:\s*(\S+)", release_wf),
            ["0"],
        )

    def test_metrics_parity_across_all_three_arms(self):
        for name, text in (
            ("active", ACTIVE_CONFIG),
            ("arm-a", ARM_A),
            ("arm-a2", ARM_A2),
            ("arm-b", ARM_B),
        ):
            with self.subTest(arm=name):
                self.assertIn("  - METRICS_API_KEY\n", text)
                self.assertIn("  - VLLM_USE_RUST_FRONTEND: '0'\n", text)
                self.assertIn("  - --enable-prompt-tokens-details\n", text)
                self.assertIn("  - --enable-force-include-usage\n", text)
                self.assertIn(
                    "  - --middleware\n  - maple_metrics_auth.MetricsAuthMiddleware\n",
                    text,
                )
                self.assertIn("  - /metrics\n", text)
                self.assertNotIn("shm_size", text)


if __name__ == "__main__":
    unittest.main()
