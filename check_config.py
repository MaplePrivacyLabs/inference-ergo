"""Validate Maple's Amazon-FMR/Ergo Tinfoil configuration and CC invariants.

Uses only the Python standard library so CI and release workflows run without
installing third-party packages.

Two placeholder modes:
- Default (strict / release mode): rejects any Modelwrap placeholders. Used by
  `tinfoil-release.yml` and `tinfoil-release-publish.yml` so no un-packed
  configuration can ever be released or measured.
- `--allow-placeholders`: permits the explicit `REPLACE_AFTER_MODELWRAP_*`
  host-generated `.mpk` placeholders during pre-Modelwrap development/CI, while
  still enforcing every confidential-compute, auth, airgap, and CLI invariant.
"""

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent

IMAGE = "ghcr.io/mapleprivacylabs/inference-ergo"
UPSTREAM_VLLM_IMAGE = (
    "vllm/vllm-openai:amazon-fmr-ergo"
    "@sha256:ff45b54f0a0b04ff40c4d7f114dffe4110003767d275907331e310dab360ed37"
)
SIDECAR_IMAGE = (
    "ghcr.io/tinfoilsh/inference-sidecar"
    "@sha256:65ce23d6560c46a1e8614ede187fcbf9798b267aa33878905b4872404787f47d"
)

IMAGE_TEMPLATE_LINE = (
    f'  image: "{IMAGE}:build-required" '
    "# source template; the release workflow pins the built digest\n"
)
IMAGE_PINNED_LINE = (
    rf'  image: "{re.escape(IMAGE)}@sha256:[0-9a-f]{{64}}" '
    r"# v(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\n"
)

TARGET_REPO = "Amazon-FMR/Ergo-mxfp8@badd2eca7a6b08fac13d11766c3b207084f7737c"
DSPARK_REPO = "Amazon-FMR/Ergo-dspark@dd6ea892381880c614a3b6167efb37ebd6dc781f"

PLACEHOLDER_PREFIX = "REPLACE_AFTER_MODELWRAP_"
TARGET_MPK_PLACEHOLDER = "REPLACE_AFTER_MODELWRAP_ERGO_MXFP8_HASH_BYTES_UUID"
TARGET_HASH_PLACEHOLDER = "REPLACE_AFTER_MODELWRAP_ERGO_MXFP8_HASH"
DSPARK_MPK_PLACEHOLDER = "REPLACE_AFTER_MODELWRAP_ERGO_DSPARK_HASH_BYTES_UUID"
DSPARK_HASH_PLACEHOLDER = "REPLACE_AFTER_MODELWRAP_ERGO_DSPARK_HASH"

MPK_RE = re.compile(
    r"^(?P<hash>[0-9a-f]{64})_(?P<bytes>[1-9][0-9]*)_"
    r"(?P<uuid>[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$"
)

ALLOWED_TOP_LEVEL_KEYS = {
    "cvm-version",
    "cpus",
    "memory",
    "gpus",
    "models",
    "containers",
    "shim",
}

FORBIDDEN_CONTAINER_KEYS = {
    "cvm_admin",
    "privileged",
    "cap_drop",
    "security_opt",
    "pid",
    "devices",
    "networks",
    "ports",
}

ALLOWED_CONTAINER_KEYS = {
    "name",
    "image",
    "runtime",
    "read_only",
    "gpus",
    "restart",
    "secrets",
    "env",
    "command",
    "tmpfs",
    "healthcheck",
}

REQUIRED_COMMON_ENV = {
    "VLLM_CONFIDENTIAL_COMPUTE": "1",
    "VLLM_DISABLE_UVA": "1",
    "NCCL_NVLS_ENABLE": "0",
    "VLLM_ALLREDUCE_USE_SYMM_MEM": "0",
    "VLLM_USE_NCCL_SYMM_MEM": "0",
    "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC": "0",
    "VLLM_ENABLE_GEMM_RS": "0",
    "VLLM_ENGINE_READY_TIMEOUT_S": "3600",
    "VLLM_USE_RUST_FRONTEND": "0",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
    "PYTORCH_ALLOC_CONF": "expandable_segments:False",
    "HF_HUB_OFFLINE": "1",
    "FLASHINFER_NO_DOWNLOAD": "1",
    "VLLM_CACHE_ROOT": "/root/.cache/vllm",
    "TRITON_CACHE_DIR": "/root/.cache/triton",
    "TORCHINDUCTOR_CACHE_DIR": "/root/.cache/inductor",
    "TORCH_EXTENSIONS_DIR": "/root/.cache/torch-extensions",
    "FLASHINFER_WORKSPACE_BASE": "/root/.cache/flashinfer",
    "NUMBA_CACHE_DIR": "/root/.cache/numba",
    "DG_JIT_CACHE_DIR": "/root/.cache/deep_gemm",
}

EXPECTED_PUBLIC_PATHS = [
    "/v1/chat/completions",
    "/v1/models",
    "/v1/responses",
    "/health",
    "/metrics",
]

EXPECTED_ATTENTION_CONFIG = {
    "disable_flashinfer_q_quantization": True,
    "use_trtllm_attention": True,
    "flashinfer_balanced_decode": True,
    "flash_attn_balanced_decode": True,
}

EXPECTED_OVERRIDE_GENERATION_CONFIG = {"max_new_tokens": 131072}

FORBIDDEN_CLI_FLAGS = {
    "--trust-remote-code",
    "--quantization",
    "--enable-flashinfer-autotune",
}

VALID_VARIANTS = ("arm-a", "arm-a2", "arm-b")


def _strip_comment(line: str) -> str:
    """Strip an unquoted `# ...` comment from a YAML line."""
    in_single = False
    in_double = False
    for index, char in enumerate(line):
        if char == "'" and not in_double:
            in_single = not in_single
        elif char == '"' and not in_single:
            in_double = not in_double
        elif char == "#" and not in_single and not in_double:
            if index == 0 or line[index - 1].isspace():
                return line[:index].rstrip()
    return line.rstrip()


def _parse_scalar(raw: str):
    """Parse a scalar YAML value used in tinfoil-config.yml."""
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == "'" and raw[-1] == "'":
        return raw[1:-1].replace("''", "'")
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        return json.loads(raw)
    if raw == "true":
        return True
    if raw == "false":
        return False
    if re.fullmatch(r"-?[0-9]+", raw):
        return int(raw)
    return raw


def _split_kv(text: str) -> tuple[str, str]:
    """Split `key: value` outside quotes."""
    in_single = False
    in_double = False
    for index, char in enumerate(text):
        if char == "'" and not in_double:
            in_single = not in_single
        elif char == '"' and not in_single:
            in_double = not in_double
        elif char == ":" and not in_single and not in_double:
            if index + 1 == len(text) or text[index + 1].isspace():
                return text[:index].strip(), text[index + 1 :].strip()
    raise ValueError(f"Invalid YAML mapping entry: {text!r}")


def _parse_yaml_subset(text: str) -> dict:
    """Parse the YAML subset used by Tinfoil configs without third-party deps."""
    lines: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_comment(raw_line)
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        if "\t" in cleaned[:indent]:
            raise ValueError(f"Tab indentation is not allowed in YAML: {raw_line!r}")
        lines.append((indent, cleaned.lstrip(" ")))

    def parse_block(index: int, expected_indent: int):
        if index >= len(lines):
            raise ValueError("Unexpected end of YAML document")
        indent, content = lines[index]
        if indent != expected_indent:
            raise ValueError(f"Unexpected indentation at {content!r}")
        if content.startswith("- ") or content == "-":
            return parse_list(index, expected_indent)
        return parse_map(index, expected_indent)

    def parse_list(index: int, list_indent: int):
        items = []
        while index < len(lines):
            indent, content = lines[index]
            if indent < list_indent:
                break
            if indent > list_indent or not (content.startswith("- ") or content == "-"):
                break
            rest = content[2:].strip() if content.startswith("- ") else ""
            index += 1
            if not rest:
                if index >= len(lines) or lines[index][0] <= list_indent:
                    items.append(None)
                else:
                    value, index = parse_block(index, lines[index][0])
                    items.append(value)
                continue

            if not rest.startswith(("'", '"')) and (
                ": " in rest or rest.endswith(":")
            ):
                item_indent = list_indent + 2
                key, raw_val = _split_kv(rest)
                mapping = {}
                if raw_val:
                    mapping[key] = _parse_scalar(raw_val)
                elif index < len(lines) and lines[index][0] > item_indent:
                    mapping[key], index = parse_block(index, lines[index][0])
                else:
                    mapping[key] = None
                while index < len(lines) and lines[index][0] == item_indent:
                    sub_content = lines[index][1]
                    if sub_content.startswith("- "):
                        break
                    sub_key, sub_raw = _split_kv(sub_content)
                    index += 1
                    if sub_raw:
                        mapping[sub_key] = _parse_scalar(sub_raw)
                    elif index < len(lines) and lines[index][0] > item_indent:
                        mapping[sub_key], index = parse_block(index, lines[index][0])
                    elif (
                        index < len(lines)
                        and lines[index][0] == item_indent
                        and lines[index][1].startswith("- ")
                    ):
                        mapping[sub_key], index = parse_list(index, item_indent)
                    else:
                        mapping[sub_key] = None
                items.append(mapping)
            else:
                items.append(_parse_scalar(rest))
        return items, index

    def parse_map(index: int, map_indent: int):
        mapping = {}
        while index < len(lines):
            indent, content = lines[index]
            if indent < map_indent:
                break
            if indent > map_indent:
                raise ValueError(f"Unexpected indentation at {content!r}")
            if content.startswith("- "):
                break
            key, raw_val = _split_kv(content)
            if key in mapping:
                raise ValueError(f"Duplicate YAML key {key!r}")
            index += 1
            if raw_val:
                mapping[key] = _parse_scalar(raw_val)
            elif index < len(lines) and lines[index][0] > map_indent:
                mapping[key], index = parse_block(index, lines[index][0])
            elif (
                index < len(lines)
                and lines[index][0] == map_indent
                and lines[index][1].startswith("- ")
            ):
                mapping[key], index = parse_list(index, map_indent)
            else:
                mapping[key] = None
        return mapping, index

    if not lines:
        raise ValueError("Empty YAML configuration")
    doc, consumed = parse_map(0, lines[0][0])
    if consumed != len(lines):
        raise ValueError(f"Trailing YAML content near {lines[consumed][1]!r}")
    return doc


def _parse_command_flags(command: list[str]) -> tuple[dict[str, list[str]], set[str]]:
    """Parse `--flag [value]` entries from vLLM's argv list."""
    values: dict[str, list[str]] = {}
    booleans: set[str] = set()
    index = 0
    while index < len(command):
        token = command[index]
        if not isinstance(token, str) or not token.startswith("--"):
            raise ValueError(f"Unexpected positional command argument: {token!r}")
        if index + 1 < len(command) and not str(command[index + 1]).startswith("--"):
            values.setdefault(token, []).append(str(command[index + 1]))
            index += 2
        else:
            if token in booleans:
                raise ValueError(f"Duplicate boolean flag: {token}")
            booleans.add(token)
            index += 1
    return values, booleans


def _require_single_flag(values: dict[str, list[str]], flag: str) -> str:
    found = values.get(flag)
    if not found or len(found) != 1:
        raise ValueError(f"Expected exactly one {flag} argument, found {found!r}")
    return found[0]


def _check_mpk(
    mpk: object,
    *,
    expected_placeholder: str,
    expected_hash_placeholder: str,
    allow_placeholders: bool,
    label: str,
) -> str:
    if not isinstance(mpk, str):
        raise ValueError(f"Model {label!r} mpk must be a string")
    if PLACEHOLDER_PREFIX in mpk:
        if not allow_placeholders:
            raise ValueError(
                f"Model {label!r} still contains a Modelwrap placeholder ({mpk!r}); "
                "replace it with real `tinfoil-cli modelwrap` output before release"
            )
        if mpk != expected_placeholder:
            raise ValueError(
                f"Model {label!r} placeholder must be {expected_placeholder!r}, got {mpk!r}"
            )
        return expected_hash_placeholder
    match = MPK_RE.fullmatch(mpk)
    if match is None:
        raise ValueError(
            f"Model {label!r} mpk must match <64-hex>_<bytes>_<uuid>, got {mpk!r}"
        )
    return match.group("hash")


def detect_variant(config_path: Path) -> str:
    name = config_path.name
    if name == "tinfoil-config.yml":
        return "arm-b"
    if name == "arm-a-deepgemm.yml":
        return "arm-a"
    if name == "arm-a2-marlin.yml":
        return "arm-a2"
    if name == "arm-b-megamoe.yml":
        return "arm-b"
    return "arm-b"


def check(
    config_text: str,
    *,
    require_pinned_image: bool = False,
    allow_placeholders: bool = False,
    variant: str = "arm-b",
) -> None:
    """Raise ValueError unless `config_text` satisfies all Ergo Tinfoil & CC invariants."""
    if variant not in VALID_VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VALID_VARIANTS}")

    effective_allow_placeholders = allow_placeholders and not require_pinned_image

    if not effective_allow_placeholders and PLACEHOLDER_PREFIX in config_text:
        raise ValueError(
            "Configuration contains Modelwrap placeholders; substitute real "
            "Modelwrap root/bytes/UUID values (or pass --allow-placeholders for pre-Modelwrap checks)"
        )

    # Check the image line format matches either source template or pinned release digest.
    pinned_matches = re.findall(IMAGE_PINNED_LINE, config_text)
    template_count = config_text.count(IMAGE_TEMPLATE_LINE)
    if len(pinned_matches) + template_count != 1:
        raise ValueError(
            "Expected exactly one image line matching either the build-required "
            "template or a release-pinned digest for "
            f"{IMAGE}"
        )
    if require_pinned_image and len(pinned_matches) != 1:
        raise ValueError(
            f"Release configuration must pin an immutable {IMAGE}@sha256:... image digest"
        )

    doc = _parse_yaml_subset(config_text)

    extra_top = set(doc.keys()) - ALLOWED_TOP_LEVEL_KEYS
    if extra_top:
        raise ValueError(f"Disallowed top-level keys (e.g. egress/network): {sorted(extra_top)}")
    missing_top = ALLOWED_TOP_LEVEL_KEYS - set(doc.keys())
    if missing_top:
        raise ValueError(f"Missing required top-level keys: {sorted(missing_top)}")

    if doc["cvm-version"] != "0.14.17":
        raise ValueError(f"Expected cvm-version '0.14.17', got {doc['cvm-version']!r}")
    if doc["cpus"] != 120:
        raise ValueError(f"Expected cpus 120, got {doc['cpus']!r}")
    if doc["memory"] != 524288:
        raise ValueError(f"Expected memory 524288, got {doc['memory']!r}")
    if doc["gpus"] != 8:
        raise ValueError(f"Expected gpus 8, got {doc['gpus']!r}")

    # Validate models list (Ergo-mxfp8 + Ergo-dspark)
    models = doc["models"]
    if not isinstance(models, list) or len(models) != 2:
        raise ValueError("Expected exactly two model entries (ergo and ergo-dspark)")

    target_model, draft_model = models
    if target_model.get("name") != "ergo" or target_model.get("repo") != TARGET_REPO:
        raise ValueError(f"Unexpected target model entry: {target_model!r}")
    if target_model.get("schema") != 1:
        raise ValueError(f"Expected target model schema 1, got {target_model.get('schema')!r}")
    target_hash = _check_mpk(
        target_model.get("mpk"),
        expected_placeholder=TARGET_MPK_PLACEHOLDER,
        expected_hash_placeholder=TARGET_HASH_PLACEHOLDER,
        allow_placeholders=effective_allow_placeholders,
        label="ergo",
    )

    if draft_model.get("name") != "ergo-dspark" or draft_model.get("repo") != DSPARK_REPO:
        raise ValueError(f"Unexpected draft model entry: {draft_model!r}")
    if draft_model.get("schema") != 1:
        raise ValueError(f"Expected draft model schema 1, got {draft_model.get('schema')!r}")
    draft_hash = _check_mpk(
        draft_model.get("mpk"),
        expected_placeholder=DSPARK_MPK_PLACEHOLDER,
        expected_hash_placeholder=DSPARK_HASH_PLACEHOLDER,
        allow_placeholders=effective_allow_placeholders,
        label="ergo-dspark",
    )

    # Validate container definition
    containers = doc["containers"]
    if not isinstance(containers, list) or len(containers) != 1:
        raise ValueError("Expected exactly one container entry")
    container = containers[0]

    forbidden_present = set(container.keys()) & FORBIDDEN_CONTAINER_KEYS
    if forbidden_present:
        raise ValueError(f"Forbidden container keys present: {sorted(forbidden_present)}")
    unknown_container = set(container.keys()) - ALLOWED_CONTAINER_KEYS
    if unknown_container:
        raise ValueError(f"Unexpected container keys: {sorted(unknown_container)}")

    if container.get("name") != "ergo":
        raise ValueError(f"Expected container name 'ergo', got {container.get('name')!r}")
    if container.get("runtime") != "nvidia":
        raise ValueError(f"Expected runtime 'nvidia', got {container.get('runtime')!r}")
    if container.get("read_only") is not True:
        raise ValueError("Container must set read_only: true")
    if container.get("gpus") != "all":
        raise ValueError(f"Expected gpus 'all', got {container.get('gpus')!r}")
    if container.get("restart") != "always":
        raise ValueError(f"Expected restart 'always', got {container.get('restart')!r}")
    if container.get("secrets") != ["VLLM_API_KEY", "METRICS_API_KEY"]:
        raise ValueError(
            f"Expected secrets ['VLLM_API_KEY', 'METRICS_API_KEY'], got {container.get('secrets')!r}"
        )

    # Validate tmpfs
    tmpfs = container.get("tmpfs")
    if not isinstance(tmpfs, dict) or set(tmpfs.keys()) != {"/tmp", "/root"}:
        raise ValueError(f"Expected tmpfs mounts for /tmp and /root, got {tmpfs!r}")
    if tmpfs["/tmp"] != "size=4g,mode=1777,exec":
        raise ValueError(f"Unexpected /tmp tmpfs mount options: {tmpfs['/tmp']!r}")
    if tmpfs["/root"] != "size=40g,mode=0700,exec":
        raise ValueError(f"Unexpected /root tmpfs mount options: {tmpfs['/root']!r}")

    # Validate healthcheck
    healthcheck = container.get("healthcheck")
    if healthcheck != {
        "test": ["CMD", "curl", "-sf", "http://localhost:8001/health"],
        "interval": "30s",
        "timeout": "5s",
        "start_period": "120m",
    }:
        raise ValueError(f"Unexpected healthcheck configuration: {healthcheck!r}")

    # Validate env vars
    raw_env = container.get("env")
    if not isinstance(raw_env, list):
        raise ValueError("Container env must be a list of single-key mappings")
    env_map: dict[str, str] = {}
    for entry in raw_env:
        if not isinstance(entry, dict) or len(entry) != 1:
            raise ValueError(f"Each env entry must be a single-key map, got {entry!r}")
        key, val = next(iter(entry.items()))
        if key in env_map:
            raise ValueError(f"Duplicate env variable {key!r}")
        if not isinstance(val, str):
            raise ValueError(f"Env value for {key!r} must be a string, got {val!r}")
        env_map[key] = val

    expected_env = dict(REQUIRED_COMMON_ENV)
    if variant in ("arm-a", "arm-a2"):
        expected_env["VLLM_ALLREDUCE_USE_FLASHINFER"] = "0"
    elif variant == "arm-b":
        expected_env["VLLM_ALLREDUCE_USE_FLASHINFER"] = "1"
        expected_env["VLLM_FLASHINFER_ALLREDUCE_BACKEND"] = "trtllm"

    if env_map != expected_env:
        missing = {k: v for k, v in expected_env.items() if env_map.get(k) != v}
        extra = {k: v for k, v in env_map.items() if k not in expected_env}
        raise ValueError(
            f"Env mismatch for {variant}: missing/wrong={missing!r}, extra={extra!r}"
        )

    # Validate command flags
    command = container.get("command")
    if not isinstance(command, list) or not command:
        raise ValueError("Container command must be a non-empty list")
    flags, booleans = _parse_command_flags(command)

    for forbidden in FORBIDDEN_CLI_FLAGS:
        if forbidden in flags or forbidden in booleans:
            raise ValueError(f"Forbidden CLI flag present: {forbidden}")

    expected_target_path = f"/tinfoil/mpk/mpk-{target_hash}"
    if _require_single_flag(flags, "--model") != expected_target_path:
        raise ValueError(
            f"--model must match models[0].mpk ({expected_target_path!r}), "
            f"got {flags.get('--model')!r}"
        )

    expected_value_flags = {
        "--served-model-name": "ergo",
        "--tensor-parallel-size": "8",
        "--data-parallel-size": "1",
        "--load-format": "fastsafetensors",
        "--kv-cache-dtype": "fp8",
        "--kv-cache-dtype-skip-layers": "sliding_window",
        "--attention-backend": "FLASHINFER",
        "--tool-call-parser": "ergo",
        "--tool-strict-level": "function",
        "--reasoning-parser": "ergo",
        "--middleware": "maple_metrics_auth.MetricsAuthMiddleware",
        "--scheduling-policy": "priority",
        "--port": "8001",
        "--max-model-len": "1048576",
    }
    if variant == "arm-a":
        expected_value_flags["--moe-backend"] = "deep_gemm"
        expected_value_flags["--all2all-backend"] = "allgather_reducescatter"
        expected_value_flags["--max-num-seqs"] = "64"
        expected_value_flags["--max-num-batched-tokens"] = "8192"
        expected_value_flags["--gpu-memory-utilization"] = "0.90"
        expected_num_spec_tokens = 3
    elif variant == "arm-a2":
        expected_value_flags["--moe-backend"] = "marlin"
        expected_value_flags["--all2all-backend"] = "allgather_reducescatter"
        expected_value_flags["--max-num-seqs"] = "64"
        expected_value_flags["--max-num-batched-tokens"] = "8192"
        expected_value_flags["--gpu-memory-utilization"] = "0.90"
        expected_num_spec_tokens = 3
    elif variant == "arm-b":
        expected_value_flags["--moe-backend"] = "deep_gemm_mega_moe"
        expected_value_flags["--max-num-seqs"] = "128"
        expected_value_flags["--max-num-batched-tokens"] = "16384"
        expected_value_flags["--gpu-memory-utilization"] = "0.92"
        expected_num_spec_tokens = 5
        if "--all2all-backend" in flags or "--all2all-backend" in booleans:
            raise ValueError("Arm B (deep_gemm_mega_moe) must omit --all2all-backend")

    for flag, expected_val in expected_value_flags.items():
        actual = _require_single_flag(flags, flag)
        if actual != expected_val:
            raise ValueError(f"Expected {flag} {expected_val!r}, got {actual!r}")

    expected_booleans = {
        "--enable-expert-parallel",
        "--disable-custom-all-reduce",
        "--no-enable-flashinfer-autotune",
        "--enable-auto-tool-choice",
        "--enable-prompt-tokens-details",
        "--enable-force-include-usage",
        "--enable-prefix-caching",
        "--async-scheduling",
        "--enable-batch-sharded-sampling",
        "--draft-kv-pool",
    }
    if booleans != expected_booleans:
        raise ValueError(
            f"Boolean flags mismatch: missing={sorted(expected_booleans - booleans)}, "
            f"extra={sorted(booleans - expected_booleans)}"
        )

    expected_json_flags = {
        "--attention-config",
        "--override-generation-config",
        "--compilation-config",
        "--speculative-config",
    }
    allowed_value_flags = set(expected_value_flags.keys()) | {"--model"} | expected_json_flags
    extra_flags = set(flags.keys()) - allowed_value_flags
    if extra_flags:
        raise ValueError(f"Unexpected CLI flags: {sorted(extra_flags)}")

    # Validate JSON flags
    try:
        attention_cfg = json.loads(_require_single_flag(flags, "--attention-config"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid --attention-config JSON: {exc}") from exc
    if attention_cfg != EXPECTED_ATTENTION_CONFIG:
        raise ValueError(
            f"Expected --attention-config {EXPECTED_ATTENTION_CONFIG!r}, got {attention_cfg!r}"
        )

    try:
        override_gen = json.loads(_require_single_flag(flags, "--override-generation-config"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid --override-generation-config JSON: {exc}") from exc
    if override_gen != EXPECTED_OVERRIDE_GENERATION_CONFIG:
        raise ValueError(
            f"Expected --override-generation-config {EXPECTED_OVERRIDE_GENERATION_CONFIG!r}, "
            f"got {override_gen!r}"
        )

    try:
        spec_cfg = json.loads(_require_single_flag(flags, "--speculative-config"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid --speculative-config JSON: {exc}") from exc
    if spec_cfg.get("enable_adaptive_verification") is not False:
        raise ValueError(
            "enable_adaptive_verification must be explicitly false "
            "(upstream TP rank-desync hang under speculative decoding, vLLM #54011)"
        )
    expected_draft_path = f"/tinfoil/mpk/mpk-{draft_hash}"
    expected_spec_cfg = {
        "method": "dspark",
        "model": expected_draft_path,
        "num_speculative_tokens": expected_num_spec_tokens,
        "attention_backend": "FLASH_ATTN",
        "draft_sample_method": "probabilistic",
        "rejection_sample_method": "block",
        "enable_adaptive_verification": False,
    }
    if spec_cfg != expected_spec_cfg:
        raise ValueError(
            f"Expected --speculative-config {expected_spec_cfg!r}, got {spec_cfg!r}"
        )

    try:
        comp_cfg = json.loads(_require_single_flag(flags, "--compilation-config"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid --compilation-config JSON: {exc}") from exc
    if set(comp_cfg.keys()) != {"pass_config", "cudagraph_mode", "cudagraph_capture_sizes"}:
        raise ValueError(f"Unexpected --compilation-config keys: {sorted(comp_cfg.keys())}")
    if comp_cfg.get("pass_config") != {"fuse_allreduce_rms": False}:
        raise ValueError(
            "compilation-config pass_config must explicitly set {'fuse_allreduce_rms': False}, "
            f"got {comp_cfg.get('pass_config')!r}"
        )
    if comp_cfg["cudagraph_mode"] != "FULL_AND_PIECEWISE":
        raise ValueError(f"Expected cudagraph_mode FULL_AND_PIECEWISE, got {comp_cfg['cudagraph_mode']!r}")
    sizes = comp_cfg["cudagraph_capture_sizes"]
    if (
        not isinstance(sizes, list)
        or not sizes
        or any(not isinstance(s, int) or isinstance(s, bool) or s <= 0 for s in sizes)
        or sizes != sorted(set(sizes))
    ):
        raise ValueError("cudagraph_capture_sizes must be a strictly increasing list of positive ints")
    min_required_batch = int(expected_value_flags["--max-num-seqs"]) * (
        1 + int(spec_cfg["num_speculative_tokens"])
    )
    if min_required_batch not in sizes or max(sizes) < min_required_batch:
        raise ValueError(
            f"cudagraph_capture_sizes must include max_num_seqs*(1+k)={min_required_batch}"
        )

    # Validate shim
    shim = doc["shim"]
    if not isinstance(shim, dict) or set(shim.keys()) != {
        "upstream-port",
        "authenticated",
        "paths",
    }:
        raise ValueError(f"Unexpected shim configuration: {shim!r}")
    if shim["upstream-port"] != 8001:
        raise ValueError(f"Expected shim upstream-port 8001, got {shim['upstream-port']!r}")
    if shim["authenticated"] is not False:
        raise ValueError("shim.authenticated must be false (native vLLM + metrics auth)")
    if shim["paths"] != EXPECTED_PUBLIC_PATHS:
        raise ValueError(
            f"Expected shim.paths {EXPECTED_PUBLIC_PATHS!r}, got {shim['paths']!r}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "tinfoil-config.yml")
    parser.add_argument(
        "--require-pinned-image",
        action="store_true",
        help="Require an immutable @sha256 image digest and forbid Modelwrap placeholders",
    )
    parser.add_argument(
        "--allow-placeholders",
        action="store_true",
        help="Allow pre-Modelwrap REPLACE_AFTER_MODELWRAP_* placeholders (ignored with --require-pinned-image)",
    )
    parser.add_argument(
        "--variant",
        choices=("auto",) + VALID_VARIANTS,
        default="auto",
        help="Config variant to validate (default: infer from filename)",
    )
    args = parser.parse_args()
    variant = detect_variant(args.config) if args.variant == "auto" else args.variant
    try:
        check(
            args.config.read_bytes().decode("utf-8"),
            require_pinned_image=args.require_pinned_image,
            allow_placeholders=args.allow_placeholders,
            variant=variant,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
