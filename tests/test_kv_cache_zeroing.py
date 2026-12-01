"""Tests for the build-time KV cache block-zeroing privacy patch."""

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import patch_kv_cache_zeroing  # noqa: E402

UPSTREAM_SNIPPET = """from dataclasses import dataclass, field


@dataclass
class KVCacheConfig:
    has_mamba_layers: bool = False
    has_mixed_precision_kv_cache: bool = False
    needs_kv_cache_zeroing: bool = field(init=False)

    def __post_init__(self) -> None:
        self.needs_kv_cache_zeroing = (
            self.has_mamba_layers or self.has_mixed_precision_kv_cache
        )
"""


class KvCacheZeroingPatch(unittest.TestCase):
    def test_patches_exact_upstream_block_and_forces_zeroing(self):
        patched = patch_kv_cache_zeroing.patch_source(UPSTREAM_SNIPPET)
        self.assertIn("self.needs_kv_cache_zeroing = True", patched)
        self.assertNotIn("self.has_mamba_layers or self.has_mixed_precision_kv_cache", patched)

        namespace = {}
        exec(compile(patched, "kv_cache_interface.py", "exec"), namespace)
        cls = namespace["KVCacheConfig"]
        # Uniform-precision non-Mamba pools must still zero every newly allocated block.
        self.assertTrue(cls(has_mamba_layers=False, has_mixed_precision_kv_cache=False).needs_kv_cache_zeroing)
        self.assertTrue(cls(has_mamba_layers=True, has_mixed_precision_kv_cache=False).needs_kv_cache_zeroing)

    def test_fails_loudly_when_already_patched(self):
        patched = patch_kv_cache_zeroing.patch_source(UPSTREAM_SNIPPET)
        with self.assertRaises(ValueError):
            patch_kv_cache_zeroing.patch_source(patched)

    def test_fails_loudly_on_drifted_upstream_source(self):
        drifted = UPSTREAM_SNIPPET.replace(
            "self.has_mamba_layers or self.has_mixed_precision_kv_cache",
            "self.has_mamba_layers",
        )
        with self.assertRaises(ValueError):
            patch_kv_cache_zeroing.patch_source(drifted)

    def test_fails_loudly_on_duplicate_matches(self):
        duplicated = UPSTREAM_SNIPPET + "\n" + patch_kv_cache_zeroing.TARGET
        with self.assertRaises(ValueError):
            patch_kv_cache_zeroing.patch_source(duplicated)

    def test_script_uses_standard_library_only(self):
        source = (ROOT / "scripts" / "patch_kv_cache_zeroing.py").read_text()
        self.assertNotIn("import vllm", source)
        self.assertIn("import ast", source)
        self.assertIn("import importlib.util", source)


if __name__ == "__main__":
    unittest.main()
