"""Hermetic unit tests for the Level 2 layer catalog and HF config scout."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
from typing import Any
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
HARNESS_DIR = REPO_ROOT / "model" / "docker" / "harness"
if str(HARNESS_DIR) not in sys.path:
  sys.path.insert(0, str(HARNESS_DIR))

# pylint: disable=g-import-not-at-top,wrong-import-position
from aeb import catalog

# pylint: enable=g-import-not-at-top,wrong-import-position

LAYER_ROOT = REPO_ROOT / "layer"
SUITES_DIR = LAYER_ROOT / "suites"
REPO_CATALOG = LAYER_ROOT / "catalog" / "gemma_qwen_edge.json"
SAPPHIRE_RAPIDS_CEILINGS = (
    REPO_ROOT
    / "kernel"
    / "reports"
    / "2026-11-17-gemma4-31b-sapphire-rapids"
    / "ceilings_sapphire_rapids.json"
)


def load_strict_json(path: Path) -> Any:
  """Parses a JSON file while rejecting non-standard NaN/Infinity tokens."""
  def _reject_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r} in {path}")
  return json.loads(
      path.read_text(encoding="utf-8"), parse_constant=_reject_constant
  )


def with_value(document: Any, path: Sequence[Any], value: Any) -> Any:
  """Returns a deep copy of `document` with `value` stored at `path`."""
  mutated = copy.deepcopy(document)
  target = mutated
  for key in path[:-1]:
    target = target[key]
  target[path[-1]] = value
  return mutated


def tiny_catalog() -> dict[str, Any]:
  """Returns a minimal valid catalog with one 3-layer model and two blocks."""
  return {
      "schema": "aeb.layer.catalog/1",
      "catalog_id": "tiny-catalog",
      "models": {
          "Tiny": {
              "family": "test",
              "total_layers": 3,
              "embed_dim": 64,
              "block_composition": [
                  {"layer_id": "block.Tiny.Local", "count": 2},
                  {"layer_id": "block.Tiny.Global", "count": 1},
              ],
          },
      },
      "composite_blocks": [
          {
              "id": "block.Tiny.Local",
              "preset_name": "Tiny",
              "layer_type": "TransformerBlock",
              "params": {
                  "embed_dim": 64,
                  "hidden_dim": 128,
                  "num_heads": 4,
                  "num_kv_heads": 2,
                  "head_dim": 16,
                  "rotary_dim": 16,
                  "sliding_window": 32,
                  "eps": 1e-6,
              },
          },
          {
              "id": "block.Tiny.Global",
              "preset_name": "Tiny-Global",
              "layer_type": "TransformerBlock",
              "params": {
                  "embed_dim": 64,
                  "hidden_dim": 128,
                  "num_heads": 4,
                  "num_kv_heads": 4,
                  "head_dim": 16,
              },
          },
      ],
  }


def tiny_hyperparams() -> dict[str, Any]:
  """Returns a minimal valid registry with one profile of every kind."""
  return {
      "schema": "aeb.layer.hyperparams/1",
      "regimes": {
          "short": {"mode": "both", "batch_sizes": [1], "seq_lengths": [64]},
          "decode_only": {
              "mode": "decode",
              "batch_sizes": [1],
              "seq_lengths": [8],
          },
      },
      "quant_schemes": {
          "fp32": {
              "weight_dtype": "fp32",
              "quality_gate": {"rtol": 1e-4, "atol": 1e-5},
          },
      },
      "cliff_sweeps": {
          "none": {"deltas": [0], "target_dims": []},
          "plus_minus_8": {"deltas": [-8, 0, 8], "target_dims": ["embed_dim"]},
      },
      "machine_threading": {
          "box": {"thread_counts": [1, 4], "physical_cores_per_domain": 4},
      },
  }


def write_tiny_registry(
    root: Path, catalog_document: Mapping[str, Any] | None = None
) -> Path:
  """Writes a catalog and the tiny registry where suites look by default."""
  catalog_dir = root / "catalog"
  catalog_dir.mkdir()
  (catalog_dir / "gemma_qwen_edge.json").write_text(
      json.dumps(catalog_document or tiny_catalog()), encoding="utf-8"
  )
  (catalog_dir / "hyperparams.json").write_text(
      json.dumps(tiny_hyperparams()), encoding="utf-8"
  )
  suites_dir = root / "suites"
  suites_dir.mkdir()
  return suites_dir


def write_tiny_suite(root: Path, **fields: Any) -> Path:
  """Writes the tiny registry and a suite benchmarking model `Tiny`."""
  suite_path = write_tiny_registry(root) / "tiny.json"
  suite_path.write_text(
      json.dumps({"name": "tiny", "models": ["Tiny"], **fields}),
      encoding="utf-8",
  )
  return suite_path


class TempDirTestCase(unittest.TestCase):
  """Gives every test a scratch directory `self.tmp` removed on teardown."""

  def setUp(self):
    super().setUp()
    temp_dir = tempfile.TemporaryDirectory()
    self.addCleanup(temp_dir.cleanup)
    self.tmp = Path(temp_dir.name)


class FilterFamiliesForModeTest(unittest.TestCase):

  def test_families_are_kept_when_they_run_in_the_mode(self):
    families = (
        "BM_RmsNorm",
        "BM_TransformerBlock_Prefill",
        "BM_TransformerBlock_Decode",
        "BM_Custom",
    )
    cases = (
        ("prefill", ["BM_RmsNorm", "BM_TransformerBlock_Prefill"]),
        ("decode", ["BM_TransformerBlock_Decode"]),
        (
            "both",
            [
                "BM_RmsNorm",
                "BM_TransformerBlock_Prefill",
                "BM_TransformerBlock_Decode",
                "BM_Custom",
            ],
        ),
    )
    for mode, expected_families in cases:
      with self.subTest(mode=mode):
        self.assertEqual(
            catalog.filter_families_for_mode(families, mode), expected_families
        )


class ValidateCatalogTest(unittest.TestCase):

  def test_minimal_catalog_is_valid(self):
    self.assertIsNone(catalog.validate_catalog(tiny_catalog()))

  def test_null_rotary_dim_defaults_to_head_dim(self):
    document = with_value(
        tiny_catalog(), ("composite_blocks", 0, "params", "rotary_dim"), None
    )

    self.assertIsNone(catalog.validate_catalog(document))

  def test_block_without_attention_heads_skips_attention_checks(self):
    document = with_value(
        tiny_catalog(), ("composite_blocks", 1, "params", "num_heads"), None
    )

    self.assertIsNone(catalog.validate_catalog(document))

  def test_invalid_top_level_fields_are_rejected(self):
    cases = (
        ("wrong_schema", ("schema",), "aeb.layer.catalog/2", "expected schema"),
        ("empty_catalog_id", ("catalog_id",), "", "non-empty 'catalog_id'"),
        ("table_not_a_list", ("mlp_layers",), {}, "'mlp_layers' must be a"),
        ("empty_models", ("models",), {}, "'models' must be a non-empty"),
    )
    for name, path, value, message in cases:
      with self.subTest(case=name):
        document = with_value(tiny_catalog(), path, value)

        with self.assertRaisesRegex(ValueError, message):
          catalog.validate_catalog(document)

  def test_invalid_layer_entries_are_rejected(self):
    block = ("composite_blocks", 0)
    cases = (
        ("entry_not_an_object", block, "block", "entry must be an object"),
        ("empty_id", (*block, "id"), "", "missing non-empty 'id'"),
        (
            "duplicate_id",
            (*block, "id"),
            "block.Tiny.Global",
            "duplicate layer id 'block.Tiny.Global'",
        ),
        (
            "unsupported_layer_type",
            (*block, "layer_type"),
            "InvalidBlockType",
            "unsupported layer_type 'InvalidBlockType'",
        ),
        ("params_not_an_object", (*block, "params"), [], "missing 'params'"),
        ("slash_in_preset", (*block, "preset_name"), "a/b", "must not contain"),
        (
            "numeric_preset",
            (*block, "preset_name"),
            7,
            "preset_name must be a string",
        ),
        (
            "duplicate_preset",
            (*block, "preset_name"),
            "Tiny-Global",
            "duplicate preset_name 'Tiny-Global'",
        ),
    )
    for name, path, value, message in cases:
      with self.subTest(case=name):
        document = with_value(tiny_catalog(), path, value)

        with self.assertRaisesRegex(ValueError, message):
          catalog.validate_catalog(document)

  def test_invalid_block_dimensions_are_rejected(self):
    params = ("composite_blocks", 0, "params")
    cases = (
        ("zero_embed_dim", "embed_dim", 0, "requires positive embed_dim"),
        ("bool_hidden_dim", "hidden_dim", True, "requires positive hidden_dim"),
        ("nan_eps", "eps", float("nan"), "requires positive finite eps"),
        (
            "null_kv_heads",
            "num_kv_heads",
            None,
            "requires positive num_heads, num_kv_heads, and head_dim",
        ),
        ("odd_head_dim", "head_dim", 15, r"head_dim \(15\) must be even"),
        (
            "indivisible_heads",
            "num_kv_heads",
            3,
            r"num_heads \(4\) not divisible by num_kv_heads \(3\)",
        ),
        (
            "odd_rotary_dim",
            "rotary_dim",
            3,
            r"rotary_dim \(3\) must be even in 2..16",
        ),
        ("zero_rotary_dim", "rotary_dim", 0, r"rotary_dim \(0\) must be even"),
        ("wide_rotary_dim", "rotary_dim", 18, r"rotary_dim \(18\) must be"),
    )
    for name, key, value, message in cases:
      with self.subTest(case=name):
        document = with_value(tiny_catalog(), (*params, key), value)

        with self.assertRaisesRegex(ValueError, message):
          catalog.validate_catalog(document)

  def test_invalid_model_entries_are_rejected(self):
    model = ("models", "Tiny")
    item = (*model, "block_composition", 0)
    cases = (
        ("model_not_an_object", model, ["Tiny"], "Tiny must be an object"),
        ("zero_total_layers", (*model, "total_layers"), 0, "total_layers"),
        ("string_embed_dim", (*model, "embed_dim"), "64", "invalid embed_dim"),
        ("infinite_eps", (*model, "eps"), float("inf"), "Tiny invalid eps"),
        (
            "empty_composition",
            (*model, "block_composition"),
            [],
            "requires non-empty block_composition",
        ),
        (
            "composition_item_not_an_object",
            item,
            "block.Tiny.Local",
            "block_composition entry must be an object",
        ),
        (
            "unknown_block",
            (*item, "layer_id"),
            "block.Missing",
            "references unknown block 'block.Missing'",
        ),
        ("zero_count", (*item, "count"), 0, "has invalid count"),
        (
            "embed_dim_mismatch",
            (*model, "embed_dim"),
            32,
            r"embed_dim \(32\) mismatches block.Tiny.Local \(64\)",
        ),
        (
            "wrong_layer_sum",
            (*model, "total_layers"),
            4,
            r"block_composition sum \(3\) != total_layers \(4\)",
        ),
    )
    for name, path, value, message in cases:
      with self.subTest(case=name):
        document = with_value(tiny_catalog(), path, value)

        with self.assertRaisesRegex(ValueError, message):
          catalog.validate_catalog(document)

  def test_error_message_starts_with_source(self):
    document = with_value(tiny_catalog(), ("catalog_id",), "")

    with self.assertRaisesRegex(ValueError, "^tiny.json: "):
      catalog.validate_catalog(document, source="tiny.json")

  def test_non_object_catalog_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "catalog must be an object"):
      catalog.validate_catalog(["not", "a", "catalog"])


class ValidateHyperparamsTest(TempDirTestCase):

  def test_minimal_registry_is_valid(self):
    self.assertIsNone(catalog.validate_hyperparams(tiny_hyperparams()))

  def test_wrong_schema_is_rejected(self):
    document = with_value(tiny_hyperparams(), ("schema",), "wrong/1")

    with self.assertRaisesRegex(ValueError, "^hp.json: expected schema"):
      catalog.validate_hyperparams(document, source="hp.json")

  def test_non_object_registry_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "hyperparams must be an object"):
      catalog.validate_hyperparams(["regimes"])

  def test_invalid_regimes_are_rejected(self):
    regime = ("regimes", "short")
    cases = (
        ("empty_table", ("regimes",), {}, "missing non-empty 'regimes'"),
        ("not_an_object", regime, "both", "regime short must be an object"),
        ("invalid_mode", (*regime, "mode"), "sideways", "short invalid mode"),
        (
            "empty_batch_sizes",
            (*regime, "batch_sizes"),
            [],
            r"regimes.short.batch_sizes must be a non-empty list",
        ),
        (
            "zero_seq_length",
            (*regime, "seq_lengths"),
            [0],
            r"regimes.short.seq_lengths contains non-positive integer: 0",
        ),
    )
    for name, path, value, message in cases:
      with self.subTest(case=name):
        document = with_value(tiny_hyperparams(), path, value)

        with self.assertRaisesRegex(ValueError, message):
          catalog.validate_hyperparams(document)

  def test_invalid_quant_schemes_are_rejected(self):
    scheme = ("quant_schemes", "fp32")
    gate = (*scheme, "quality_gate")
    cases = (
        ("empty_table", ("quant_schemes",), {}, "non-empty 'quant_schemes'"),
        ("not_an_object", scheme, "fp32", "fp32 must be an object"),
        ("null_quality_gate", gate, None, "fp32 missing quality_gate"),
        ("negative_rtol", (*gate, "rtol"), -0.1, "invalid rtol/atol"),
        ("string_atol", (*gate, "atol"), "1e-5", "invalid rtol/atol"),
        ("large_min_cosine", (*gate, "min_cosine"), 1.5, "invalid min_cosine"),
        (
            "negative_max_kl",
            (*gate, "max_kl_divergence"),
            -1.0,
            "invalid max_kl_divergence",
        ),
        (
            "nan_max_l2",
            (*gate, "max_l2_rel_err"),
            float("nan"),
            "invalid max_l2_rel_err",
        ),
        ("empty_weight_dtype", (*scheme, "weight_dtype"), "", "weight_dtype"),
    )
    for name, path, value, message in cases:
      with self.subTest(case=name):
        document = with_value(tiny_hyperparams(), path, value)

        with self.assertRaisesRegex(ValueError, message):
          catalog.validate_hyperparams(document)

  def test_invalid_cliff_sweeps_are_rejected(self):
    sweep = ("cliff_sweeps", "none")
    cases = (
        ("empty_table", ("cliff_sweeps",), {}, "non-empty 'cliff_sweeps'"),
        ("not_an_object", sweep, [0], "cliff_sweep none must be an object"),
        ("empty_deltas", (*sweep, "deltas"), [], "requires deltas list"),
        ("boolean_delta", (*sweep, "deltas"), [True], "non-int delta True"),
        (
            "numeric_target_dim",
            (*sweep, "target_dims"),
            [8],
            "target_dims must be a list of strings",
        ),
    )
    for name, path, value, message in cases:
      with self.subTest(case=name):
        document = with_value(tiny_hyperparams(), path, value)

        with self.assertRaisesRegex(ValueError, message):
          catalog.validate_hyperparams(document)

  def test_invalid_machine_profiles_are_rejected(self):
    machine = ("machine_threading", "box")
    cases = (
        ("empty_table", ("machine_threading",), {}, "'machine_threading'"),
        ("not_an_object", machine, [1, 4], "machine box must be an object"),
        (
            "zero_thread_count",
            (*machine, "thread_counts"),
            [0],
            r"machine_threading.box.thread_counts contains non-positive",
        ),
        (
            "zero_physical_cores",
            (*machine, "physical_cores_per_domain"),
            0,
            "invalid physical_cores_per_domain",
        ),
        (
            "numeric_ceilings_file",
            (*machine, "ceilings_file"),
            5,
            "ceilings_file must be a string",
        ),
    )
    for name, path, value, message in cases:
      with self.subTest(case=name):
        document = with_value(tiny_hyperparams(), path, value)

        with self.assertRaisesRegex(ValueError, message):
          catalog.validate_hyperparams(document)

  def test_missing_ceilings_file_is_rejected_when_base_dir_is_given(self):
    document = with_value(
        tiny_hyperparams(),
        ("machine_threading", "box", "ceilings_file"),
        "missing.json",
    )

    with self.assertRaisesRegex(ValueError, "ceilings_file not found"):
      catalog.validate_hyperparams(document, base_dir=self.tmp)

  def test_existing_ceilings_file_is_accepted(self):
    (self.tmp / "ceilings.json").write_text("{}", encoding="utf-8")
    document = with_value(
        tiny_hyperparams(),
        ("machine_threading", "box", "ceilings_file"),
        "ceilings.json",
    )

    self.assertIsNone(catalog.validate_hyperparams(document, base_dir=self.tmp))

  def test_ceilings_file_is_not_checked_without_base_dir(self):
    document = with_value(
        tiny_hyperparams(),
        ("machine_threading", "box", "ceilings_file"),
        "missing.json",
    )

    self.assertIsNone(catalog.validate_hyperparams(document))


class RepoLayerConfigsTest(TempDirTestCase):

  def test_checked_in_catalog_registry_and_suites_are_valid(self):
    counts = catalog.validate_repo_layer_configs(LAYER_ROOT)

    self.assertEqual(counts["catalogs"], 1)
    self.assertEqual(counts["hyperparams"], 1)
    self.assertGreaterEqual(counts["suites"], 4)

  def test_checked_in_catalog_defines_ten_models(self):
    document = catalog.load_json_object(REPO_CATALOG)

    self.assertEqual(len(document["models"]), 10)

  def test_layer_root_without_catalog_is_rejected(self):
    (self.tmp / "suites").mkdir()

    with self.assertRaisesRegex(ValueError, "^No layer catalog JSON found in "):
      catalog.validate_repo_layer_configs(self.tmp)

  def test_catalog_file_with_unrecognized_schema_is_rejected(self):
    write_tiny_registry(self.tmp)
    (self.tmp / "catalog" / "notes.json").write_text(
        json.dumps({"schema": "aeb.notes/1"}), encoding="utf-8"
    )

    with self.assertRaisesRegex(
        ValueError, "Unrecognized schema 'aeb.notes/1' in .*notes.json"
    ):
      catalog.validate_repo_layer_configs(self.tmp)

  def test_suite_resolving_to_no_presets_is_rejected(self):
    suites_dir = write_tiny_registry(self.tmp)
    (suites_dir / "empty.json").write_text(
        json.dumps({"name": "empty"}), encoding="utf-8"
    )

    with self.assertRaisesRegex(
        ValueError, "empty.json missing presets or families after resolve"
    ):
      catalog.validate_repo_layer_configs(self.tmp)

  def test_suite_naming_a_missing_ceilings_file_is_rejected(self):
    write_tiny_suite(
        self.tmp, regime="short", ceilings_file="absent_ceilings.json"
    )

    with self.assertRaisesRegex(
        ValueError, "ceilings_file does not exist: .*absent_ceilings.json"
    ):
      catalog.validate_repo_layer_configs(self.tmp)

  def test_suite_ceilings_file_is_resolved_against_the_suite_directory(self):
    write_tiny_suite(self.tmp, regime="short", ceilings_file="../ceilings.json")
    (self.tmp / "ceilings.json").write_text("{}", encoding="utf-8")

    counts = catalog.validate_repo_layer_configs(self.tmp)

    self.assertEqual(counts, {"catalogs": 1, "hyperparams": 1, "suites": 1})


def small_block_params(**overrides: Any) -> dict[str, Any]:
  """Returns a 2-head attention block small enough to count by hand."""
  return {
      "embed_dim": 4,
      "hidden_dim": 8,
      "num_heads": 2,
      "num_kv_heads": 1,
      "head_dim": 2,
      **overrides,
  }


class BlockRooflineWorkTest(unittest.TestCase):

  def test_prefill_work_of_plain_block(self):
    work = catalog.estimate_block_roofline_work(
        small_block_params(), batch_size=1, seq_len_q=2, seq_len_kv=2
    )

    # Weights: Q 4x4 + K,V 2x(2x4) + O 4x4 + MLP 3x(8x4) = 144 elements.
    # FLOPs: 2 x 2 tokens x 144 = 576 GEMM + 4 x 2 heads x 2 x 2 x 2 = 64 SDPA.
    self.assertEqual(work["theoretical_flops"], 640.0)
    # Bytes: 144 x 4 weights + 8 x 4 norms + 64 I/O + 32 KV state + 16 mask.
    self.assertEqual(work["min_boundary_bytes"], 720.0)
    self.assertAlmostEqual(work["arithmetic_intensity"], 0.8888889, places=6)

  def test_decode_work_has_single_token_and_no_mask(self):
    work = catalog.estimate_block_roofline_work(
        small_block_params(), batch_size=1, seq_len_q=1, seq_len_kv=2
    )

    # FLOPs: 2 x 1 token x 144 = 288 GEMM + 4 x 2 heads x 1 x 2 x 2 = 32 SDPA.
    self.assertEqual(work["theoretical_flops"], 320.0)
    # Bytes: 608 weights and norms + 32 I/O + 32 KV state, no causal mask.
    self.assertEqual(work["min_boundary_bytes"], 672.0)

  def test_quantized_weights_shrink_boundary_bytes_only(self):
    work = catalog.estimate_block_roofline_work(
        small_block_params(),
        batch_size=1,
        seq_len_q=2,
        seq_len_kv=2,
        bits_per_weight=8.0,
    )

    self.assertEqual(work["theoretical_flops"], 640.0)
    # Bytes: 144 x 1 weights + 32 norms + 64 I/O + 32 KV state + 16 mask.
    self.assertEqual(work["min_boundary_bytes"], 288.0)

  def test_optional_block_features_change_weight_and_norm_counts(self):
    params = small_block_params(
        gated_q_proj=True, k_eq_v=True, qk_norm=True, post_norms=True, ple_dim=3
    )

    work = catalog.estimate_block_roofline_work(
        params, batch_size=1, seq_len_q=2, seq_len_kv=2
    )

    # Weights: gated Q 8x4 + shared K=V 2x4 + O 4x4 + MLP 96 + PLE 2x3x4 = 176.
    self.assertEqual(work["theoretical_flops"], 768.0)
    # Norms: 4x4 block + 2x2 QK + 4 PLE = 24 elements.
    # Bytes: 176 x 4 + 24 x 4 + 64 I/O + 32 KV state + 16 mask.
    self.assertEqual(work["min_boundary_bytes"], 912.0)

  def test_shared_kv_block_has_no_key_value_projections(self):
    work = catalog.estimate_block_roofline_work(
        small_block_params(shared_kv=True),
        batch_size=1,
        seq_len_q=2,
        seq_len_kv=2,
    )

    # Weights: Q 16 + O 16 + MLP 96 = 128; FLOPs: 2 x 2 x 128 + 64 SDPA.
    self.assertEqual(work["theoretical_flops"], 576.0)

  def test_sliding_window_does_not_clamp_prefill_attention(self):
    params = {
        "embed_dim": 1536,
        "hidden_dim": 6144,
        "num_heads": 8,
        "num_kv_heads": 1,
        "head_dim": 256,
        "sliding_window": 512,
        "qk_norm": True,
        "post_norms": True,
    }

    windowed = catalog.estimate_block_roofline_work(
        params, batch_size=1, seq_len_q=2048, seq_len_kv=2048
    )
    full = catalog.estimate_block_roofline_work(
        dict(params, sliding_window=None),
        batch_size=1,
        seq_len_q=2048,
        seq_len_kv=2048,
    )

    self.assertEqual(windowed["theoretical_flops"], full["theoretical_flops"])

  def test_sliding_window_clamps_decode_attention_and_kv_state(self):
    params = {
        "embed_dim": 1536,
        "hidden_dim": 6144,
        "num_heads": 8,
        "num_kv_heads": 1,
        "head_dim": 256,
        "sliding_window": 512,
        "qk_norm": True,
        "post_norms": True,
    }

    windowed = catalog.estimate_block_roofline_work(
        params, batch_size=1, seq_len_q=1, seq_len_kv=2048
    )
    full = catalog.estimate_block_roofline_work(
        dict(params, sliding_window=None),
        batch_size=1,
        seq_len_q=1,
        seq_len_kv=2048,
    )

    self.assertLess(windowed["theoretical_flops"], full["theoretical_flops"])
    self.assertLess(windowed["min_boundary_bytes"], full["min_boundary_bytes"])


def llama_config(**overrides: Any) -> dict[str, Any]:
  """Returns a two-layer HF config with 4 heads of 64 dims and GQA 2:1."""
  return {
      "model_type": "llama",
      "hidden_size": 256,
      "intermediate_size": 512,
      "num_hidden_layers": 2,
      "num_attention_heads": 4,
      "num_key_value_heads": 2,
      **overrides,
  }


def gemma4_wrapped_config() -> dict[str, Any]:
  """Returns a 10-layer Gemma 4 style config nested under `text_config`.

  Layers 5 and 10 are global, the last four share KV caches, and optional
  keys are explicit nulls, as in published multimodal configs.
  """
  local_layers = ["sliding_attention"] * 4
  return {
      "model_type": "gemma4",
      "vocab_size": None,
      "text_config": {
          "model_type": "gemma4_text",
          "hidden_size": 1536,
          "intermediate_size": 6144,
          "num_hidden_layers": 10,
          "num_attention_heads": 8,
          "num_key_value_heads": None,
          "num_global_key_value_heads": None,
          "head_dim": None,
          "global_head_dim": None,
          "sliding_window": 512,
          "hidden_activation": "gelu_pytorch_tanh",
          "hidden_size_per_layer_input": 256,
          "num_kv_shared_layers": 4,
          "vocab_size": None,
          "rms_norm_eps": None,
          "partial_rotary_factor": None,
          "rope_parameters": {
              "full_attention": {"partial_rotary_factor": 0.25},
              "sliding_attention": {"partial_rotary_factor": None},
          },
          "layer_types": [
              *local_layers,
              "full_attention",
              *local_layers,
              "full_attention",
          ],
      },
  }


class ScoutHfConfigTest(unittest.TestCase):

  def test_uniform_model_scouts_to_one_block_archetype(self):
    scouted = catalog.scout_hf_config(
        llama_config(), "MiniLlama", hf_repo="org/mini-llama"
    )

    block = scouted["composite_blocks"][0]
    self.assertEqual(len(scouted["composite_blocks"]), 1)
    self.assertEqual(block["id"], "block.MiniLlama.FullAttention")
    self.assertEqual(block["preset_name"], "MiniLlama")
    self.assertEqual(block["params"]["head_dim"], 64)
    self.assertEqual(block["params"]["rotary_dim"], 64)
    self.assertEqual(
        scouted["attention_layers"][0]["id"],
        "attn.M256_Hq4_Hkv2_D64_R64_Full",
    )
    self.assertEqual(scouted["mlp_layers"][0]["id"], "mlp.swiglu_M256_F512")
    self.assertEqual(
        scouted["models"]["MiniLlama"]["block_composition"],
        [{"layer_id": "block.MiniLlama.FullAttention", "count": 2}],
    )
    self.assertEqual(
        scouted["models"]["MiniLlama"]["hf_repo"], "org/mini-llama"
    )

  def test_gemma4_text_config_with_nulls_scouts_four_archetypes(self):
    scouted = catalog.scout_hf_config(
        gemma4_wrapped_config(), "Gemma4-Test10L", hf_repo="google/gemma-4-test"
    )

    self.assertIsNone(catalog.validate_catalog(scouted))
    self.assertEqual(
        [block["id"] for block in scouted["composite_blocks"]],
        [
            "block.Gemma4-Test10L.LocalProducer",
            "block.Gemma4-Test10L.GlobalProducer",
            "block.Gemma4-Test10L.LocalSharedKV",
            "block.Gemma4-Test10L.GlobalSharedKV",
        ],
    )
    self.assertIn("_QKNorm", scouted["attention_layers"][0]["id"])

  def test_gemma4_null_dimensions_fall_back_to_derived_defaults(self):
    scouted = catalog.scout_hf_config(gemma4_wrapped_config(), "Gemma4-Test10L")

    local_params = scouted["composite_blocks"][0]["params"]
    global_params = scouted["composite_blocks"][1]["params"]
    self.assertTrue(local_params["qk_norm"])
    self.assertTrue(local_params["post_norms"])
    self.assertEqual(local_params["num_kv_heads"], 8)
    # head_dim defaults to hidden_size / num_attention_heads = 1536 / 8.
    self.assertEqual(local_params["head_dim"], 192)
    self.assertEqual(local_params["rotary_dim"], 192)
    self.assertEqual(local_params["mlp_activation"], "GeGLU")
    self.assertEqual(local_params["ple_dim"], 256)
    # Only full-attention layers set a 0.25 partial rotary factor.
    self.assertEqual(global_params["rotary_dim"], 48)

  def test_local_and_global_layers_of_one_shape_share_attention_entry(self):
    hf_config = llama_config(
        sliding_window=None,
        layer_types=["sliding_attention", "full_attention"],
    )

    scouted = catalog.scout_hf_config(hf_config, "NoSwTest")

    self.assertIsNone(catalog.validate_catalog(scouted))
    self.assertEqual(len(scouted["composite_blocks"]), 2)
    self.assertEqual(len(scouted["attention_layers"]), 1)
    self.assertEqual(len(scouted["attention_layers"][0]["models"]), 2)

  def test_sliding_window_pattern_derives_local_and_global_layers(self):
    hf_config = llama_config(
        num_hidden_layers=6,
        sliding_window=512,
        sliding_window_pattern=3,
    )

    scouted = catalog.scout_hf_config(hf_config, "Pattern")

    self.assertEqual(
        scouted["models"]["Pattern"]["block_composition"],
        [
            {"layer_id": "block.Pattern.LocalSliding", "count": 4},
            {"layer_id": "block.Pattern.GlobalFull", "count": 2},
        ],
    )
    self.assertEqual(
        scouted["composite_blocks"][0]["params"]["sliding_window"], 512
    )

  def test_linear_attention_blocks_have_no_preset_shape_or_roofline(self):
    hf_config = {
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 1024,
            "intermediate_size": 3584,
            "num_hidden_layers": 8,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "partial_rotary_factor": 0.25,
            "attn_output_gate": True,
            "hidden_act": "silu",
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
        },
    }

    scouted = catalog.scout_hf_config(hf_config, "Qwen35-Test8L")

    self.assertIsNone(catalog.validate_catalog(scouted))
    linear_block, full_block = scouted["composite_blocks"]
    self.assertIsNone(linear_block["params"]["num_heads"])
    self.assertNotIn("roofline_ref_p1024", linear_block)
    self.assertIn("roofline_ref_p1024", full_block)
    self.assertEqual(
        [entry["layer_type"] for entry in scouted["attention_layers"]],
        ["GatedDeltaNet", "SelfAttention"],
    )
    self.assertIn("_GatedQ", scouted["attention_layers"][1]["id"])

  def test_partial_rotary_dim_is_rounded_to_nearest_even_in_range(self):
    cases = (
        ("even_product", 64, 0.25, 16),
        ("odd_product_rounds_down", 6, 0.5, 2),
        ("odd_product_five_rounds_down", 20, 0.25, 4),
        ("fraction_rounds_to_nearest_even", 10, 0.75, 8),
        ("product_below_two_clamps_up", 8, 0.125, 2),
        ("factor_above_one_clamps_to_head_dim", 64, 2.0, 64),
    )
    for name, head_dim, factor, expected_rotary_dim in cases:
      with self.subTest(case=name):
        hf_config = llama_config(
            head_dim=head_dim, partial_rotary_factor=factor
        )

        scouted = catalog.scout_hf_config(hf_config, "Rotary")

        self.assertEqual(
            scouted["composite_blocks"][0]["params"]["rotary_dim"],
            expected_rotary_dim,
        )

  def test_layer_specific_rotary_factor_wins_over_global_factors(self):
    hf_config = llama_config(
        partial_rotary_factor=1.0,
        rope_parameters={
            "partial_rotary_factor": 0.5,
            "full_attention": {"partial_rotary_factor": 0.25},
        },
    )

    scouted = catalog.scout_hf_config(hf_config, "Rotary")

    self.assertEqual(scouted["composite_blocks"][0]["params"]["rotary_dim"], 16)

  def test_rope_parameters_factor_wins_over_top_level_factor(self):
    hf_config = llama_config(
        partial_rotary_factor=1.0,
        rope_parameters={"partial_rotary_factor": 0.5},
    )

    scouted = catalog.scout_hf_config(hf_config, "Rotary")

    self.assertEqual(scouted["composite_blocks"][0]["params"]["rotary_dim"], 32)

  def test_invalid_partial_rotary_factor_is_rejected(self):
    for factor in (0.0, -1.0, float("nan"), "0.5"):
      with self.subTest(factor=factor):
        hf_config = llama_config(partial_rotary_factor=factor)

        with self.assertRaisesRegex(ValueError, "partial_rotary_factor must"):
          catalog.scout_hf_config(hf_config, "Rotary")

  def test_missing_required_dimension_is_rejected(self):
    hf_config = llama_config()
    del hf_config["hidden_size"]

    with self.assertRaisesRegex(
        ValueError, "requires a positive integer 'hidden_size', got None"
    ):
      catalog.scout_hf_config(hf_config, "Broken")

  def test_config_that_cannot_form_a_valid_catalog_is_rejected(self):
    hf_config = llama_config(head_dim=63)

    with self.assertRaisesRegex(ValueError, r"head_dim \(63\) must be even"):
      catalog.scout_hf_config(hf_config, "OddHead")

  def test_partial_rotary_factor_needs_head_dim_of_at_least_two(self):
    hf_config = llama_config(head_dim=1, partial_rotary_factor=0.5)

    with self.assertRaisesRegex(
        ValueError, "partial_rotary_factor requires head_dim >= 2, got 1"
    ):
      catalog.scout_hf_config(hf_config, "Rotary")

  def test_empty_model_name_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "model_name must be a non-empty"):
      catalog.scout_hf_config(llama_config(), "")

  def test_normalization_flags_follow_config_keys_then_model_family(self):
    cases = (
        ("plain_family_has_no_norms", {}, (False, False)),
        ("explicit_qk_norm", {"qk_norm": True}, (True, False)),
        ("legacy_qk_norm_key", {"attn_qk_norm": True}, (True, False)),
        ("explicit_post_norms", {"post_norms": True}, (False, True)),
        ("four_block_norms", {"num_block_norms": 4}, (False, True)),
        ("gemma_family", {"model_type": "gemma4_text"}, (True, True)),
        ("qwen_family", {"model_type": "qwen3_5_text"}, (True, False)),
        (
            "explicit_false_overrides_family",
            {
                "model_type": "gemma4_text",
                "qk_norm": False,
                "post_norms": False,
            },
            (False, False),
        ),
    )
    for name, overrides, expected_flags in cases:
      with self.subTest(case=name):
        scouted = catalog.scout_hf_config(llama_config(**overrides), "Norms")

        params = scouted["composite_blocks"][0]["params"]
        self.assertEqual(
            (params["qk_norm"], params["post_norms"]), expected_flags
        )

  def test_shared_key_value_projection_applies_to_global_layers_only(self):
    hf_config = llama_config(
        attention_k_eq_v=True,
        sliding_window=512,
        layer_types=["sliding_attention", "full_attention"],
    )

    scouted = catalog.scout_hf_config(hf_config, "KeqV")

    local_block, global_block = scouted["composite_blocks"]
    self.assertFalse(local_block["params"]["k_eq_v"])
    self.assertTrue(global_block["params"]["k_eq_v"])
    self.assertEqual(
        [entry["id"] for entry in scouted["attention_layers"]],
        [
            "attn.M256_Hq4_Hkv2_D64_R64_W512",
            "attn.M256_Hq4_Hkv2_D64_R64_Full_KeqV",
        ],
    )

  def test_vocabulary_and_tied_embeddings_prefer_text_config_values(self):
    cases = (
        ("defaults", llama_config(), (32000, True)),
        (
            "flat_config_values",
            llama_config(vocab_size=1000, tie_word_embeddings=False),
            (1000, False),
        ),
        (
            "wrapper_values_fill_in",
            {
                "vocab_size": 2000,
                "tie_word_embeddings": False,
                "text_config": llama_config(),
            },
            (2000, False),
        ),
        (
            "text_config_values_win",
            {
                "vocab_size": 2000,
                "tie_word_embeddings": False,
                "text_config": llama_config(
                    vocab_size=1000, tie_word_embeddings=True
                ),
            },
            (1000, True),
        ),
    )
    for name, hf_config, expected_values in cases:
      with self.subTest(case=name):
        scouted = catalog.scout_hf_config(hf_config, "Vocab")

        model = scouted["models"]["Vocab"]
        self.assertEqual(
            (model["vocab_size"], model["tie_word_embeddings"]),
            expected_values,
        )


class MergeScoutedIntoCatalogTest(unittest.TestCase):

  def test_merge_adds_scouted_model_blocks_and_layers(self):
    scouted = catalog.scout_hf_config(llama_config(), "MiniLlama")

    merged = catalog.merge_scouted_into_catalog(tiny_catalog(), scouted)

    self.assertEqual(sorted(merged["models"]), ["MiniLlama", "Tiny"])
    self.assertEqual(
        [block["id"] for block in merged["composite_blocks"]],
        [
            "block.Tiny.Local",
            "block.Tiny.Global",
            "block.MiniLlama.FullAttention",
        ],
    )
    self.assertEqual(len(merged["attention_layers"]), 1)
    self.assertEqual(len(merged["mlp_layers"]), 1)

  def test_merge_does_not_mutate_base_catalog(self):
    base = tiny_catalog()
    scouted = catalog.scout_hf_config(llama_config(), "MiniLlama")

    catalog.merge_scouted_into_catalog(base, scouted)

    self.assertEqual(base, tiny_catalog())

  def test_merging_same_scouted_model_twice_is_idempotent(self):
    scouted = catalog.scout_hf_config(llama_config(), "MiniLlama")
    merged_once = catalog.merge_scouted_into_catalog(tiny_catalog(), scouted)

    merged_twice = catalog.merge_scouted_into_catalog(merged_once, scouted)

    self.assertEqual(merged_twice, merged_once)

  def test_second_model_with_same_shape_shares_attention_entry(self):
    first = catalog.scout_hf_config(llama_config(), "MiniLlama")
    second = catalog.scout_hf_config(llama_config(), "MiniLlama2")
    merged_first = catalog.merge_scouted_into_catalog(tiny_catalog(), first)

    merged = catalog.merge_scouted_into_catalog(merged_first, second)

    self.assertEqual(len(merged["attention_layers"]), 1)
    self.assertEqual(
        [item["model"] for item in merged["attention_layers"][0]["models"]],
        ["MiniLlama", "MiniLlama2"],
    )

  def test_scouted_model_merges_into_checked_in_catalog(self):
    base = catalog.load_json_object(REPO_CATALOG)
    scouted = catalog.scout_hf_config(llama_config(), "MiniLlama")

    merged = catalog.merge_scouted_into_catalog(base, scouted)

    self.assertIn("MiniLlama", merged["models"])
    self.assertEqual(len(merged["models"]), 11)

  def test_invalid_base_catalog_is_rejected(self):
    scouted = catalog.scout_hf_config(llama_config(), "MiniLlama")
    base = with_value(tiny_catalog(), ("catalog_id",), "")

    with self.assertRaisesRegex(ValueError, "base_catalog: missing non-empty"):
      catalog.merge_scouted_into_catalog(base, scouted)

  def test_merge_preserves_and_deduplicates_softmax_layers(self):
    scouted = catalog.scout_hf_config(llama_config(), "MiniLlama")
    scouted["softmax_layers"] = [{
        "id": "softmax.vocab_V32000",
        "layer_type": "Softmax",
        "params": {"vocab_size": 32000},
        "models": [{"model": "MiniLlama", "layers": 1}],
    }]

    merged_once = catalog.merge_scouted_into_catalog(tiny_catalog(), scouted)
    merged_twice = catalog.merge_scouted_into_catalog(merged_once, scouted)

    self.assertEqual(len(merged_twice["softmax_layers"]), 1)
    self.assertEqual(
        merged_twice["softmax_layers"][0]["models"],
        [{"model": "MiniLlama", "layers": 1}],
    )


class ResolveSuiteTest(TempDirTestCase):

  def test_models_expand_into_one_preset_per_block(self):
    suites_dir = write_tiny_registry(self.tmp)

    resolved = catalog.resolve_suite(
        {"name": "tiny-suite", "models": ["Tiny"]}, suites_dir
    )

    self.assertEqual(
        resolved["presets"],
        [
            {
                "name": "Tiny",
                "layer_id": "block.Tiny.Local",
                "num_heads": 4,
                "head_dim": 16,
                "hidden_dim": 128,
                "num_kv_heads": 2,
                "embed_dim": 64,
                "sliding_window": 32,
                "eps": 1e-6,
                "mlp_activation": "swiglu",
                "qk_norm": False,
                "post_norms": False,
            },
            {
                "name": "Tiny-Global",
                "layer_id": "block.Tiny.Global",
                "num_heads": 4,
                "head_dim": 16,
                "hidden_dim": 128,
                "num_kv_heads": 4,
                "embed_dim": 64,
                "sliding_window": 0,
                "eps": 1e-6,
                "mlp_activation": "swiglu",
                "qk_norm": False,
                "post_norms": False,
            },
        ],
    )

  def test_models_record_block_multiplicities_as_layer_weights(self):
    suites_dir = write_tiny_registry(self.tmp)

    resolved = catalog.resolve_suite(
        {"name": "tiny-suite", "models": ["Tiny"]}, suites_dir
    )

    self.assertEqual(
        resolved["model_layer_weights"],
        {
            "Tiny": [
                {"layer_id": "block.Tiny.Local", "preset": "Tiny", "count": 2},
                {
                    "layer_id": "block.Tiny.Global",
                    "preset": "Tiny-Global",
                    "count": 1,
                },
            ],
        },
    )
    self.assertEqual(resolved["catalog_id"], "tiny-catalog")

  def test_catalog_suite_defaults_to_fp32_gate_and_generic_threads(self):
    suites_dir = write_tiny_registry(self.tmp)

    resolved = catalog.resolve_suite(
        {"name": "tiny-suite", "models": ["Tiny"]}, suites_dir
    )

    self.assertEqual(resolved["dtype"], "fp32")
    self.assertEqual(resolved["quality_gate"], {"rtol": 1e-4, "atol": 1e-5})
    self.assertEqual(resolved["thread_counts"], [1, 4, 8, 16])
    self.assertEqual(resolved["cliff_profile"]["name"], "none")

  def test_explicit_layer_ids_select_single_blocks(self):
    suites_dir = write_tiny_registry(self.tmp)

    resolved = catalog.resolve_suite(
        {"name": "one-block", "layer_ids": ["block.Tiny.Global"]}, suites_dir
    )

    self.assertEqual(
        [preset["name"] for preset in resolved["presets"]], ["Tiny-Global"]
    )
    self.assertEqual(resolved["model_layer_weights"], {})

  def test_machine_override_replaces_thread_counts_and_ceilings(self):
    suites_dir = write_tiny_registry(self.tmp)
    suite = {
        "name": "tiny-suite",
        "models": ["Tiny"],
        "thread_counts": [2],
        "ceilings_file": "suite_ceilings.json",
    }

    resolved = catalog.resolve_suite(suite, suites_dir, machine_override="box")

    self.assertEqual(resolved["machine"], "box")
    self.assertEqual(resolved["thread_counts"], [1, 4])
    self.assertEqual(resolved["ceilings_file"], "")
    self.assertEqual(
        resolved["machine_profile"]["physical_cores_per_domain"], 4
    )

  def test_suite_machine_keeps_thread_counts_the_suite_defines(self):
    suites_dir = write_tiny_registry(self.tmp)
    suite = {
        "name": "tiny-suite",
        "models": ["Tiny"],
        "machine": "box",
        "thread_counts": [2],
    }

    resolved = catalog.resolve_suite(suite, suites_dir)

    self.assertEqual(resolved["thread_counts"], [2])

  def test_regime_override_sets_sweep_and_keeps_only_matching_families(self):
    suites_dir = write_tiny_registry(self.tmp)
    suite = {"name": "tiny-suite", "models": ["Tiny"], "seq_lengths": [4]}

    resolved = catalog.resolve_suite(
        suite, suites_dir, regime_override="decode_only"
    )

    self.assertEqual(resolved["batch_sizes"], [1])
    self.assertEqual(resolved["seq_lengths"], [8])
    self.assertEqual(
        resolved["families"],
        [
            "BM_ScaledDotProductAttention_Decode",
            "BM_SelfAttention_Decode",
            "BM_TransformerBlock_Decode",
        ],
    )

  def test_suite_regime_keeps_sweep_points_the_suite_defines(self):
    suites_dir = write_tiny_registry(self.tmp)
    suite = {
        "name": "tiny-suite",
        "models": ["Tiny"],
        "regime": "short",
        "seq_lengths": [4],
    }

    resolved = catalog.resolve_suite(suite, suites_dir)

    self.assertEqual(resolved["seq_lengths"], [4])
    self.assertEqual(resolved["batch_sizes"], [1])

  def test_regime_without_matching_family_is_rejected(self):
    suites_dir = write_tiny_registry(self.tmp)
    suite = {
        "name": "tiny-suite",
        "models": ["Tiny"],
        "families": ["BM_RmsNorm"],
    }

    with self.assertRaisesRegex(
        ValueError, "zero families matching regime 'decode_only'"
    ):
      catalog.resolve_suite(suite, suites_dir, regime_override="decode_only")

  def test_cliff_sweep_adds_perturbed_variants_after_each_preset(self):
    suites_dir = write_tiny_registry(self.tmp)

    resolved = catalog.resolve_suite(
        {"name": "tiny-suite", "models": ["Tiny"]},
        suites_dir,
        cliff_override="plus_minus_8",
    )

    self.assertEqual(
        [preset["name"] for preset in resolved["presets"]],
        [
            "Tiny",
            "Tiny__embed_dim_m8",
            "Tiny__embed_dim_p8",
            "Tiny-Global",
            "Tiny-Global__embed_dim_m8",
            "Tiny-Global__embed_dim_p8",
        ],
    )
    minus_variant = resolved["presets"][1]
    self.assertEqual(minus_variant["embed_dim"], 56)
    self.assertEqual(minus_variant["cliff_parent"], "Tiny")
    self.assertEqual(minus_variant["cliff_dim"], "embed_dim")
    self.assertEqual(minus_variant["cliff_delta"], -8)

  def test_identical_blocks_are_deduplicated_on_request(self):
    local_params = tiny_catalog()["composite_blocks"][0]["params"]
    twin_catalog = with_value(
        tiny_catalog(), ("composite_blocks", 1, "params"), local_params
    )
    suites_dir = write_tiny_registry(self.tmp, twin_catalog)
    suite = {
        "name": "tiny-suite",
        "models": ["Tiny"],
        "deduplicate_identical_presets": True,
    }

    resolved = catalog.resolve_suite(suite, suites_dir)

    self.assertEqual(
        [preset["name"] for preset in resolved["presets"]], ["Tiny"]
    )
    self.assertEqual(
        resolved["model_layer_weights"]["Tiny"][1],
        {
            "layer_id": "block.Tiny.Global",
            "preset": "Tiny",
            "count": 1,
            "deduplicated_from": "Tiny-Global",
        },
    )

  def test_identical_blocks_stay_separate_by_default(self):
    local_params = tiny_catalog()["composite_blocks"][0]["params"]
    twin_catalog = with_value(
        tiny_catalog(), ("composite_blocks", 1, "params"), local_params
    )
    suites_dir = write_tiny_registry(self.tmp, twin_catalog)

    resolved = catalog.resolve_suite(
        {"name": "tiny-suite", "models": ["Tiny"]}, suites_dir
    )

    self.assertEqual(
        [preset["name"] for preset in resolved["presets"]],
        ["Tiny", "Tiny-Global"],
    )

  def test_block_without_attention_heads_is_skipped_as_unsupported(self):
    linear_catalog = with_value(
        tiny_catalog(), ("composite_blocks", 1, "params", "num_heads"), None
    )
    suites_dir = write_tiny_registry(self.tmp, linear_catalog)

    resolved = catalog.resolve_suite(
        {"name": "tiny-suite", "models": ["Tiny"]}, suites_dir
    )

    self.assertEqual(
        [preset["name"] for preset in resolved["presets"]], ["Tiny"]
    )
    self.assertEqual(resolved["skipped_layers"], ["block.Tiny.Global"])
    self.assertEqual(
        resolved["model_layer_weights"]["Tiny"][1],
        {
            "layer_id": "block.Tiny.Global",
            "preset": None,
            "count": 1,
            "unsupported": True,
        },
    )

  def test_partial_rotary_block_is_flagged_as_approximated(self):
    partial_catalog = with_value(
        tiny_catalog(), ("composite_blocks", 0, "params", "rotary_dim"), 8
    )
    suites_dir = write_tiny_registry(self.tmp, partial_catalog)

    resolved = catalog.resolve_suite(
        {"name": "tiny-suite", "models": ["Tiny"]}, suites_dir
    )

    self.assertEqual(
        resolved["approximated_presets"], {"Tiny": ["partial_rotary_dim=8/16"]}
    )
    self.assertEqual(
        resolved["presets"][0]["approximated_features"],
        ["partial_rotary_dim=8/16"],
    )

  def test_cliff_sweep_leaves_presets_without_the_target_dimension_alone(self):
    suites_dir = write_tiny_registry(self.tmp)
    suite = {"name": "inline", "presets": [{"name": "NoEmbed", "num_heads": 4}]}

    resolved = catalog.resolve_suite(
        suite, suites_dir, cliff_override="plus_minus_8"
    )

    self.assertEqual(resolved["presets"], [{"name": "NoEmbed", "num_heads": 4}])

  def test_cliff_sweep_skips_variants_that_would_not_stay_positive(self):
    suites_dir = write_tiny_registry(self.tmp)
    suite = {"name": "inline", "presets": [{"name": "Small", "embed_dim": 8}]}

    resolved = catalog.resolve_suite(
        suite, suites_dir, cliff_override="plus_minus_8"
    )

    self.assertEqual(
        [preset["name"] for preset in resolved["presets"]],
        ["Small", "Small__embed_dim_p8"],
    )

  def test_suite_selecting_only_unsupported_blocks_is_rejected(self):
    linear_catalog = with_value(
        tiny_catalog(), ("composite_blocks", 1, "params", "num_heads"), None
    )
    suites_dir = write_tiny_registry(self.tmp, linear_catalog)
    suite = {"name": "linear-only", "layer_ids": ["block.Tiny.Global"]}

    with self.assertRaisesRegex(
        ValueError, "Suite linear-only resolved to zero runnable presets"
    ):
      catalog.resolve_suite(suite, suites_dir)

  def test_non_object_suite_is_rejected(self):
    with self.assertRaisesRegex(ValueError, "Suite must be a JSON object"):
      catalog.resolve_suite(["Tiny"], self.tmp)

  def test_unknown_model_is_rejected(self):
    suites_dir = write_tiny_registry(self.tmp)

    with self.assertRaisesRegex(ValueError, "references unknown model 'Nope'"):
      catalog.resolve_suite({"name": "bad", "models": ["Nope"]}, suites_dir)

  def test_unknown_layer_id_is_rejected(self):
    suites_dir = write_tiny_registry(self.tmp)

    with self.assertRaisesRegex(
        ValueError, "Unknown composite_block layer_id 'block.Nope'"
    ):
      catalog.resolve_suite(
          {"name": "bad", "layer_ids": ["block.Nope"]}, suites_dir
      )

  def test_unknown_profile_error_lists_known_profiles(self):
    suites_dir = write_tiny_registry(self.tmp)

    with self.assertRaisesRegex(
        catalog.UnknownProfileError,
        r"Unknown machine_threading 'laptop' in .*hyperparams.json; "
        r"known: box$",
    ) as raised:
      catalog.resolve_suite(
          {"name": "tiny-suite", "models": ["Tiny"]},
          suites_dir,
          machine_override="laptop",
      )
    self.assertEqual(raised.exception.kind, "machine_threading")
    self.assertEqual(raised.exception.name, "laptop")
    self.assertEqual(raised.exception.known, ("box",))

  def test_unknown_regime_quant_scheme_and_cliff_sweep_are_rejected(self):
    suites_dir = write_tiny_registry(self.tmp)
    suite = {"name": "tiny-suite", "models": ["Tiny"]}
    cases = (
        ({"regime_override": "nope"}, "Unknown regime 'nope'"),
        ({"quant_override": "nope"}, "Unknown quant_scheme 'nope'"),
        ({"cliff_override": "nope"}, "Unknown cliff_sweep 'nope'"),
    )
    for overrides, message in cases:
      with self.subTest(overrides=overrides):
        with self.assertRaisesRegex(catalog.UnknownProfileError, message):
          catalog.resolve_suite(suite, suites_dir, **overrides)

  def test_malformed_suite_fields_are_rejected(self):
    suites_dir = write_tiny_registry(self.tmp)
    cases = (
        ("numeric_preset", {"presets": ["Tiny", 7]}, "preset must be a name"),
        ("unnamed_preset", {"presets": [{"embed_dim": 8}]}, "with a 'name'"),
        (
            "repeated_preset",
            {"presets": ["Tiny", {"name": "Tiny", "embed_dim": 8}]},
            "Suite bad names preset 'Tiny' more than once",
        ),
        ("presets_not_a_list", {"presets": "Tiny"}, "'presets' must be a list"),
        ("numeric_family", {"families": [3]}, "'families' must be a list"),
        ("numeric_model", {"models": [3]}, "'models' must be a list of names"),
        (
            "layer_ids_not_a_list",
            {"layer_ids": "block.Tiny.Local"},
            "'layer_ids' must be a list of names",
        ),
        ("numeric_catalog", {"catalog": 5}, "'catalog' must be a string: 5"),
        (
            "regime_list",
            {"regime": ["short"]},
            r"'regime' must be a string: \['short'\]",
        ),
        ("zero_batch_size", {"batch_sizes": [0]}, "batch_sizes contains"),
        ("empty_seq_lengths", {"seq_lengths": []}, "seq_lengths must be"),
    )
    for name, fields, message in cases:
      with self.subTest(case=name):
        with self.assertRaisesRegex(ValueError, message):
          catalog.resolve_suite({"name": "bad", **fields}, suites_dir)

  def test_null_or_empty_registry_paths_select_the_default_files(self):
    suites_dir = write_tiny_registry(self.tmp)
    for unset in (None, ""):
      with self.subTest(unset=unset):
        suite = {
            "name": "tiny-suite",
            "models": ["Tiny"],
            "catalog": unset,
            "hyperparams": unset,
        }

        resolved = catalog.resolve_suite(suite, suites_dir)

        self.assertEqual(resolved["catalog_id"], "tiny-catalog")
        self.assertEqual(resolved["quant_scheme"], "fp32")

  def test_inline_suite_without_overrides_is_returned_as_a_copy(self):
    suite = {"name": "inline", "presets": ["TinyCI"], "families": ["BM_RoPE"]}

    resolved = catalog.resolve_suite(suite, self.tmp)

    self.assertEqual(resolved, suite)
    self.assertIsNot(resolved, suite)

  def test_inline_suite_with_override_binds_registry_profile(self):
    suites_dir = write_tiny_registry(self.tmp)
    suite = {"name": "inline", "presets": ["TinyCI"]}

    resolved = catalog.resolve_suite(suite, suites_dir, machine_override="box")

    self.assertEqual(resolved["thread_counts"], [1, 4])
    self.assertEqual(resolved["presets"], ["TinyCI"])
    self.assertNotIn("catalog_id", resolved)

  def test_inline_suite_naming_a_profile_binds_it_from_the_registry(self):
    suites_dir = write_tiny_registry(self.tmp)
    cliff_profile = {
        "name": "plus_minus_8",
        "deltas": [-8, 0, 8],
        "target_dims": ["embed_dim"],
    }
    cases = (
        ("machine", "box", "thread_counts", [1, 4]),
        ("regime", "short", "seq_lengths", [64]),
        ("quant_scheme", "fp32", "dtype", "fp32"),
        ("cliff_sweep", "plus_minus_8", "cliff_profile", cliff_profile),
    )
    for profile_key, profile, resolved_key, expected in cases:
      with self.subTest(profile_key=profile_key):
        suite = {"name": "inline", "presets": ["TinyCI"], profile_key: profile}

        resolved = catalog.resolve_suite(suite, suites_dir)

        self.assertEqual(resolved[resolved_key], expected)

  def test_inline_suite_naming_an_unknown_profile_is_rejected(self):
    suites_dir = write_tiny_registry(self.tmp)
    suite = {"name": "inline", "presets": ["TinyCI"], "regime": "nope"}

    with self.assertRaisesRegex(
        catalog.UnknownProfileError, "Unknown regime 'nope'"
    ):
      catalog.resolve_suite(suite, suites_dir)

  def test_missing_registry_file_raises_os_error(self):
    suites_dir = self.tmp / "suites"
    suites_dir.mkdir()

    with self.assertRaisesRegex(FileNotFoundError, "gemma_qwen_edge.json"):
      catalog.resolve_suite({"name": "bad", "models": ["Tiny"]}, suites_dir)


class ResolveRepoSuitesTest(unittest.TestCase):

  def test_mixed_name_and_inline_presets_expand_only_inline_ones(self):
    suite = {
        "name": "mixed-cliff",
        "presets": [
            "TinyCI",
            {
                "name": "Custom",
                "num_heads": 4,
                "head_dim": 64,
                "num_kv_heads": 2,
                "embed_dim": 256,
                "hidden_dim": 512,
            },
        ],
    }

    resolved = catalog.resolve_suite(
        suite, SUITES_DIR, cliff_override="tile_boundaries"
    )

    names = [catalog.preset_name(preset) for preset in resolved["presets"]]
    self.assertEqual(names[0], "TinyCI")
    self.assertIn("Custom__embed_dim_m16", names)
    self.assertIn("Custom__hidden_dim_p16", names)
    self.assertEqual(len(names), 10)

  def test_gemma4_31b_quant_and_cliff_overrides(self):
    suite = catalog.load_json_object(
        SUITES_DIR / "gemma4-31b-sapphire-rapids.json"
    )

    resolved = catalog.resolve_suite(
        suite,
        SUITES_DIR,
        quant_override="qb4w_b32",
        cliff_override="tile_boundaries",
    )

    self.assertEqual(len(resolved["presets"]), 18)
    self.assertEqual(resolved["dtype"], "int4_block")
    self.assertAlmostEqual(resolved["quality_gate"]["min_cosine"], 0.99)
    self.assertIn(
        "k_eq_v", resolved["approximated_presets"]["Gemma4-31B-Global"]
    )

  def test_gemma4_31b_decode_regime_override_keeps_decode_families(self):
    suite = catalog.load_json_object(
        SUITES_DIR / "gemma4-31b-sapphire-rapids.json"
    )

    resolved = catalog.resolve_suite(
        suite, SUITES_DIR, regime_override="decode_ctx32768"
    )

    self.assertEqual(resolved["seq_lengths"], [32768])
    self.assertEqual(
        resolved["families"],
        [
            "BM_ScaledDotProductAttention_Decode",
            "BM_SelfAttention_Decode",
            "BM_TransformerBlock_Decode",
        ],
    )

  def test_starter_suite_resolves_local_and_global_archetype_presets(self):
    suite = catalog.load_json_object(SUITES_DIR / "edge-starter-models.json")

    resolved = catalog.resolve_suite(suite, SUITES_DIR)

    preset_names = {preset["name"] for preset in resolved["presets"]}
    self.assertLessEqual(
        {
            "Gemma3-270M",
            "Gemma3-270M-Global",
            "Gemma3-1B",
            "Gemma3-1B-Global",
            "Gemma4-E2B",
            "Gemma4-E2B-Global",
        },
        preset_names,
    )
    weights = resolved["model_layer_weights"]
    self.assertLessEqual(
        {weight["preset"] for weight in weights["Gemma4-E2B"]}, preset_names
    )
    self.assertEqual(
        sum(weight["count"] for weight in weights["Qwen3.5-0.8B"]), 24
    )

  def test_starter_suite_layer_weights_mark_unsupported_blocks(self):
    suite = catalog.load_json_object(SUITES_DIR / "edge-starter-models.json")
    resolved = catalog.resolve_suite(suite, SUITES_DIR)
    preset_names = {preset["name"] for preset in resolved["presets"]}
    weights = resolved["model_layer_weights"]

    gemma_weights = weights["Gemma4-E2B"]
    self.assertEqual(sum(w["count"] for w in gemma_weights), 35)
    self.assertTrue(all(not w.get("unsupported") for w in gemma_weights))
    self.assertTrue(all(w["preset"] in preset_names for w in gemma_weights))

    qwen_weights = weights["Qwen3.5-0.8B"]
    supported_layers = sum(
        w["count"] for w in qwen_weights if not w.get("unsupported")
    )
    total_layers = sum(w["count"] for w in qwen_weights)
    self.assertEqual(supported_layers, 6)
    self.assertEqual(total_layers, 24)

  def test_epyc_override_binds_epyc_threads_without_ceilings(self):
    suite = catalog.load_json_object(SUITES_DIR / "gemma4-e2b-cpu.json")

    resolved = catalog.resolve_suite(
        suite, SUITES_DIR, machine_override="epyc-7443p"
    )

    self.assertEqual(resolved["machine"], "epyc-7443p")
    self.assertEqual(resolved["thread_counts"], [1, 4, 8, 12, 24])
    self.assertEqual(resolved["ceilings_file"], "")

  def test_sapphire_rapids_override_binds_existing_ceilings_file(self):
    suite = catalog.load_json_object(SUITES_DIR / "gemma4-e2b-cpu.json")

    resolved = catalog.resolve_suite(
        suite, SUITES_DIR, machine_override="sapphire-rapids"
    )

    self.assertEqual(resolved["machine"], "sapphire-rapids")
    self.assertEqual(
        Path(resolved["ceilings_file"]), SAPPHIRE_RAPIDS_CEILINGS.resolve()
    )

  def test_epyc_override_clears_ceilings_of_sapphire_rapids_suite(self):
    suite = catalog.load_json_object(
        SUITES_DIR / "gemma4-e2b-sapphire-rapids.json"
    )

    resolved = catalog.resolve_suite(
        suite, SUITES_DIR, machine_override="epyc-7443p"
    )

    self.assertEqual(resolved["ceilings_file"], "")


def run_catalog_cli(argv: Sequence[str]) -> tuple[int, str, str]:
  """Runs `catalog.main(argv)`; returns `(exit_code, stdout, stderr)`."""
  stdout = io.StringIO()
  stderr = io.StringIO()
  with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
    exit_code = catalog.main(argv)
  return exit_code, stdout.getvalue(), stderr.getvalue()


class CatalogCliTest(TempDirTestCase):

  def test_validate_reports_counts_of_validated_files(self):
    suites_dir = write_tiny_registry(self.tmp)
    (suites_dir / "tiny.json").write_text(
        json.dumps({"name": "tiny", "models": ["Tiny"], "regime": "short"}),
        encoding="utf-8",
    )

    exit_code, stdout, _ = run_catalog_cli(
        ["validate", "--layer-root", str(self.tmp)]
    )

    self.assertEqual(exit_code, 0)
    self.assertIn(
        "VALIDATED 1 catalog(s), 1 hyperparam registry, 1 suite(s)", stdout
    )

  def test_validate_accepts_checked_in_layer_configs(self):
    exit_code, stdout, _ = run_catalog_cli(
        ["validate", "--layer-root", str(LAYER_ROOT)]
    )

    self.assertEqual(exit_code, 0)
    self.assertIn("VALIDATED", stdout)

  def test_validate_fails_for_layer_root_without_catalog(self):
    layer_root = self.tmp / "absent"

    exit_code, stdout, stderr = run_catalog_cli(
        ["validate", "--layer-root", str(layer_root)]
    )

    self.assertEqual(exit_code, 1)
    self.assertEqual(stdout, "")
    self.assertEqual(
        stderr,
        "[aeb.catalog] ERROR: No layer catalog JSON found in "
        f"{layer_root / 'catalog'}\n",
    )

  def test_validate_fails_with_one_line_error_for_broken_suite(self):
    suites_dir = write_tiny_registry(self.tmp)
    (suites_dir / "broken.json").write_text(
        json.dumps({"name": "broken", "models": ["Nope"]}), encoding="utf-8"
    )

    exit_code, _, stderr = run_catalog_cli(
        ["validate", "--layer-root", str(self.tmp)]
    )

    self.assertEqual(exit_code, 1)
    self.assertRegex(
        stderr, r"^\[aeb.catalog\] ERROR: Suite broken references unknown model"
    )

  def test_summary_prints_table_sizes_and_block_composition(self):
    write_tiny_registry(self.tmp)
    catalog_path = self.tmp / "catalog" / "gemma_qwen_edge.json"

    exit_code, stdout, _ = run_catalog_cli(
        ["summary", "--catalog", str(catalog_path)]
    )

    self.assertEqual(exit_code, 0)
    self.assertIn("Catalog: tiny-catalog (1 models)", stdout)
    self.assertIn("composite_blocks    :   2", stdout)
    self.assertIn("( 3L): 2x Tiny.Local, 1x Tiny.Global", stdout)

  def test_summary_lists_models_of_checked_in_catalog(self):
    exit_code, stdout, _ = run_catalog_cli(
        ["summary", "--catalog", str(REPO_CATALOG)]
    )

    self.assertEqual(exit_code, 0)
    self.assertIn("Gemma4-E2B", stdout)

  def test_validate_defaults_to_the_checked_in_layer_directory(self):
    exit_code, stdout, _ = run_catalog_cli(["validate"])

    self.assertEqual(exit_code, 0)
    self.assertIn(f"under {LAYER_ROOT}\n", stdout)

  def test_summary_defaults_to_the_checked_in_catalog(self):
    exit_code, stdout, _ = run_catalog_cli(["summary"])

    self.assertEqual(exit_code, 0)
    self.assertRegex(stdout, r"^Catalog: \S+ \(10 models\)\n")

  def test_scout_writes_scouted_catalog_to_out_file(self):
    hf_path = self.tmp / "config.json"
    hf_path.write_text(json.dumps(llama_config()), encoding="utf-8")
    out_path = self.tmp / "scouted.json"

    exit_code, _, _ = run_catalog_cli([
        "scout",
        "--hf-config",
        str(hf_path),
        "--model-name",
        "MiniLlama",
        "--out",
        str(out_path),
    ])

    self.assertEqual(exit_code, 0)
    self.assertIn("MiniLlama", load_strict_json(out_path)["models"])

  def test_scout_prints_scouted_catalog_without_out_file(self):
    hf_path = self.tmp / "config.json"
    hf_path.write_text(json.dumps(llama_config()), encoding="utf-8")

    exit_code, stdout, _ = run_catalog_cli(
        ["scout", "--hf-config", str(hf_path), "--model-name", "MiniLlama"]
    )

    self.assertEqual(exit_code, 0)
    self.assertEqual(json.loads(stdout)["catalog_id"], "scouted-minillama")

  def test_scout_merges_into_existing_catalog_in_place(self):
    hf_path = self.tmp / "config.json"
    hf_path.write_text(json.dumps(llama_config()), encoding="utf-8")
    catalog_path = self.tmp / "catalog.json"
    catalog_path.write_text(json.dumps(tiny_catalog()), encoding="utf-8")

    exit_code, stdout, _ = run_catalog_cli([
        "scout",
        "--hf-config",
        str(hf_path),
        "--model-name",
        "MiniLlama",
        "--merge-into",
        str(catalog_path),
    ])

    self.assertEqual(exit_code, 0)
    self.assertIn(f"Merged MiniLlama into {catalog_path}", stdout)
    self.assertEqual(
        sorted(load_strict_json(catalog_path)["models"]), ["MiniLlama", "Tiny"]
    )

  def test_scout_merge_with_out_file_leaves_base_catalog_untouched(self):
    hf_path = self.tmp / "config.json"
    hf_path.write_text(json.dumps(llama_config()), encoding="utf-8")
    catalog_path = self.tmp / "catalog.json"
    catalog_path.write_text(json.dumps(tiny_catalog()), encoding="utf-8")
    out_path = self.tmp / "merged.json"

    exit_code, _, _ = run_catalog_cli([
        "scout",
        "--hf-config",
        str(hf_path),
        "--model-name",
        "MiniLlama",
        "--merge-into",
        str(catalog_path),
        "--out",
        str(out_path),
    ])

    self.assertEqual(exit_code, 0)
    self.assertEqual(load_strict_json(catalog_path), tiny_catalog())
    self.assertIn("MiniLlama", load_strict_json(out_path)["models"])

  def test_scout_fails_with_one_line_error_for_unusable_config(self):
    hf_path = self.tmp / "config.json"
    hf_path.write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")

    exit_code, _, stderr = run_catalog_cli(
        ["scout", "--hf-config", str(hf_path), "--model-name", "Broken"]
    )

    self.assertEqual(exit_code, 1)
    self.assertRegex(
        stderr, r"^\[aeb.catalog\] ERROR: HF config requires a positive integer"
    )

  def test_resolve_writes_resolved_suite_to_out_file(self):
    out_path = self.tmp / "nested" / "resolved.json"

    exit_code, _, _ = run_catalog_cli([
        "resolve",
        "--suite",
        str(SUITES_DIR / "gemma4-e2b-cpu.json"),
        "--machine",
        "epyc-7443p",
        "--out",
        str(out_path),
    ])

    self.assertEqual(exit_code, 0)
    self.assertEqual(load_strict_json(out_path)["machine"], "epyc-7443p")

  def test_resolve_prints_resolved_suite_without_out_file(self):
    suites_dir = write_tiny_registry(self.tmp)
    suite_path = suites_dir / "tiny.json"
    suite_path.write_text(
        json.dumps({"name": "tiny", "models": ["Tiny"]}), encoding="utf-8"
    )

    exit_code, stdout, _ = run_catalog_cli(
        ["resolve", "--suite", str(suite_path), "--regime", "decode_only"]
    )

    self.assertEqual(exit_code, 0)
    self.assertEqual(json.loads(stdout)["seq_lengths"], [8])

  def test_resolve_fails_with_one_line_error_for_unknown_machine(self):
    exit_code, stdout, stderr = run_catalog_cli([
        "resolve",
        "--suite",
        str(SUITES_DIR / "gemma4-e2b-cpu.json"),
        "--machine",
        "laptop",
    ])

    self.assertEqual(exit_code, 1)
    self.assertEqual(stdout, "")
    self.assertRegex(
        stderr,
        r"^\[aeb.catalog\] ERROR: Unknown machine_threading 'laptop' in "
        r".*; known: apple-m5-max, dgx-spark, epyc-7443p, sapphire-rapids, "
        r"strix-halo\n$",
    )

  def test_missing_input_file_fails_with_one_line_error(self):
    exit_code, _, stderr = run_catalog_cli(
        ["resolve", "--suite", str(self.tmp / "absent.json")]
    )

    self.assertEqual(exit_code, 1)
    self.assertRegex(stderr, r"^\[aeb.catalog\] ERROR: .*absent.json")



class StandaloneReportSuiteCoexistenceTest(TempDirTestCase):
  """Verifies coexistence with standalone `tier: layer` report suites."""

  def test_validate_accepts_standalone_report_suite(self) -> None:
    suites_dir = write_tiny_registry(self.tmp)
    (suites_dir / "standalone.json").write_text(
        json.dumps({
            "name": "gemma4-31b-cpu-apple-m5-max",
            "tier": "layer",
            "subgraphs": [{"id": "local_swa_attn"}],
        }),
        encoding="utf-8",
    )
    counts = catalog.validate_repo_layer_configs(self.tmp)
    self.assertEqual(counts["suites"], 1)

  def test_validate_rejects_standalone_report_suite_without_subgraphs(
      self,
  ) -> None:
    suites_dir = write_tiny_registry(self.tmp)
    (suites_dir / "broken.json").write_text(
        json.dumps({"name": "broken", "tier": "layer", "subgraphs": []}),
        encoding="utf-8",
    )
    with self.assertRaisesRegex(ValueError, "missing non-empty subgraphs"):
      catalog.validate_repo_layer_configs(self.tmp)

  def test_apple_m5_max_profile_binds_real_ceilings_file(self) -> None:
    suite_path = SUITES_DIR / "gemma4-e2b-cpu.json"
    resolved = catalog.resolve_suite(
        catalog.load_json_object(suite_path),
        SUITES_DIR,
        machine_override="apple-m5-max",
    )
    self.assertEqual(resolved["thread_counts"], [1, 6, 12, 18])
    self.assertTrue(Path(resolved["ceilings_file"]).is_file())

  def test_inline_preset_name_with_slash_is_rejected(self) -> None:
    bad_suite = {
        "name": "bad",
        "presets": [{
            "name": "Bad/Preset",
            "num_heads": 4,
            "head_dim": 64,
            "hidden_dim": 512,
            "num_kv_heads": 1,
        }],
    }
    with self.assertRaisesRegex(ValueError, "must not contain"):
      catalog.resolve_suite(bad_suite, SUITES_DIR)


if __name__ == "__main__":
  unittest.main()
