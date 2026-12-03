"""Hermetic Python + C++ tests for `aeb.sweep` and `layer/adapter/`."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
HARNESS_DIR = REPO_ROOT / "model" / "docker" / "harness"
if str(HARNESS_DIR) not in sys.path:
  sys.path.insert(0, str(HARNESS_DIR))

# pylint: disable=g-import-not-at-top,wrong-import-position
from aeb import sweep

# pylint: enable=g-import-not-at-top,wrong-import-position

LAYER_ROOT = REPO_ROOT / "layer"
SWEEPS_DIR = LAYER_ROOT / "sweeps"
ADAPTER_DIR = LAYER_ROOT / "adapter"
M5_CEILINGS = (
    REPO_ROOT
    / "kernel"
    / "reports"
    / "2026-11-25-gemma4-31b-apple-m5-max"
    / "ceilings_apple_m5_max.json"
)
SPR_CEILINGS = (
    REPO_ROOT
    / "kernel"
    / "reports"
    / "2026-11-17-gemma4-31b-sapphire-rapids"
    / "ceilings_sapphire_rapids.json"
)


def run_sweep_cli(argv: list[str]) -> tuple[int, str, str]:
  out, err = io.StringIO(), io.StringIO()
  with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
    rc = sweep.main(argv)
  return rc, out.getvalue(), err.getvalue()


class DtypeProfileAndRooflineTest(unittest.TestCase):

  def test_mixed_precision_role_overrides_affect_weight_bytes(self):
    uniform = sweep.validate_dtype_profile(
        {"name": "fp32", "weight_dtype": "fp32", "activation_dtype": "fp32"},
        "test",
    )
    mixed = sweep.validate_dtype_profile(
        {
            "name": "mixed_attn4_mlp2",
            "weight_dtype": "qb4w_b32",
            "activation_dtype": "bf16",
            "kv_dtype": "q8_0",
            "role_overrides": {
                "attn_qkv": {"dtype": "qb4w_b32", "block_size": 32},
                "ffn_gate_up": {"dtype": "qc2w_b32", "block_size": 32},
                "ffn_down": {"dtype": "qc2w_b32", "block_size": 32},
            },
        },
        "test",
    )
    params = {
        "hidden_size": 2048,
        "intermediate_size": 8192,
        "num_heads": 16,
        "num_kv_heads": 4,
        "head_dim": 128,
        "gated": True,
    }
    regime = {
        "mode": "decode",
        "batch_size": 1,
        "seq_len": 1,
        "kv_len": 512,
        "threads": 4,
    }
    ana_fp32 = sweep.estimate_workload_roofline(
        "composite_block", params, uniform, regime
    )
    ana_mixed = sweep.estimate_workload_roofline(
        "composite_block", params, mixed, regime
    )
    self.assertGreater(ana_fp32["weight_bytes"], ana_mixed["weight_bytes"] * 6)
    self.assertGreater(ana_mixed["estimated_flops"], 0)
    self.assertGreater(ana_mixed["kv_bytes"], 0)

  def test_standalone_op_and_custom_kind_roofline_estimates(self):
    dp = sweep.validate_dtype_profile(
        {"name": "bf16", "weight_dtype": "bf16", "activation_dtype": "bf16"},
        "test",
    )
    reg = {
        "mode": "prefill",
        "batch_size": 1,
        "seq_len": 128,
        "kv_len": 128,
        "threads": 1,
    }
    for kind, params in (
        ("norm", {"hidden_size": 4096}),
        ("softmax", {"num_heads": 8, "dim": 1024, "logit_softcap": 30.0}),
        (
            "rope",
            {"num_heads": 16, "head_dim": 128, "partial_rotary_factor": 0.5},
        ),
        ("linear", {"in_features": 2048, "out_features": 4096}),
    ):
      ana = sweep.estimate_workload_roofline(kind, params, dp, reg)
      self.assertGreater(ana["estimated_flops"], 0, kind)
      self.assertGreater(ana["estimated_bytes"], 0, kind)

    custom = sweep.estimate_workload_roofline(
        "custom_vision_stem", {"channels": 64}, dp, reg
    )
    self.assertEqual(custom["estimated_flops"], 0.0)

  def test_invalid_dtype_profile_is_rejected(self):
    with self.assertRaises(ValueError):
      sweep.validate_dtype_profile({"name": ""}, "test")
    with self.assertRaises(ValueError):
      sweep.validate_dtype_profile(
          {"name": "bad", "role_overrides": {"attn_qkv": {"dtype": ""}}},
          "test",
      )


class SweepPlannerAndInheritanceTest(unittest.TestCase):

  def test_repo_sweep_specs_expand_cleanly(self):
    for fname in (
        "standalone_norm_softmax.json",
        "unseen_transformer_dtypes.json",
    ):
      path = SWEEPS_DIR / fname
      plan = sweep.expand_sweep_spec(
          json.loads(path.read_text(encoding="utf-8")), path.parent, str(path)
      )
      self.assertEqual(plan["schema"], sweep.WORKLOAD_PLAN_SCHEMA)
      self.assertGreater(plan["case_count"], 0)

  def test_from_layer_id_inherits_catalog_params_and_applies_constraints(self):
    spec = {
        "schema": sweep.SWEEP_SCHEMA,
        "name": "inherit-test",
        "hyperparams": "../catalog/hyperparams.json",
        "workloads": [{
            "kind": "composite_block",
            "catalog": "../catalog/gemma_qwen_edge.json",
            "from_layer_id": "block.Gemma4-E2B.LocalProducer",
            "axes": {"num_heads": [8, 10], "num_kv_heads": [4]},
            "constraints": ["num_heads_divisible_by_kv_heads"],
            "dtype_profiles": ["bf16"],
            "regimes": [{
                "mode": "decode",
                "batch_size": 1,
                "seq_len": 1,
                "kv_len": 256,
                "threads": 4,
            }],
        }],
    }
    plan = sweep.expand_sweep_spec(spec, SWEEPS_DIR, "inherit-test")
    # num_heads=10 is filtered out (10 % 4 != 0).
    self.assertEqual(plan["case_count"], 1)
    self.assertEqual(plan["cases"][0]["params"]["num_heads"], 8)
    self.assertEqual(plan["cases"][0]["params"]["hidden_size"], 1536)

  def test_suite_to_workload_plan_converts_starter_suite(self):
    plan = sweep.suite_to_workload_plan(
        LAYER_ROOT / "suites" / "gemma4-e2b-cpu.json",
        regime_override="p1_d1",
    )
    self.assertEqual(plan["schema"], sweep.WORKLOAD_PLAN_SCHEMA)
    self.assertGreater(plan["case_count"], 0)
    self.assertEqual(plan["cases"][0]["kind"], "composite_block")


class DecisionReportTest(unittest.TestCase):

  def test_extracts_real_m5_and_spr_ceilings_and_flags_cliffs_and_gaps(self):
    m5 = json.loads(M5_CEILINGS.read_text(encoding="utf-8"))
    spr = json.loads(SPR_CEILINGS.read_text(encoding="utf-8"))
    plan = {
        "schema": sweep.WORKLOAD_PLAN_SCHEMA,
        "plan_name": "cliff-and-gap-test",
        "cases": [
            {
                "case_id": "c1_fast",
                "kind": "norm",
                "dtype_profile": {"name": "bf16"},
                "analytical": {
                    "estimated_flops": 1e9,
                    "estimated_bytes": 1e9,
                    "weight_bytes": 1e6,
                    "kv_bytes": 0.0,
                },
            },
            {
                "case_id": "c2_cliff",
                "kind": "norm",
                "dtype_profile": {"name": "bf16"},
                "analytical": {
                    "estimated_flops": 1e9,
                    "estimated_bytes": 1e9,
                    "weight_bytes": 1e6,
                    "kv_bytes": 0.0,
                },
            },
            {
                "case_id": "c3_gap",
                "kind": "norm",
                "dtype_profile": {"name": "mxfp4"},
                "analytical": {
                    "estimated_flops": 1e9,
                    "estimated_bytes": 2.5e8,
                    "weight_bytes": 2.5e5,
                    "kv_bytes": 0.0,
                },
            },
        ],
    }
    res = {
        "schema": sweep.ADAPTER_RESULTS_SCHEMA,
        "adapter": "mock-backend",
        "results": [
            {
                "case_id": "c1_fast",
                "kind": "norm",
                "status": "OK",
                "median_ms": 4.0,
                "sqnr_db": 52.0,
                "cosine_sim": 0.9999,
            },
            {
                "case_id": "c2_cliff",
                "kind": "norm",
                "status": "OK",
                "median_ms": 20.0,
                "sqnr_db": 52.0,
                "cosine_sim": 0.9999,
            },
            {
                "case_id": "c3_gap",
                "kind": "norm",
                "status": "UNSUPPORTED",
                "reason": "no native mxfp4 kernel",
                "median_ms": 0.0,
            },
        ],
    }
    report_m5 = sweep.generate_decision_report(plan, [res], m5)
    self.assertGreater(report_m5["ceilings"]["peak_gflops"], 1000.0)
    self.assertGreater(report_m5["ceilings"]["peak_gbps"], 100.0)
    self.assertEqual(report_m5["summary"]["unsupported"], 1)
    self.assertEqual(report_m5["summary"]["cliff_alerts"], 1)
    self.assertIn(
        "Prioritized Kernel Gaps", sweep.format_decision_markdown(report_m5)
    )

    report_spr = sweep.generate_decision_report(plan, [res], spr)
    self.assertGreater(report_spr["ceilings"]["peak_gflops"], 10000.0)
    self.assertGreater(report_spr["ceilings"]["peak_gbps"], 100.0)


class CppReferenceAdapterEndToEndTest(unittest.TestCase):

  def test_cpp17_reference_adapter_end_to_end_pipeline(self):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if not compiler:
      self.skipTest("No C++17 compiler (g++/clang++) available on PATH")

    with tempfile.TemporaryDirectory() as tmp:
      tmp_dir = Path(tmp)
      bin_path = tmp_dir / "reference_ops_adapter"
      subprocess.check_call([
          compiler,
          "-std=c++17",
          "-fno-exceptions",
          "-O2",
          "-Wall",
          "-Wextra",
          "-Werror",
          f"-I{ADAPTER_DIR}",
          str(ADAPTER_DIR / "reference_ops_adapter.cc"),
          "-o",
          str(bin_path),
      ])

      plan_path = tmp_dir / "plan.json"
      res_path = tmp_dir / "results.json"
      report_json = tmp_dir / "decision.json"
      report_md = tmp_dir / "decision.md"

      rc, _, err = run_sweep_cli([
          "sweep",
          "--spec",
          str(SWEEPS_DIR / "standalone_norm_softmax.json"),
          "--out",
          str(plan_path),
      ])
      self.assertEqual(rc, 0, err)

      subprocess.check_call([
          str(bin_path),
          "--plan",
          str(plan_path),
          "--out",
          str(res_path),
          "--trials",
          "2",
          "--warmup",
          "1",
      ])

      rc, _, err = run_sweep_cli([
          "decide",
          "--plan",
          str(plan_path),
          "--results",
          str(res_path),
          "--ceilings",
          str(M5_CEILINGS),
          "--out-json",
          str(report_json),
          "--out-md",
          str(report_md),
      ])
      self.assertEqual(rc, 0, err)

      dec = json.loads(report_json.read_text(encoding="utf-8"))
      self.assertEqual(dec["summary"]["total_cells"], 36)
      self.assertEqual(dec["summary"]["ok"], 28)
      self.assertEqual(dec["summary"]["unsupported"], 8)
      self.assertEqual(dec["summary"]["fidelity_fail"], 0)
      self.assertEqual(dec["summary"]["error"], 0)
      self.assertTrue(
          report_md.read_text(encoding="utf-8").startswith("# Proactive")
      )


if __name__ == "__main__":
  unittest.main()
