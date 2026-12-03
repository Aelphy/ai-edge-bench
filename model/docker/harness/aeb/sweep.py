"""Unseen-config sweep planner, custom-dtype profiles, and decision reports.

Extends `aeb.catalog` so any workload unit—from standalone ops (`norm`,
`softmax`, `rope`, `linear`) to compound blocks (`attention`, `mlp`,
`composite_block`, or custom workload kinds)—can be swept across unseen shapes
and custom/mixed datatypes (`role_overrides`, future formats like `mxfp4` or
`fp8_e4m3`), executed through any `BlockBenchAdapter`, and summarized into a
proactive decision report with Roofline ceilings, kernel-gap rankings, and
tile-alignment cliff flags.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import copy
import itertools
import json
import math
from pathlib import Path
import sys
from typing import Any

from aeb import catalog

SWEEP_SCHEMA = "aeb.layer.sweep/1"
WORKLOAD_PLAN_SCHEMA = "aeb.layer.workload_plan/1"
ADAPTER_RESULTS_SCHEMA = "aeb.layer.adapter_results/1"
DECISION_REPORT_SCHEMA = "aeb.layer.decision_report/1"

VALID_STATUSES = frozenset({"OK", "UNSUPPORTED", "FIDELITY_FAIL", "ERROR"})

_DTYPE_BITS: dict[str, float] = {
    "fp64": 64.0,
    "fp32": 32.0,
    "bf16": 16.0,
    "fp16": 16.0,
    "fp8_e4m3": 8.0,
    "fp8_e5m2": 8.0,
    "int8": 8.0,
    "int8_channel": 8.0,
    "qd8_dynamic": 8.0,
    "q8_0": 8.5,
    "int4": 4.0,
    "qc4w": 4.0,
    "qb4w_b32": 4.5,
    "qb4w_b128": 4.125,
    "q4_0": 4.5,
    "mxfp4": 4.25,
    "int2": 2.0,
    "qc2w_b32": 2.5,
}

_CATEGORY_FOR_KIND: dict[str, str] = {
    "composite_block": "composite_blocks",
    "attention": "attention_layers",
    "mlp": "mlp_layers",
    "ple": "ple_layers",
    "norm": "norm_layers",
    "rope": "rope_layers",
    "linear": "linear_fc_layers",
    "softmax": "softmax_layers",
}


def _bits_for_dtype(dtype: str, explicit_bits: float | None = None) -> float:
  """Returns effective bits per element for a dtype descriptor."""
  if explicit_bits is not None and explicit_bits > 0:
    return float(explicit_bits)
  return _DTYPE_BITS.get(dtype.lower(), 16.0)


def validate_dtype_profile(profile: Any, source: str) -> dict[str, Any]:
  """Validates and normalizes an extensible `DtypeProfile` descriptor.

  Args:
    profile: Raw dictionary describing weight/activation/KV/role dtypes.
    source: Human-readable context for error messages.

  Returns:
    Normalized copy of the dtype profile with explicit `name`, `weight_dtype`,
    `activation_dtype`, `accumulator_dtype`, `kv_dtype`, `block_size`,
    `bits_per_weight`, and `role_overrides`.
  """
  if not isinstance(profile, Mapping):
    raise ValueError(f"{source}: dtype_profile must be an object")
  name = profile.get("name")
  if not isinstance(name, str) or not name.strip():
    raise ValueError(f"{source}: dtype_profile missing non-empty 'name'")
  weight_dtype = profile.get("weight_dtype", "fp32")
  activation_dtype = profile.get("activation_dtype", "fp32")
  accumulator_dtype = profile.get("accumulator_dtype", "fp32")
  kv_dtype = profile.get("kv_dtype", activation_dtype)
  for field, val in (
      ("weight_dtype", weight_dtype),
      ("activation_dtype", activation_dtype),
      ("accumulator_dtype", accumulator_dtype),
      ("kv_dtype", kv_dtype),
  ):
    if not isinstance(val, str) or not val.strip():
      raise ValueError(f"{source}: dtype_profile {name} invalid {field}")
  block_size = profile.get("block_size", 0)
  if isinstance(block_size, bool) or not isinstance(block_size, int):
    raise ValueError(f"{source}: dtype_profile {name} block_size must be int")
  if block_size < 0:
    raise ValueError(f"{source}: dtype_profile {name} block_size must be >= 0")
  bits = profile.get("bits_per_weight")
  if bits is not None and (
      isinstance(bits, bool) or not isinstance(bits, (int, float)) or bits <= 0
  ):
    raise ValueError(
        f"{source}: dtype_profile {name} bits_per_weight must be > 0"
    )
  raw_overrides = profile.get("role_overrides", {})
  if not isinstance(raw_overrides, Mapping):
    raise ValueError(
        f"{source}: dtype_profile {name} role_overrides must be an object"
    )
  overrides: dict[str, dict[str, Any]] = {}
  for role, spec in raw_overrides.items():
    if not isinstance(role, str) or not role.strip():
      raise ValueError(f"{source}: dtype_profile {name} empty role key")
    if isinstance(spec, str):
      overrides[role] = {
          "dtype": spec,
          "bits_per_element": _bits_for_dtype(spec),
          "block_size": 0,
      }
      continue
    if not isinstance(spec, Mapping):
      raise ValueError(
          f"{source}: dtype_profile {name} role {role} must be str or object"
      )
    r_dtype = spec.get("dtype")
    if not isinstance(r_dtype, str) or not r_dtype.strip():
      raise ValueError(
          f"{source}: dtype_profile {name} role {role} missing 'dtype'"
      )
    r_block = spec.get("block_size", 0)
    if isinstance(r_block, bool) or not isinstance(r_block, int) or r_block < 0:
      raise ValueError(
          f"{source}: dtype_profile {name} role {role} invalid block_size"
      )
    r_bits = spec.get("bits_per_element")
    if r_bits is not None and (
        isinstance(r_bits, bool)
        or not isinstance(r_bits, (int, float))
        or r_bits <= 0
    ):
      raise ValueError(
          f"{source}: dtype_profile {name} role {role} invalid bits_per_element"
      )
    overrides[role] = {
        "dtype": r_dtype,
        "bits_per_element": _bits_for_dtype(r_dtype, r_bits),
        "block_size": r_block,
    }
  return {
      "name": name,
      "weight_dtype": weight_dtype,
      "activation_dtype": activation_dtype,
      "accumulator_dtype": accumulator_dtype,
      "kv_dtype": kv_dtype,
      "block_size": block_size,
      "bits_per_weight": _bits_for_dtype(weight_dtype, bits),
      "role_overrides": overrides,
  }


def _role_bytes_per_elem(profile: Mapping[str, Any], role: str) -> float:
  """Returns effective bytes/element for a tensor role in `profile`."""
  overrides = profile.get("role_overrides", {})
  if role in overrides:
    return float(overrides[role]["bits_per_element"]) / 8.0
  if role == "activations":
    return _bits_for_dtype(profile["activation_dtype"]) / 8.0
  if role == "kv_cache":
    return _bits_for_dtype(profile["kv_dtype"]) / 8.0
  return float(profile["bits_per_weight"]) / 8.0


def estimate_workload_roofline(
    kind: str,
    params: Mapping[str, Any],
    dtype_profile: Mapping[str, Any],
    regime: Mapping[str, Any],
) -> dict[str, Any]:
  """Computes analytical FLOPs, traffic bytes, and AI for a workload unit.

  Supports `composite_block`, `attention`, `mlp`, `norm`, `softmax`, `rope`,
  and `linear`. Unknown custom kinds return zeroed analytical fields so they
  remain first-class citizens without failing validation.
  """
  b = int(regime.get("batch_size", 1))
  mode = str(regime.get("mode", "decode"))
  s_q = 1 if mode == "decode" else int(regime.get("seq_len", 128))
  s_kv = int(regime.get("kv_len", regime.get("seq_len", 128)))
  tokens = b * s_q

  act_b = _role_bytes_per_elem(dtype_profile, "activations")
  kv_b = _role_bytes_per_elem(dtype_profile, "kv_cache")

  flops = 0.0
  weight_bytes = 0.0
  kv_bytes = 0.0
  act_bytes = 0.0

  if kind == "norm":
    d = int(params.get("hidden_size", params.get("dim", 0)))
    w_b = _role_bytes_per_elem(dtype_profile, "norm")
    # RMSNorm: square + sum + rsqrt + scale (~4 ops/elem).
    flops = 4.0 * tokens * d
    weight_bytes = d * w_b
    act_bytes = 2.0 * tokens * d * act_b
  elif kind == "softmax":
    rows = int(params.get("num_rows", tokens * int(params.get("num_heads", 1))))
    cols = int(params.get("dim", s_kv))
    # max + sub + exp + sum + div (~5 ops/elem), +3 ops if softcap enabled.
    ops_per_elem = 8.0 if float(params.get("logit_softcap", 0.0)) > 0 else 5.0
    flops = ops_per_elem * rows * cols
    act_bytes = 2.0 * rows * cols * act_b
  elif kind == "rope":
    h = int(params.get("num_heads", 1))
    d_h = int(params.get("head_dim", 128))
    prop = float(params.get("partial_rotary_factor", 1.0))
    rot_dim = int(round(d_h * prop))
    flops = 6.0 * tokens * h * rot_dim
    act_bytes = 2.0 * tokens * h * d_h * act_b
  elif kind == "linear":
    in_f = int(params.get("in_features", 0))
    out_f = int(params.get("out_features", 0))
    w_b = _role_bytes_per_elem(dtype_profile, "linear")
    flops = 2.0 * tokens * in_f * out_f
    weight_bytes = in_f * out_f * w_b
    act_bytes = tokens * (in_f + out_f) * act_b
  elif kind in ("attention", "mlp", "composite_block"):
    d = int(params.get("hidden_size", 0))
    if kind in ("attention", "composite_block"):
      h = int(params.get("num_heads", 1))
      h_kv = int(params.get("num_kv_heads", h))
      d_h = int(params.get("head_dim", d // max(h, 1)))
      k_eq_v = bool(params.get("attention_k_eq_v", False))
      shared_kv = bool(params.get("shared_kv", False))
      qkv_w_b = _role_bytes_per_elem(dtype_profile, "attn_qkv")
      o_w_b = _role_bytes_per_elem(dtype_profile, "attn_o")

      q_params = d * (h * d_h)
      kv_proj_count = 0 if shared_kv else (1 if k_eq_v else 2)
      kv_params = kv_proj_count * d * (h_kv * d_h)
      o_params = (h * d_h) * d
      proj_flops = 2.0 * tokens * (q_params + kv_params + o_params)
      win = int(params.get("sliding_window", 0))
      eff_kv = min(s_kv, win) if win > 0 else s_kv
      # QK^T + PV attention matmuls.
      sdpa_flops = 4.0 * b * h * s_q * eff_kv * d_h
      flops += proj_flops + sdpa_flops
      weight_bytes += (q_params + kv_params) * qkv_w_b + o_params * o_w_b
      kv_tensors = 1 if k_eq_v else 2
      kv_bytes += kv_tensors * b * h_kv * eff_kv * d_h * kv_b
      act_bytes += 2.0 * tokens * d * act_b

    if kind in ("mlp", "composite_block"):
      d_ff = int(params.get("intermediate_size", 0))
      gated = bool(params.get("gated", True))
      gate_up_b = _role_bytes_per_elem(dtype_profile, "ffn_gate_up")
      down_b = _role_bytes_per_elem(dtype_profile, "ffn_down")
      experts = (
          int(params.get("top_k", 1))
          if int(params.get("num_experts", 1)) > 1
          else 1
      )
      up_count = 2 if gated else 1
      flops += experts * 2.0 * tokens * ((up_count + 1) * d * d_ff)
      weight_bytes += experts * (
          up_count * d * d_ff * gate_up_b + d_ff * d * down_b
      )
      act_bytes += 2.0 * tokens * d * act_b

  total_bytes = weight_bytes + kv_bytes + act_bytes
  ai = (flops / total_bytes) if total_bytes > 0 else 0.0
  return {
      "estimated_flops": round(flops, 2),
      "estimated_bytes": round(total_bytes, 2),
      "weight_bytes": round(weight_bytes, 2),
      "kv_bytes": round(kv_bytes, 2),
      "activation_bytes": round(act_bytes, 2),
      "arithmetic_intensity": round(ai, 4),
  }


def _check_constraints(
    params: Mapping[str, Any], constraints: Sequence[str]
) -> bool:
  """Returns True when `params` satisfies all named sweep constraints."""
  for rule in constraints:
    if rule == "num_heads_divisible_by_kv_heads":
      h = int(params.get("num_heads", 0))
      h_kv = int(params.get("num_kv_heads", 0))
      if h <= 0 or h_kv <= 0 or h % h_kv != 0:
        return False
    elif rule == "head_dim_even":
      d_h = int(params.get("head_dim", 0))
      if d_h <= 0 or d_h % 2 != 0:
        return False
    elif rule == "hidden_divisible_by_heads":
      d = int(params.get("hidden_size", 0))
      h = int(params.get("num_heads", 0))
      if d <= 0 or h <= 0 or d % h != 0:
        return False
    else:
      raise ValueError(f"Unknown sweep constraint: {rule!r}")
  return True


def _load_base_params_from_catalog(
    spec: Mapping[str, Any], base_dir: Path
) -> dict[str, Any]:
  """Loads inherited params from a catalog entry via `from_layer_id`."""
  layer_id = spec.get("from_layer_id")
  if not layer_id:
    return {}
  cat_ref = spec.get("catalog")
  if not isinstance(cat_ref, str) or not cat_ref:
    raise ValueError("from_layer_id requires 'catalog' path in sweep spec")
  cat_path = (base_dir / cat_ref).resolve()
  cat_doc = catalog.load_json_object(cat_path)
  catalog.validate_catalog(cat_doc, str(cat_path))
  for category in _CATEGORY_FOR_KIND.values():
    for entry in cat_doc.get(category, []):
      if entry.get("id") == layer_id:
        params = dict(entry.get("params", {}))
        if "embed_dim" in params and "hidden_size" not in params:
          params["hidden_size"] = params["embed_dim"]
        if "hidden_dim" in params and "intermediate_size" not in params:
          params["intermediate_size"] = params["hidden_dim"]
        if "k_eq_v" in params and "attention_k_eq_v" not in params:
          params["attention_k_eq_v"] = params["k_eq_v"]
        return params
  raise ValueError(f"Layer id {layer_id!r} not found in {cat_path}")


def _resolve_dtype_profiles(
    raw_profiles: Sequence[Any],
    hp_doc: Mapping[str, Any] | None,
    source: str,
) -> list[dict[str, Any]]:
  """Resolves named hyperparam quant_schemes and inline custom DtypeProfiles."""
  schemes = (hp_doc or {}).get("quant_schemes", {})
  resolved: list[dict[str, Any]] = []
  for item in raw_profiles:
    if isinstance(item, str):
      if item not in schemes:
        raise ValueError(
            f"{source}: unknown quant_scheme {item!r} (not in hyperparams)"
        )
      merged = {"name": item, **schemes[item]}
      resolved.append(validate_dtype_profile(merged, source))
    elif isinstance(item, Mapping):
      base_name = item.get("extends")
      merged = {}
      if base_name is not None:
        if base_name not in schemes:
          raise ValueError(
              f"{source}: dtype_profile extends unknown scheme {base_name!r}"
          )
        merged.update(schemes[base_name])
      merged.update(item)
      merged.pop("extends", None)
      resolved.append(validate_dtype_profile(merged, source))
    else:
      raise ValueError(f"{source}: dtype_profiles items must be str or object")
  return resolved


def _resolve_regimes(
    raw_regimes: Sequence[Any],
    hp_doc: Mapping[str, Any] | None,
    source: str,
) -> list[dict[str, Any]]:
  """Expands named or inline regimes into flat operating points."""
  named = (hp_doc or {}).get("regimes", {})
  points: list[dict[str, Any]] = []
  for item in raw_regimes:
    if isinstance(item, str):
      if item not in named:
        raise ValueError(f"{source}: unknown regime {item!r}")
      reg = named[item]
      mode = reg["mode"]
      batches = reg.get("batch_sizes", [1])
      if mode in ("prefill", "both"):
        for b, s in itertools.product(batches, reg.get("seq_lengths", [])):
          points.append({
              "mode": "prefill",
              "batch_size": int(b),
              "seq_len": int(s),
              "kv_len": int(s),
              "threads": int(reg.get("threads", 1)),
          })
      if mode in ("decode", "both"):
        k_lens = reg.get("decode_context_lengths") or reg.get("seq_lengths", [])
        for b, kv in itertools.product(batches, k_lens):
          points.append({
              "mode": "decode",
              "batch_size": int(b),
              "seq_len": 1,
              "kv_len": int(kv),
              "threads": int(reg.get("threads", 1)),
          })
    elif isinstance(item, Mapping):
      mode = str(item.get("mode", "decode"))
      if mode not in ("prefill", "decode"):
        raise ValueError(f"{source}: inline regime mode must be prefill|decode")
      b = int(item.get("batch_size", 1))
      s = int(item.get("seq_len", 1 if mode == "decode" else 128))
      kv = int(item.get("kv_len", s))
      threads = int(item.get("threads", 1))
      if b <= 0 or s <= 0 or kv <= 0 or threads <= 0:
        raise ValueError(f"{source}: inline regime dims must be positive")
      points.append({
          "mode": mode,
          "batch_size": b,
          "seq_len": s,
          "kv_len": kv,
          "threads": threads,
      })
    else:
      raise ValueError(f"{source}: regimes entries must be str or object")
  return points


def _slug_value(val: Any) -> str:
  if isinstance(val, bool):
    return "1" if val else "0"
  if isinstance(val, float):
    return f"{val:g}".replace(".", "p")
  return str(val).replace(" ", "_")


def expand_sweep_spec(
    spec: Mapping[str, Any], base_dir: Path, source: str = "<sweep>"
) -> dict[str, Any]:
  """Expands an `aeb.layer.sweep/1` spec into `aeb.layer.workload_plan/1`."""
  if spec.get("schema") != SWEEP_SCHEMA:
    raise ValueError(
        f"{source}: expected schema {SWEEP_SCHEMA!r}, got"
        f" {spec.get('schema')!r}"
    )
  name = spec.get("name")
  if not isinstance(name, str) or not name.strip():
    raise ValueError(f"{source}: missing non-empty 'name'")
  workloads = spec.get("workloads")
  if workloads is None:
    workloads = [spec]
  if not isinstance(workloads, list) or not workloads:
    raise ValueError(f"{source}: 'workloads' must be a non-empty list")

  hp_doc = None
  if "hyperparams" in spec:
    hp_path = (base_dir / spec["hyperparams"]).resolve()
    hp_doc = catalog.load_json_object(hp_path)
    catalog.validate_hyperparams(hp_doc, str(hp_path), base_dir=hp_path.parent)

  cases: list[dict[str, Any]] = []
  seen_ids: set[str] = set()

  for w_idx, w in enumerate(workloads):
    if not isinstance(w, Mapping):
      raise ValueError(f"{source}: workloads[{w_idx}] must be an object")
    kind = w.get("kind")
    if not isinstance(kind, str) or not kind.strip():
      raise ValueError(f"{source}: workloads[{w_idx}] missing 'kind'")
    inherited = _load_base_params_from_catalog(w, base_dir)
    base_params = {**inherited, **dict(w.get("base_params", {}))}
    axes = w.get("axes", {})
    if not isinstance(axes, Mapping):
      raise ValueError(f"{source}: workloads[{w_idx}] 'axes' must be an object")
    axis_keys = sorted(axes.keys())
    axis_values = []
    for k in axis_keys:
      vals = axes[k]
      if not isinstance(vals, list) or not vals:
        raise ValueError(f"{source}: axis {k!r} must be a non-empty list")
      axis_values.append(vals)

    raw_dtypes = w.get("dtype_profiles", spec.get("dtype_profiles", []))
    raw_regimes = w.get("regimes", spec.get("regimes", []))
    if not raw_dtypes or not raw_regimes:
      raise ValueError(
          f"{source}: workloads[{w_idx}] requires dtype_profiles and regimes"
      )
    dtypes = _resolve_dtype_profiles(raw_dtypes, hp_doc, source)
    regimes = _resolve_regimes(raw_regimes, hp_doc, source)
    constraints = list(w.get("constraints", []))
    w_prefix = str(w.get("id_prefix", kind))

    combos = list(itertools.product(*axis_values)) if axis_keys else [()]
    for combo in combos:
      params = copy.deepcopy(base_params)
      axis_tags = []
      for k, v in zip(axis_keys, combo):
        params[k] = v
        axis_tags.append(f"{k}={_slug_value(v)}")
      if not _check_constraints(params, constraints):
        continue
      for dp in dtypes:
        for reg in regimes:
          reg_tag = (
              f"{reg['mode']}_b{reg['batch_size']}_q{reg['seq_len']}"
              f"_kv{reg['kv_len']}_t{reg['threads']}"
          )
          parts = [w_prefix, *axis_tags, dp["name"], reg_tag]
          case_id = "__".join(parts)
          if case_id in seen_ids:
            continue
          seen_ids.add(case_id)
          cases.append({
              "case_id": case_id,
              "kind": kind,
              "params": params,
              "dtype_profile": dp,
              "regime": reg,
              "analytical": estimate_workload_roofline(kind, params, dp, reg),
          })

  return {
      "schema": WORKLOAD_PLAN_SCHEMA,
      "plan_name": name,
      "description": str(spec.get("description", "")),
      "case_count": len(cases),
      "cases": cases,
  }


def suite_to_workload_plan(
    suite_path: Path,
    machine_override: str | None = None,
    regime_override: str | None = None,
) -> dict[str, Any]:
  """Converts a catalog-backed suite JSON into `aeb.layer.workload_plan/1`."""
  suite_doc = catalog.load_json_object(suite_path)
  resolved = catalog.resolve_suite(
      suite_doc,
      suite_path.parent,
      machine_override=machine_override,
      regime_override=regime_override,
  )
  quant_name = resolved.get("quant_scheme", "fp32")
  dp = validate_dtype_profile(
      {
          "name": quant_name,
          "weight_dtype": resolved.get("weight_dtype", "fp32"),
          "activation_dtype": resolved.get("activation_dtype", "fp32"),
          "accumulator_dtype": resolved.get("accumulator_dtype", "fp32"),
          "kv_dtype": resolved.get("kv_dtype", "fp32"),
          "block_size": int(resolved.get("block_size", 0)),
      },
      str(suite_path),
  )
  threads_list = resolved.get("thread_counts") or [1]
  batches = resolved.get("batch_sizes") or [1]
  seq_lens = resolved.get("seq_lengths") or [128]
  decode_kvs = resolved.get("decode_context_lengths") or seq_lens
  mode = resolved.get("mode", "both")

  cases: list[dict[str, Any]] = []
  for preset in resolved.get("presets", []):
    pname = preset["name"]
    params = {
        "hidden_size": int(preset["embed_dim"]),
        "intermediate_size": int(preset["hidden_dim"]),
        "num_heads": int(preset["num_heads"]),
        "num_kv_heads": int(preset["num_kv_heads"]),
        "head_dim": int(preset["head_dim"]),
        "sliding_window": int(preset.get("sliding_window", 0)),
        "attention_k_eq_v": bool(preset.get("k_eq_v", False)),
        "shared_kv": bool(preset.get("shared_kv", False)),
        "gated": True,
    }
    reg_points: list[dict[str, Any]] = []
    if mode in ("prefill", "both"):
      for b, s, t in itertools.product(batches, seq_lens, threads_list):
        reg_points.append({
            "mode": "prefill",
            "batch_size": int(b),
            "seq_len": int(s),
            "kv_len": int(s),
            "threads": int(t),
        })
    if mode in ("decode", "both"):
      for b, kv, t in itertools.product(batches, decode_kvs, threads_list):
        reg_points.append({
            "mode": "decode",
            "batch_size": int(b),
            "seq_len": 1,
            "kv_len": int(kv),
            "threads": int(t),
        })
    for reg in reg_points:
      cid = (
          f"{pname}__{dp['name']}__{reg['mode']}_b{reg['batch_size']}"
          f"_q{reg['seq_len']}_kv{reg['kv_len']}_t{reg['threads']}"
      )
      cases.append({
          "case_id": cid,
          "kind": "composite_block",
          "params": params,
          "dtype_profile": dp,
          "regime": reg,
          "analytical": estimate_workload_roofline(
              "composite_block", params, dp, reg
          ),
      })

  return {
      "schema": WORKLOAD_PLAN_SCHEMA,
      "plan_name": resolved.get("name", suite_path.stem),
      "description": resolved.get("description", ""),
      "case_count": len(cases),
      "cases": cases,
  }


def _max_numeric_leaf(obj: Any) -> float:
  """Returns the maximum numeric value across non-stats scalar entries."""
  best = 0.0
  if isinstance(obj, Mapping):
    for k, v in obj.items():
      if str(k).endswith("_stats"):
        continue
      if isinstance(v, (int, float)) and not isinstance(v, bool):
        best = max(best, float(v))
      elif isinstance(v, Mapping):
        best = max(best, _max_numeric_leaf(v))
  return best


def _extract_ceilings(
    ceilings_doc: Mapping[str, Any] | None,
) -> tuple[float, float]:
  """Extracts (peak_gflops, peak_gbps) from a Level 1 ceilings JSON."""
  if not ceilings_doc:
    return (0.0, 0.0)
  peak_gflops = float(
      ceilings_doc.get("peak_gflops")
      or ceilings_doc.get("compute_ceiling_gflops")
      or ceilings_doc.get("gemm_peak_gflops")
      or 0.0
  )
  peak_gbps = float(
      ceilings_doc.get("peak_gbps")
      or ceilings_doc.get("memory_bandwidth_gbps")
      or ceilings_doc.get("stream_triad_gbps")
      or 0.0
  )
  # Support Level 1 kernel/reports ceilings JSON (`compute_ceilings_gops` and
  # `bandwidth_ceilings_gbps` with `unified_memory` / `ddr5_dram`).
  if peak_gflops <= 0 and isinstance(
      ceilings_doc.get("compute_ceilings_gops"), Mapping
  ):
    peak_gflops = _max_numeric_leaf(ceilings_doc["compute_ceilings_gops"])
  if peak_gbps <= 0 and isinstance(
      ceilings_doc.get("bandwidth_ceilings_gbps"), Mapping
  ):
    bw = ceilings_doc["bandwidth_ceilings_gbps"]
    for mem_key in ("unified_memory", "ddr5_dram", "dram"):
      if mem_key in bw:
        peak_gbps = _max_numeric_leaf(bw[mem_key])
        if peak_gbps > 0:
          break
    if peak_gbps <= 0:
      peak_gbps = _max_numeric_leaf(bw)
  for container_key in ("ceilings", "summary"):
    sub = ceilings_doc.get(container_key)
    if isinstance(sub, Mapping):
      if peak_gflops <= 0:
        peak_gflops = float(
            sub.get("peak_gflops")
            or sub.get("fp32_gflops")
            or sub.get("int4_gflops")
            or 0.0
        )
      if peak_gbps <= 0:
        peak_gbps = float(
            sub.get("peak_gbps")
            or sub.get("dram_bw_gbps")
            or sub.get("memory_bandwidth_gbps")
            or 0.0
        )
  return (round(peak_gflops, 2), round(peak_gbps, 2))


def generate_decision_report(
    plan: Mapping[str, Any],
    result_docs: Sequence[Mapping[str, Any]],
    ceilings_doc: Mapping[str, Any] | None = None,
    cliff_drop_pct: float = 15.0,
) -> dict[str, Any]:
  """Joins workload plan + adapter results + ceilings into a decision report."""
  if plan.get("schema") != WORKLOAD_PLAN_SCHEMA:
    raise ValueError(f"Expected plan schema {WORKLOAD_PLAN_SCHEMA!r}")
  cases_by_id = {c["case_id"]: c for c in plan.get("cases", [])}
  peak_gflops, peak_gbps = _extract_ceilings(ceilings_doc)

  rows: list[dict[str, Any]] = []
  for doc in result_docs:
    if doc.get("schema") != ADAPTER_RESULTS_SCHEMA:
      raise ValueError(
          f"Expected adapter results schema {ADAPTER_RESULTS_SCHEMA!r}"
      )
    adapter = str(doc.get("adapter", "unknown"))
    for entry in doc.get("results", []):
      cid = entry["case_id"]
      status = str(entry.get("status", "ERROR"))
      if status not in VALID_STATUSES:
        raise ValueError(f"Invalid adapter status {status!r} for {cid}")
      case = cases_by_id.get(cid, {})
      ana = case.get("analytical", {})
      flops = float(ana.get("estimated_flops", 0.0))
      nbytes = float(ana.get("estimated_bytes", 0.0))
      w_mb = float(ana.get("weight_bytes", 0.0)) / (1024.0 * 1024.0)
      kv_mb = float(ana.get("kv_bytes", 0.0)) / (1024.0 * 1024.0)

      # Analytical Roofline ceiling time (ms).
      t_compute_ms = (
          (flops / (peak_gflops * 1e6))
          if (peak_gflops > 0 and flops > 0)
          else 0.0
      )
      t_mem_ms = (
          (nbytes / (peak_gbps * 1e6))
          if (peak_gbps > 0 and nbytes > 0)
          else 0.0
      )
      t_roof_ms = max(t_compute_ms, t_mem_ms)
      bottleneck = (
          "compute"
          if (t_compute_ms > t_mem_ms and t_compute_ms > 0)
          else ("memory" if t_mem_ms > 0 else "unknown")
      )

      median_ms = float(entry.get("median_ms", 0.0))
      achieved_gflops = (
          (flops / (median_ms * 1e6))
          if (status == "OK" and median_ms > 0)
          else 0.0
      )
      achieved_gbps = (
          (nbytes / (median_ms * 1e6))
          if (status == "OK" and median_ms > 0)
          else 0.0
      )
      roofline_pct = (
          min(100.0, (t_roof_ms / median_ms) * 100.0)
          if (status == "OK" and median_ms > 0 and t_roof_ms > 0)
          else 0.0
      )
      rows.append({
          "case_id": cid,
          "kind": entry.get("kind", case.get("kind", "unknown")),
          "adapter": adapter,
          "dtype_profile": case.get("dtype_profile", {}).get("name", "unknown"),
          "status": status,
          "reason": str(entry.get("reason", "")),
          "median_ms": round(median_ms, 4),
          "theoretical_min_ms": round(t_roof_ms, 4),
          "roofline_pct": round(roofline_pct, 2),
          "bottleneck": bottleneck,
          "achieved_gflops": round(achieved_gflops, 2),
          "achieved_gbps": round(achieved_gbps, 2),
          "weight_mb": round(w_mb, 3),
          "kv_mb": round(kv_mb, 3),
          "sqnr_db": entry.get("sqnr_db"),
          "cosine_sim": entry.get("cosine_sim"),
          "max_rel_l2": entry.get("max_rel_l2"),
      })

  # Rank UNSUPPORTED cells by analytical traffic/time savings vs OK baseline.
  kernel_gaps = [r for r in rows if r["status"] == "UNSUPPORTED"]
  kernel_gaps.sort(
      key=lambda r: (
          r["theoretical_min_ms"] if r["theoretical_min_ms"] > 0 else math.inf,
          r["weight_mb"],
          r["case_id"],
      )
  )

  # Detect utilization cliffs across consecutive OK rows per (adapter, kind).
  cliffs: list[dict[str, Any]] = []
  by_group: dict[tuple[str, str], list[dict[str, Any]]] = {}
  for r in rows:
    if r["status"] == "OK" and r["roofline_pct"] > 0:
      by_group.setdefault((r["adapter"], r["kind"]), []).append(r)
  for (adapter, kind), grp in by_group.items():
    for prev, cur in zip(grp, grp[1:]):
      drop = prev["roofline_pct"] - cur["roofline_pct"]
      if drop >= cliff_drop_pct:
        cliffs.append({
            "adapter": adapter,
            "kind": kind,
            "from_case": prev["case_id"],
            "to_case": cur["case_id"],
            "from_roofline_pct": prev["roofline_pct"],
            "to_roofline_pct": cur["roofline_pct"],
            "drop_pct": round(drop, 2),
        })

  return {
      "schema": DECISION_REPORT_SCHEMA,
      "plan_name": plan.get("plan_name", ""),
      "ceilings": {"peak_gflops": peak_gflops, "peak_gbps": peak_gbps},
      "summary": {
          "total_cells": len(rows),
          "ok": sum(1 for r in rows if r["status"] == "OK"),
          "unsupported": len(kernel_gaps),
          "fidelity_fail": sum(
              1 for r in rows if r["status"] == "FIDELITY_FAIL"
          ),
          "error": sum(1 for r in rows if r["status"] == "ERROR"),
          "cliff_alerts": len(cliffs),
      },
      "rows": rows,
      "kernel_gaps": kernel_gaps,
      "cliffs": cliffs,
  }


def format_decision_markdown(report: Mapping[str, Any]) -> str:
  """Renders a concise Markdown proactive decision report."""
  s = report["summary"]
  lines = [
      f"# Proactive Layer Decision Report: `{report['plan_name']}`",
      "",
      (
          f"- Cells: {s['total_cells']} (OK: {s['ok']}, UNSUPPORTED: "
          f"{s['unsupported']}, FIDELITY_FAIL: {s['fidelity_fail']}, "
          f"ERROR: {s['error']})"
      ),
      (
          f"- Ceilings: peak_gflops={report['ceilings']['peak_gflops']}, "
          f"peak_gbps={report['ceilings']['peak_gbps']}"
      ),
      "",
      "## Measured & Projected Matrix",
      "",
      (
          "| Case | Kind | Adapter | Dtype | Status | Median ms | Roofline % | "
          "Weight MB | SQNR dB | Reason |"
      ),
      "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
  ]
  for r in report["rows"]:
    sqnr = f"{r['sqnr_db']:.1f}" if r["sqnr_db"] is not None else "-"
    med = f"{r['median_ms']:.3f}" if r["status"] == "OK" else "-"
    roof = f"{r['roofline_pct']:.1f}%" if r["roofline_pct"] > 0 else "-"
    lines.append(
        f"| `{r['case_id']}` | `{r['kind']}` | `{r['adapter']}` | "
        f"`{r['dtype_profile']}` | `{r['status']}` | {med} | {roof} | "
        f"{r['weight_mb']:.2f} | {sqnr} | {r['reason']} |"
    )
  if report["kernel_gaps"]:
    lines.extend([
        "",
        "## Prioritized Kernel Gaps (`UNSUPPORTED`)",
        "",
        "| Case | Kind | Adapter | Dtype | Theoretical min ms | Reason |",
        "| --- | --- | --- | --- | ---: | --- |",
    ])
    for g in report["kernel_gaps"]:
      lines.append(
          f"| `{g['case_id']}` | `{g['kind']}` | `{g['adapter']}` | "
          f"`{g['dtype_profile']}` | {g['theoretical_min_ms']:.4f} | "
          f"{g['reason']} |"
      )
  if report["cliffs"]:
    lines.extend(["", "## Roofline Cliff Alerts", ""])
    for c in report["cliffs"]:
      lines.append(
          f"- `{c['adapter']}` (`{c['kind']}`): `{c['from_case']}` "
          f"({c['from_roofline_pct']}%) -> `{c['to_case']}` "
          f"({c['to_roofline_pct']}%, -{c['drop_pct']}%)"
      )
  return "\n".join(lines) + "\n"


def _build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(
      prog="layer_sweep.py",
      description="Unseen-config sweep planner and proactive decision reports.",
  )
  sub = parser.add_subparsers(dest="command", required=True)

  p_sweep = sub.add_parser("sweep", help="Expand an unseen-config sweep spec.")
  p_sweep.add_argument("--spec", required=True, type=Path)
  p_sweep.add_argument("--out", type=Path)

  p_plan = sub.add_parser(
      "plan", help="Convert a catalog-backed suite JSON into a workload plan."
  )
  p_plan.add_argument("--suite", required=True, type=Path)
  p_plan.add_argument("--machine", type=str)
  p_plan.add_argument("--regime", type=str)
  p_plan.add_argument("--out", type=Path)

  p_dec = sub.add_parser(
      "decide", help="Build a proactive decision report from adapter results."
  )
  p_dec.add_argument("--plan", required=True, type=Path)
  p_dec.add_argument("--results", required=True, nargs="+", type=Path)
  p_dec.add_argument("--ceilings", type=Path)
  p_dec.add_argument("--cliff-drop-pct", type=float, default=15.0)
  p_dec.add_argument("--out-json", type=Path)
  p_dec.add_argument("--out-md", type=Path)
  return parser


def main(argv: Sequence[str] | None = None) -> int:
  args = _build_parser().parse_args(argv)
  try:
    if args.command == "sweep":
      spec_path = args.spec.resolve()
      plan = expand_sweep_spec(
          catalog.load_json_object(spec_path), spec_path.parent, str(spec_path)
      )
      rendered = json.dumps(plan, indent=2) + "\n"
      if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
      else:
        sys.stdout.write(rendered)
      return 0

    if args.command == "plan":
      plan = suite_to_workload_plan(
          args.suite.resolve(),
          machine_override=args.machine,
          regime_override=args.regime,
      )
      rendered = json.dumps(plan, indent=2) + "\n"
      if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
      else:
        sys.stdout.write(rendered)
      return 0

    if args.command == "decide":
      plan = catalog.load_json_object(args.plan.resolve())
      results = [catalog.load_json_object(p.resolve()) for p in args.results]
      ceilings = (
          catalog.load_json_object(args.ceilings.resolve())
          if args.ceilings
          else None
      )
      report = generate_decision_report(
          plan, results, ceilings, cliff_drop_pct=args.cliff_drop_pct
      )
      md = format_decision_markdown(report)
      if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
      if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
      if not args.out_json and not args.out_md:
        sys.stdout.write(md)
      return 0
  except (OSError, ValueError) as exc:
    sys.stderr.write(f"[aeb.sweep] ERROR: {exc}\n")
    return 1
  return 1
