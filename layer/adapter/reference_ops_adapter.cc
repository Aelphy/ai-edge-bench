// Zero-dependency C++17 reference BlockBenchAdapter for standalone `norm`
// (RMSNorm) and `softmax` (with optional logit softcapping) across fp32/bf16.
//
// Demonstrates how any existing block or op implementation plugs into
// `block_adapter.h`, returning structured `UNSUPPORTED(reason)` for unseen
// kinds or custom datatypes not yet implemented by this backend.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "block_adapter.h"

namespace {

using ::aeb::layer::AdapterStatus;
using ::aeb::layer::BFloat16ToFloat;
using ::aeb::layer::BlockBenchAdapter;
using ::aeb::layer::FloatToBFloat16;
using ::aeb::layer::LoadWorkloadPlan;
using ::aeb::layer::RunConfig;
using ::aeb::layer::RunWorkloadPlan;
using ::aeb::layer::SyntheticTensorFactory;
using ::aeb::layer::WorkloadSpec;
using ::aeb::layer::WriteAdapterResultsJson;

class ReferenceOpsAdapter final : public BlockBenchAdapter {
 public:
  std::string Name() const override { return "reference-cpp-ops"; }

  bool SupportsKind(const std::string& kind) const override {
    return kind == "norm" || kind == "softmax";
  }

  AdapterStatus Prepare(const WorkloadSpec& spec,
                        const SyntheticTensorFactory& factory) override {
    spec_ = spec;
    const std::string act_dtype =
        spec.dtype_profile.DtypeForRole("activations");
    if (act_dtype != "fp32" && act_dtype != "bf16") {
      return AdapterStatus::Unsupported(
          "no native kernel for activation_dtype=" + act_dtype);
    }
    use_bf16_ = (act_dtype == "bf16");

    if (spec.kind == "norm") {
      const std::string w_dtype = spec.dtype_profile.DtypeForRole("norm");
      if (w_dtype != "fp32" && w_dtype != "bf16") {
        return AdapterStatus::Unsupported("no native kernel for norm weight=" +
                                          w_dtype);
      }
      rows_ = static_cast<int64_t>(spec.regime.batch_size) *
              (spec.regime.mode == "decode" ? 1 : spec.regime.seq_len);
      cols_ = spec.GetInt("hidden_size", spec.GetInt("dim", 0));
      eps_ = static_cast<float>(spec.GetDouble("eps", 1e-6));
      if (rows_ <= 0 || cols_ <= 0) {
        return AdapterStatus::Error(
            "norm requires positive rows and hidden_size");
      }
      input_ = factory.MakeFloat32("x", static_cast<size_t>(rows_ * cols_));
      weight_ = factory.MakeFloat32("gamma", static_cast<size_t>(cols_), 1.0f);
      if (use_bf16_) {
        for (float& v : input_) v = BFloat16ToFloat(FloatToBFloat16(v));
        for (float& v : weight_) v = BFloat16ToFloat(FloatToBFloat16(v));
      }
      output_.assign(static_cast<size_t>(rows_ * cols_), 0.0f);
      return AdapterStatus::Ok();
    }

    if (spec.kind == "softmax") {
      const int64_t tokens =
          static_cast<int64_t>(spec.regime.batch_size) *
          (spec.regime.mode == "decode" ? 1 : spec.regime.seq_len);
      const int64_t heads = spec.GetInt("num_heads", 1);
      rows_ = spec.GetInt("num_rows", tokens * heads);
      cols_ = spec.GetInt("dim", spec.regime.kv_len);
      softcap_ = static_cast<float>(spec.GetDouble("logit_softcap", 0.0));
      if (rows_ <= 0 || cols_ <= 0) {
        return AdapterStatus::Error("softmax requires positive rows and dim");
      }
      input_ = factory.MakeFloat32("logits", static_cast<size_t>(rows_ * cols_),
                                   2.0f);
      if (use_bf16_) {
        for (float& v : input_) v = BFloat16ToFloat(FloatToBFloat16(v));
      }
      output_.assign(static_cast<size_t>(rows_ * cols_), 0.0f);
      return AdapterStatus::Ok();
    }

    return AdapterStatus::Unsupported("unsupported kind=" + spec.kind);
  }

  AdapterStatus RunOnce() override {
    if (spec_.kind == "norm") {
      for (int64_t r = 0; r < rows_; ++r) {
        const float* x = input_.data() + r * cols_;
        float* y = output_.data() + r * cols_;
        float sq_sum = 0.0f;
        for (int64_t c = 0; c < cols_; ++c) sq_sum += x[c] * x[c];
        const float inv =
            1.0f / std::sqrt(sq_sum / static_cast<float>(cols_) + eps_);
        for (int64_t c = 0; c < cols_; ++c) {
          float val = x[c] * inv * weight_[static_cast<size_t>(c)];
          y[c] = use_bf16_ ? BFloat16ToFloat(FloatToBFloat16(val)) : val;
        }
      }
      return AdapterStatus::Ok();
    }
    if (spec_.kind == "softmax") {
      for (int64_t r = 0; r < rows_; ++r) {
        const float* x = input_.data() + r * cols_;
        float* y = output_.data() + r * cols_;
        float max_v = -1e30f;
        for (int64_t c = 0; c < cols_; ++c) {
          float v = x[c];
          if (softcap_ > 0.0f) v = std::tanh(v / softcap_) * softcap_;
          if (v > max_v) max_v = v;
        }
        float sum = 0.0f;
        for (int64_t c = 0; c < cols_; ++c) {
          float v = x[c];
          if (softcap_ > 0.0f) v = std::tanh(v / softcap_) * softcap_;
          y[c] = std::exp(v - max_v);
          sum += y[c];
        }
        const float inv = 1.0f / sum;
        for (int64_t c = 0; c < cols_; ++c) {
          float val = y[c] * inv;
          y[c] = use_bf16_ ? BFloat16ToFloat(FloatToBFloat16(val)) : val;
        }
      }
      return AdapterStatus::Ok();
    }
    return AdapterStatus::Unsupported("unsupported kind=" + spec_.kind);
  }

  AdapterStatus ReadOutput(std::vector<float>* out,
                           std::vector<int64_t>* shape) override {
    *out = output_;
    *shape = {rows_, cols_};
    return AdapterStatus::Ok();
  }

  bool ComputeReferenceFp64(const WorkloadSpec& spec,
                            const SyntheticTensorFactory& factory,
                            std::vector<double>* ref_out) const override {
    if (spec.kind == "norm") {
      const auto x =
          factory.MakeFloat32("x", static_cast<size_t>(rows_ * cols_));
      const auto w =
          factory.MakeFloat32("gamma", static_cast<size_t>(cols_), 1.0f);
      ref_out->assign(static_cast<size_t>(rows_ * cols_), 0.0);
      for (int64_t r = 0; r < rows_; ++r) {
        double sq_sum = 0.0;
        for (int64_t c = 0; c < cols_; ++c) {
          const double v = x[static_cast<size_t>(r * cols_ + c)];
          sq_sum += v * v;
        }
        const double inv =
            1.0 / std::sqrt(sq_sum / static_cast<double>(cols_) + eps_);
        for (int64_t c = 0; c < cols_; ++c) {
          (*ref_out)[static_cast<size_t>(r * cols_ + c)] =
              static_cast<double>(x[static_cast<size_t>(r * cols_ + c)]) * inv *
              static_cast<double>(w[static_cast<size_t>(c)]);
        }
      }
      return true;
    }
    if (spec.kind == "softmax") {
      const auto x = factory.MakeFloat32(
          "logits", static_cast<size_t>(rows_ * cols_), 2.0f);
      ref_out->assign(static_cast<size_t>(rows_ * cols_), 0.0);
      for (int64_t r = 0; r < rows_; ++r) {
        double max_v = -1e300;
        for (int64_t c = 0; c < cols_; ++c) {
          double v = x[static_cast<size_t>(r * cols_ + c)];
          if (softcap_ > 0.0f) v = std::tanh(v / softcap_) * softcap_;
          if (v > max_v) max_v = v;
        }
        double sum = 0.0;
        for (int64_t c = 0; c < cols_; ++c) {
          double v = x[static_cast<size_t>(r * cols_ + c)];
          if (softcap_ > 0.0f) v = std::tanh(v / softcap_) * softcap_;
          const double e = std::exp(v - max_v);
          (*ref_out)[static_cast<size_t>(r * cols_ + c)] = e;
          sum += e;
        }
        for (int64_t c = 0; c < cols_; ++c) {
          (*ref_out)[static_cast<size_t>(r * cols_ + c)] /= sum;
        }
      }
      return true;
    }
    return false;
  }

 private:
  WorkloadSpec spec_;
  bool use_bf16_ = false;
  int64_t rows_ = 0;
  int64_t cols_ = 0;
  float eps_ = 1e-6f;
  float softcap_ = 0.0f;
  std::vector<float> input_;
  std::vector<float> weight_;
  std::vector<float> output_;
};

}  // namespace

int main(int argc, char** argv) {
  std::string plan_path;
  std::string out_path = "-";
  RunConfig cfg;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--plan" && i + 1 < argc)
      plan_path = argv[++i];
    else if (arg == "--out" && i + 1 < argc)
      out_path = argv[++i];
    else if (arg == "--trials" && i + 1 < argc)
      cfg.trials = std::atoi(argv[++i]);
    else if (arg == "--warmup" && i + 1 < argc) {
      cfg.warmup_iters = std::atoi(argv[++i]);
    } else if (arg == "--machine" && i + 1 < argc) {
      cfg.machine = argv[++i];
    }
  }
  if (plan_path.empty()) {
    std::cerr << "Usage: reference_ops_adapter --plan <plan.json> "
                 "[--out <results.json>] [--trials N] [--warmup N]\n";
    return 2;
  }

  std::vector<WorkloadSpec> plan;
  if (auto s = LoadWorkloadPlan(plan_path, &plan); !s.ok()) {
    std::cerr << "[reference_ops_adapter] ERROR: " << s.message << "\n";
    return 1;
  }
  ReferenceOpsAdapter adapter;
  const auto results = RunWorkloadPlan(adapter, plan, cfg);
  if (auto s = WriteAdapterResultsJson(out_path, adapter.Name(), cfg.machine,
                                       results);
      !s.ok()) {
    std::cerr << "[reference_ops_adapter] ERROR: " << s.message << "\n";
    return 1;
  }
  return 0;
}
