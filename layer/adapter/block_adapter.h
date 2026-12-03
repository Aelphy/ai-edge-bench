// Runtime-agnostic C++17 Block Benchmark Adapter contract for Level 2 (layer/).
//
// Zero external dependencies (pure C++17 stdlib + POSIX clock_gettime),
// 100% `-fno-exceptions` clean so it compiles natively in Google3, LiteRT,
// Android NDK, ExecuTorch, ggml, and standalone C++17 toolchains.

#ifndef AEB_LAYER_ADAPTER_BLOCK_ADAPTER_H_
#define AEB_LAYER_ADAPTER_BLOCK_ADAPTER_H_

#include <time.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace aeb::layer {

// -----------------------------------------------------------------------------
// Status & Outcome Contract
// -----------------------------------------------------------------------------

enum class StatusCode {
  kOk = 0,
  kUnsupported = 1,
  kFidelityFail = 2,
  kError = 3,
};

struct AdapterStatus {
  StatusCode code = StatusCode::kOk;
  std::string message;

  bool ok() const { return code == StatusCode::kOk; }

  static AdapterStatus Ok() { return {StatusCode::kOk, ""}; }
  static AdapterStatus Unsupported(std::string reason) {
    return {StatusCode::kUnsupported, std::move(reason)};
  }
  static AdapterStatus FidelityFail(std::string reason) {
    return {StatusCode::kFidelityFail, std::move(reason)};
  }
  static AdapterStatus Error(std::string reason) {
    return {StatusCode::kError, std::move(reason)};
  }
};

inline std::string StatusCodeName(StatusCode code) {
  switch (code) {
    case StatusCode::kOk:
      return "OK";
    case StatusCode::kUnsupported:
      return "UNSUPPORTED";
    case StatusCode::kFidelityFail:
      return "FIDELITY_FAIL";
    case StatusCode::kError:
      return "ERROR";
  }
  return "ERROR";
}

// -----------------------------------------------------------------------------
// Extensible Workload, Dtype, and Regime Descriptors
// -----------------------------------------------------------------------------

struct RoleDtypeOverride {
  std::string dtype;
  double bits_per_element = 16.0;
  int block_size = 0;
};

struct DtypeProfile {
  std::string name = "fp32";
  std::string weight_dtype = "fp32";
  std::string activation_dtype = "fp32";
  std::string accumulator_dtype = "fp32";
  std::string kv_dtype = "fp32";
  int block_size = 0;
  double bits_per_weight = 32.0;
  std::map<std::string, RoleDtypeOverride> role_overrides;

  // Resolves the effective dtype string for a tensor role (e.g. "attn_qkv",
  // "ffn_down", "norm", "activations", "kv_cache").
  std::string DtypeForRole(const std::string& role) const {
    auto it = role_overrides.find(role);
    if (it != role_overrides.end()) return it->second.dtype;
    if (role == "activations") return activation_dtype;
    if (role == "kv_cache") return kv_dtype;
    return weight_dtype;
  }
};

struct RegimeSpec {
  std::string mode = "decode";  // "prefill" or "decode"
  int batch_size = 1;
  int seq_len = 1;
  int kv_len = 1;
  int threads = 1;
};

using ParamValue = std::variant<int64_t, double, bool, std::string>;

struct WorkloadSpec {
  std::string case_id;
  // Open-ended workload unit kind: "composite_block", "attention", "mlp",
  // "norm", "softmax", "rope", "linear", "ple", or any custom kind string.
  std::string kind;
  std::map<std::string, ParamValue> params;
  DtypeProfile dtype_profile;
  RegimeSpec regime;

  int64_t GetInt(const std::string& key, int64_t fallback = 0) const {
    auto it = params.find(key);
    if (it == params.end()) return fallback;
    if (const auto* v = std::get_if<int64_t>(&it->second)) return *v;
    if (const auto* d = std::get_if<double>(&it->second)) {
      return static_cast<int64_t>(*d);
    }
    return fallback;
  }

  double GetDouble(const std::string& key, double fallback = 0.0) const {
    auto it = params.find(key);
    if (it == params.end()) return fallback;
    if (const auto* d = std::get_if<double>(&it->second)) return *d;
    if (const auto* v = std::get_if<int64_t>(&it->second)) {
      return static_cast<double>(*v);
    }
    return fallback;
  }

  bool GetBool(const std::string& key, bool fallback = false) const {
    auto it = params.find(key);
    if (it == params.end()) return fallback;
    if (const auto* b = std::get_if<bool>(&it->second)) return *b;
    return fallback;
  }

  std::string GetString(const std::string& key,
                        const std::string& fallback = "") const {
    auto it = params.find(key);
    if (it == params.end()) return fallback;
    if (const auto* s = std::get_if<std::string>(&it->second)) return *s;
    return fallback;
  }
};

// -----------------------------------------------------------------------------
// Deterministic Synthetic Tensor Factory (FP32, BF16, Symmetric I8/I4/I2)
// -----------------------------------------------------------------------------

struct QuantizedTensor {
  int64_t rows = 0;
  int64_t cols = 0;
  int bits = 8;        // 8, 4, or 2
  int block_size = 0;  // 0 = per-row (per-channel), >0 = blockwise along cols
  std::vector<uint8_t> packed_data;
  std::vector<float> scales;

  // Dequantizes back to FP64 for Level A dequantized-weight reference checks.
  std::vector<double> DequantizeToFloat64() const {
    const int64_t total = rows * cols;
    std::vector<double> out(static_cast<size_t>(total), 0.0);
    const int eff_block =
        (block_size > 0) ? block_size : static_cast<int>(cols);
    const int blocks_per_row =
        static_cast<int>((cols + eff_block - 1) / eff_block);
    const int elems_per_byte = 8 / bits;
    const int mask = (1 << bits) - 1;
    const int sign_bit = 1 << (bits - 1);

    for (int64_t r = 0; r < rows; ++r) {
      for (int64_t c = 0; c < cols; ++c) {
        const int64_t idx = r * cols + c;
        const size_t byte_idx = static_cast<size_t>(idx / elems_per_byte);
        const int shift = static_cast<int>((idx % elems_per_byte) * bits);
        int q = (packed_data[byte_idx] >> shift) & mask;
        if (q & sign_bit) q -= (1 << bits);
        const int b_idx = static_cast<int>(c / eff_block);
        const float scale =
            scales[static_cast<size_t>(r * blocks_per_row + b_idx)];
        out[static_cast<size_t>(idx)] = static_cast<double>(q) * scale;
      }
    }
    return out;
  }
};

inline uint16_t FloatToBFloat16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + rounding) >> 16);
}

inline float BFloat16ToFloat(uint16_t bf16) {
  uint32_t u = static_cast<uint32_t>(bf16) << 16;
  float x = 0.0f;
  std::memcpy(&x, &u, sizeof(x));
  return x;
}

class SyntheticTensorFactory {
 public:
  explicit SyntheticTensorFactory(uint64_t seed = 0xAEB2026ULL) : seed_(seed) {}

  std::vector<float> MakeFloat32(const std::string& name, size_t count,
                                 float scale = 0.5f) const {
    uint64_t state = HashSeed(name);
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) {
      state = SplitMix64(state);
      const double u = static_cast<double>(state >> 40) / double(1ULL << 24);
      out[i] = static_cast<float>((2.0 * u - 1.0) * scale);
    }
    return out;
  }

  std::vector<uint16_t> MakeBFloat16(const std::string& name, size_t count,
                                     float scale = 0.5f) const {
    auto f32 = MakeFloat32(name, count, scale);
    std::vector<uint16_t> out(count);
    for (size_t i = 0; i < count; ++i) out[i] = FloatToBFloat16(f32[i]);
    return out;
  }

  QuantizedTensor MakeQuantizedSymmetric(const std::string& name, int64_t rows,
                                         int64_t cols, int bits,
                                         int block_size = 0,
                                         float scale = 0.5f) const {
    QuantizedTensor qt;
    if ((bits != 8 && bits != 4 && bits != 2) || rows <= 0 || cols <= 0) {
      return qt;
    }
    qt.rows = rows;
    qt.cols = cols;
    qt.bits = bits;
    qt.block_size = block_size;
    const auto f32 = MakeFloat32(name, static_cast<size_t>(rows * cols), scale);
    const int eff_block =
        (block_size > 0) ? block_size : static_cast<int>(cols);
    const int blocks_per_row =
        static_cast<int>((cols + eff_block - 1) / eff_block);
    const int qmax = (1 << (bits - 1)) - 1;
    const int elems_per_byte = 8 / bits;
    const int mask = (1 << bits) - 1;

    qt.scales.assign(static_cast<size_t>(rows * blocks_per_row), 1.0f);
    qt.packed_data.assign(
        static_cast<size_t>((rows * cols + elems_per_byte - 1) /
                            elems_per_byte),
        0);

    for (int64_t r = 0; r < rows; ++r) {
      for (int b = 0; b < blocks_per_row; ++b) {
        const int64_t c0 = static_cast<int64_t>(b) * eff_block;
        const int64_t c1 = std::min<int64_t>(cols, c0 + eff_block);
        float amax = 0.0f;
        for (int64_t c = c0; c < c1; ++c) {
          amax =
              std::max(amax, std::fabs(f32[static_cast<size_t>(r * cols + c)]));
        }
        const float s =
            (amax > 0.0f) ? (amax / static_cast<float>(qmax)) : 1.0f;
        qt.scales[static_cast<size_t>(r * blocks_per_row + b)] = s;
        for (int64_t c = c0; c < c1; ++c) {
          const float v = f32[static_cast<size_t>(r * cols + c)] / s;
          int q = static_cast<int>(std::llround(v));
          q = std::max(-qmax, std::min(qmax, q));
          const int64_t idx = r * cols + c;
          const size_t byte_idx = static_cast<size_t>(idx / elems_per_byte);
          const int shift = static_cast<int>((idx % elems_per_byte) * bits);
          qt.packed_data[byte_idx] |= static_cast<uint8_t>((q & mask) << shift);
        }
      }
    }
    return qt;
  }

 private:
  static uint64_t SplitMix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }

  uint64_t HashSeed(const std::string& name) const {
    uint64_t h = seed_;
    for (unsigned char ch : name) {
      h = SplitMix64(h ^ static_cast<uint64_t>(ch));
    }
    return h;
  }

  uint64_t seed_;
};

// -----------------------------------------------------------------------------
// Numerical Fidelity Metrics
// -----------------------------------------------------------------------------

struct FidelityMetrics {
  double cosine_sim = 1.0;
  double max_rel_l2 = 0.0;
  double sqnr_db = 120.0;
  int nan_inf_count = 0;
};

inline FidelityMetrics ComputeFidelity(const std::vector<double>& ref_fp64,
                                       const std::vector<float>& actual_fp32) {
  FidelityMetrics m;
  const size_t n = std::min(ref_fp64.size(), actual_fp32.size());
  double dot = 0.0, ref_sq = 0.0, act_sq = 0.0, err_sq = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double a = static_cast<double>(actual_fp32[i]);
    const double r = ref_fp64[i];
    if (!std::isfinite(a) || !std::isfinite(r)) {
      ++m.nan_inf_count;
      continue;
    }
    dot += r * a;
    ref_sq += r * r;
    act_sq += a * a;
    const double diff = r - a;
    err_sq += diff * diff;
  }
  if (ref_sq > 0.0 && act_sq > 0.0) {
    m.cosine_sim = dot / (std::sqrt(ref_sq) * std::sqrt(act_sq));
  }
  m.max_rel_l2 = (ref_sq > 0.0) ? std::sqrt(err_sq / ref_sq) : 0.0;
  if (err_sq <= 1e-30) {
    m.sqnr_db = 120.0;
  } else if (ref_sq > 0.0) {
    m.sqnr_db = 10.0 * std::log10(ref_sq / err_sq);
  } else {
    m.sqnr_db = 0.0;
  }
  return m;
}

// -----------------------------------------------------------------------------
// Core Runtime-Agnostic BlockBenchAdapter Interface
// -----------------------------------------------------------------------------

class BlockBenchAdapter {
 public:
  virtual ~BlockBenchAdapter() = default;

  virtual std::string Name() const = 0;

  virtual bool SupportsKind(const std::string& kind) const = 0;

  virtual AdapterStatus Prepare(const WorkloadSpec& spec,
                                const SyntheticTensorFactory& factory) = 0;

  virtual AdapterStatus RunOnce() = 0;

  virtual AdapterStatus ReadOutput(std::vector<float>* out,
                                   std::vector<int64_t>* shape) = 0;

  virtual bool ComputeReferenceFp64(const WorkloadSpec& /*spec*/,
                                    const SyntheticTensorFactory& /*factory*/,
                                    std::vector<double>* /*ref_out*/) const {
    return false;
  }
};

// -----------------------------------------------------------------------------
// Exception-Free Minimal JSON Parser & Writer
// -----------------------------------------------------------------------------

namespace detail {

struct JsonValue {
  using Object = std::map<std::string, JsonValue>;
  using Array = std::vector<JsonValue>;
  std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array,
               Object>
      data = nullptr;

  bool IsObject() const { return std::holds_alternative<Object>(data); }
  bool IsArray() const { return std::holds_alternative<Array>(data); }
  bool IsString() const { return std::holds_alternative<std::string>(data); }
  bool IsBool() const { return std::holds_alternative<bool>(data); }
  bool IsInt() const { return std::holds_alternative<int64_t>(data); }
  bool IsDouble() const { return std::holds_alternative<double>(data); }

  const Object& AsObject() const { return std::get<Object>(data); }
  const Array& AsArray() const { return std::get<Array>(data); }
  const std::string& AsString() const { return std::get<std::string>(data); }
  double AsNumber() const {
    if (IsInt()) return static_cast<double>(std::get<int64_t>(data));
    return std::get<double>(data);
  }
  int64_t AsInt() const {
    if (IsInt()) return std::get<int64_t>(data);
    return static_cast<int64_t>(std::get<double>(data));
  }
};

class JsonParser {
 public:
  explicit JsonParser(const std::string& src) : s_(src) {}

  bool Parse(JsonValue* out, std::string* err) {
    SkipWs();
    if (!ParseValue(out, err)) return false;
    SkipWs();
    if (pos_ != s_.size()) {
      *err = "Trailing JSON tokens";
      return false;
    }
    return true;
  }

 private:
  void SkipWs() {
    while (pos_ < s_.size() &&
           std::isspace(static_cast<unsigned char>(s_[pos_]))) {
      ++pos_;
    }
  }

  bool ParseValue(JsonValue* out, std::string* err) {
    SkipWs();
    if (pos_ >= s_.size()) {
      *err = "Unexpected end of JSON";
      return false;
    }
    char c = s_[pos_];
    if (c == '{') return ParseObject(out, err);
    if (c == '[') return ParseArray(out, err);
    if (c == '"') {
      std::string str;
      if (!ParseString(&str, err)) return false;
      *out = JsonValue{std::move(str)};
      return true;
    }
    if (c == 't') {
      if (!Expect("true", err)) return false;
      *out = JsonValue{true};
      return true;
    }
    if (c == 'f') {
      if (!Expect("false", err)) return false;
      *out = JsonValue{false};
      return true;
    }
    if (c == 'n') {
      if (!Expect("null", err)) return false;
      *out = JsonValue{nullptr};
      return true;
    }
    return ParseNumber(out, err);
  }

  bool Expect(const char* lit, std::string* err) {
    const size_t n = std::strlen(lit);
    if (s_.compare(pos_, n, lit) != 0) {
      *err = std::string("Expected ") + lit;
      return false;
    }
    pos_ += n;
    return true;
  }

  bool ParseString(std::string* out, std::string* err) {
    if (pos_ >= s_.size() || s_[pos_] != '"') {
      *err = "Expected '\"'";
      return false;
    }
    ++pos_;
    out->clear();
    while (pos_ < s_.size()) {
      char c = s_[pos_++];
      if (c == '"') return true;
      if (c == '\\') {
        if (pos_ >= s_.size()) {
          *err = "Bad escape";
          return false;
        }
        char e = s_[pos_++];
        if (e == '"' || e == '\\' || e == '/') {
          out->push_back(e);
        } else if (e == 'n') {
          out->push_back('\n');
        } else if (e == 't') {
          out->push_back('\t');
        } else if (e == 'r') {
          out->push_back('\r');
        } else {
          out->push_back(e);
        }
      } else {
        out->push_back(c);
      }
    }
    *err = "Unterminated string";
    return false;
  }

  bool ParseNumber(JsonValue* out, std::string* err) {
    const size_t start = pos_;
    bool is_float = false;
    if (s_[pos_] == '-') ++pos_;
    while (pos_ < s_.size() &&
           std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
      ++pos_;
    }
    if (pos_ < s_.size() && s_[pos_] == '.') {
      is_float = true;
      ++pos_;
      while (pos_ < s_.size() &&
             std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        ++pos_;
      }
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
      while (pos_ < s_.size() &&
             std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        ++pos_;
      }
    }
    const std::string tok = s_.substr(start, pos_ - start);
    if (tok.empty()) {
      *err = "Invalid JSON number";
      return false;
    }
    char* end_ptr = nullptr;
    if (is_float) {
      double v = std::strtod(tok.c_str(), &end_ptr);
      if (end_ptr != tok.c_str() + tok.size()) {
        *err = "Invalid float token: " + tok;
        return false;
      }
      *out = JsonValue{v};
    } else {
      long long v = std::strtoll(tok.c_str(), &end_ptr, 10);
      if (end_ptr != tok.c_str() + tok.size()) {
        *err = "Invalid int token: " + tok;
        return false;
      }
      *out = JsonValue{static_cast<int64_t>(v)};
    }
    return true;
  }

  bool ParseArray(JsonValue* out, std::string* err) {
    ++pos_;
    JsonValue::Array arr;
    SkipWs();
    if (pos_ < s_.size() && s_[pos_] == ']') {
      ++pos_;
      *out = JsonValue{std::move(arr)};
      return true;
    }
    while (true) {
      JsonValue elem;
      if (!ParseValue(&elem, err)) return false;
      arr.push_back(std::move(elem));
      SkipWs();
      if (pos_ >= s_.size()) {
        *err = "Unterminated array";
        return false;
      }
      if (s_[pos_] == ']') {
        ++pos_;
        *out = JsonValue{std::move(arr)};
        return true;
      }
      if (s_[pos_] != ',') {
        *err = "Expected ',' in array";
        return false;
      }
      ++pos_;
    }
  }

  bool ParseObject(JsonValue* out, std::string* err) {
    ++pos_;
    JsonValue::Object obj;
    SkipWs();
    if (pos_ < s_.size() && s_[pos_] == '}') {
      ++pos_;
      *out = JsonValue{std::move(obj)};
      return true;
    }
    while (true) {
      SkipWs();
      std::string key;
      if (!ParseString(&key, err)) return false;
      SkipWs();
      if (pos_ >= s_.size() || s_[pos_] != ':') {
        *err = "Expected ':' in object";
        return false;
      }
      ++pos_;
      JsonValue val;
      if (!ParseValue(&val, err)) return false;
      obj.emplace(std::move(key), std::move(val));
      SkipWs();
      if (pos_ >= s_.size()) {
        *err = "Unterminated object";
        return false;
      }
      if (s_[pos_] == '}') {
        ++pos_;
        *out = JsonValue{std::move(obj)};
        return true;
      }
      if (s_[pos_] != ',') {
        *err = "Expected ',' in object";
        return false;
      }
      ++pos_;
    }
  }

  const std::string& s_;
  size_t pos_ = 0;
};

inline std::string EscapeJson(const std::string& in) {
  std::string out;
  out.reserve(in.size() + 8);
  for (char c : in) {
    if (c == '"') {
      out += "\\\"";
    } else if (c == '\\') {
      out += "\\\\";
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\r') {
      out += "\\r";
    } else if (c == '\t') {
      out += "\\t";
    } else {
      out.push_back(c);
    }
  }
  return out;
}

inline double NowMs() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<double>(ts.tv_sec) * 1e3 +
         static_cast<double>(ts.tv_nsec) * 1e-6;
}

}  // namespace detail

// Parses `aeb.layer.workload_plan/1` JSON file into `out` (no exceptions).
inline AdapterStatus LoadWorkloadPlan(const std::string& path,
                                      std::vector<WorkloadSpec>* out) {
  out->clear();
  std::ifstream in(path);
  if (!in) return AdapterStatus::Error("Cannot open workload plan: " + path);
  std::ostringstream ss;
  ss << in.rdbuf();
  detail::JsonValue root;
  std::string err;
  if (!detail::JsonParser(ss.str()).Parse(&root, &err) || !root.IsObject()) {
    return AdapterStatus::Error("JSON parse failed: " + err);
  }
  const auto& obj = root.AsObject();
  auto schema_it = obj.find("schema");
  if (schema_it == obj.end() || !schema_it->second.IsString() ||
      schema_it->second.AsString() != "aeb.layer.workload_plan/1") {
    return AdapterStatus::Error("Unsupported workload plan schema");
  }
  auto cases_it = obj.find("cases");
  if (cases_it == obj.end() || !cases_it->second.IsArray()) {
    return AdapterStatus::Error("Workload plan missing 'cases' array");
  }
  for (const auto& item : cases_it->second.AsArray()) {
    if (!item.IsObject()) continue;
    const auto& c = item.AsObject();
    auto cid_it = c.find("case_id");
    auto kind_it = c.find("kind");
    if (cid_it == c.end() || !cid_it->second.IsString() || kind_it == c.end() ||
        !kind_it->second.IsString()) {
      return AdapterStatus::Error("Case missing string 'case_id' or 'kind'");
    }
    WorkloadSpec ws;
    ws.case_id = cid_it->second.AsString();
    ws.kind = kind_it->second.AsString();
    if (auto it = c.find("params"); it != c.end() && it->second.IsObject()) {
      for (const auto& [k, v] : it->second.AsObject()) {
        if (v.IsBool()) {
          ws.params[k] = std::get<bool>(v.data);
        } else if (v.IsInt()) {
          ws.params[k] = v.AsInt();
        } else if (v.IsDouble()) {
          ws.params[k] = v.AsNumber();
        } else if (v.IsString()) {
          ws.params[k] = v.AsString();
        }
      }
    }
    if (auto it = c.find("dtype_profile");
        it != c.end() && it->second.IsObject()) {
      const auto& dp = it->second.AsObject();
      if (auto f = dp.find("name"); f != dp.end() && f->second.IsString()) {
        ws.dtype_profile.name = f->second.AsString();
      }
      if (auto f = dp.find("weight_dtype");
          f != dp.end() && f->second.IsString()) {
        ws.dtype_profile.weight_dtype = f->second.AsString();
      }
      if (auto f = dp.find("activation_dtype");
          f != dp.end() && f->second.IsString()) {
        ws.dtype_profile.activation_dtype = f->second.AsString();
      }
      if (auto f = dp.find("accumulator_dtype");
          f != dp.end() && f->second.IsString()) {
        ws.dtype_profile.accumulator_dtype = f->second.AsString();
      }
      if (auto f = dp.find("kv_dtype"); f != dp.end() && f->second.IsString()) {
        ws.dtype_profile.kv_dtype = f->second.AsString();
      }
      if (auto f = dp.find("block_size");
          f != dp.end() && (f->second.IsInt() || f->second.IsDouble())) {
        ws.dtype_profile.block_size = static_cast<int>(f->second.AsInt());
      }
      if (auto f = dp.find("bits_per_weight");
          f != dp.end() && (f->second.IsInt() || f->second.IsDouble())) {
        ws.dtype_profile.bits_per_weight = f->second.AsNumber();
      }
      if (auto ro = dp.find("role_overrides");
          ro != dp.end() && ro->second.IsObject()) {
        for (const auto& [role, rval] : ro->second.AsObject()) {
          if (!rval.IsObject()) continue;
          const auto& robj = rval.AsObject();
          auto dt_it = robj.find("dtype");
          if (dt_it == robj.end() || !dt_it->second.IsString()) continue;
          RoleDtypeOverride ov;
          ov.dtype = dt_it->second.AsString();
          if (auto b = robj.find("bits_per_element");
              b != robj.end() && (b->second.IsInt() || b->second.IsDouble())) {
            ov.bits_per_element = b->second.AsNumber();
          }
          if (auto bs = robj.find("block_size");
              bs != robj.end() &&
              (bs->second.IsInt() || bs->second.IsDouble())) {
            ov.block_size = static_cast<int>(bs->second.AsInt());
          }
          ws.dtype_profile.role_overrides[role] = std::move(ov);
        }
      }
    }
    if (auto it = c.find("regime"); it != c.end() && it->second.IsObject()) {
      const auto& r = it->second.AsObject();
      if (auto f = r.find("mode"); f != r.end() && f->second.IsString()) {
        ws.regime.mode = f->second.AsString();
      }
      if (auto f = r.find("batch_size");
          f != r.end() && (f->second.IsInt() || f->second.IsDouble())) {
        ws.regime.batch_size = static_cast<int>(f->second.AsInt());
      }
      if (auto f = r.find("seq_len");
          f != r.end() && (f->second.IsInt() || f->second.IsDouble())) {
        ws.regime.seq_len = static_cast<int>(f->second.AsInt());
      }
      if (auto f = r.find("kv_len");
          f != r.end() && (f->second.IsInt() || f->second.IsDouble())) {
        ws.regime.kv_len = static_cast<int>(f->second.AsInt());
      }
      if (auto f = r.find("threads");
          f != r.end() && (f->second.IsInt() || f->second.IsDouble())) {
        ws.regime.threads = static_cast<int>(f->second.AsInt());
      }
    }
    out->push_back(std::move(ws));
  }
  return AdapterStatus::Ok();
}

// -----------------------------------------------------------------------------
// Standardized Benchmark Runner & JSON Emitter
// -----------------------------------------------------------------------------

struct RunConfig {
  int warmup_iters = 2;
  int trials = 5;
  size_t cache_flush_mb = 0;
  uint64_t seed = 0xAEB2026ULL;
  std::string machine = "local";
};

struct CaseResult {
  std::string case_id;
  std::string kind;
  AdapterStatus status;
  double median_ms = 0.0;
  double min_ms = 0.0;
  double p95_ms = 0.0;
  int trials = 0;
  bool has_fidelity = false;
  FidelityMetrics fidelity;
};

inline std::vector<CaseResult> RunWorkloadPlan(
    BlockBenchAdapter& adapter, const std::vector<WorkloadSpec>& plan,
    const RunConfig& cfg) {
  SyntheticTensorFactory factory(cfg.seed);
  std::vector<uint8_t> flush_buf(cfg.cache_flush_mb * 1024ULL * 1024ULL, 1);
  volatile uint64_t flush_sink = 0;
  std::vector<CaseResult> results;
  results.reserve(plan.size());

  for (const auto& spec : plan) {
    CaseResult cr;
    cr.case_id = spec.case_id;
    cr.kind = spec.kind;
    if (!adapter.SupportsKind(spec.kind)) {
      cr.status = AdapterStatus::Unsupported("adapter does not support kind=" +
                                             spec.kind);
      results.push_back(std::move(cr));
      continue;
    }
    cr.status = adapter.Prepare(spec, factory);
    if (!cr.status.ok()) {
      results.push_back(std::move(cr));
      continue;
    }
    for (int w = 0; w < cfg.warmup_iters; ++w) {
      cr.status = adapter.RunOnce();
      if (!cr.status.ok()) break;
    }
    if (!cr.status.ok()) {
      results.push_back(std::move(cr));
      continue;
    }

    std::vector<double> times_ms;
    times_ms.reserve(static_cast<size_t>(cfg.trials));
    for (int t = 0; t < cfg.trials; ++t) {
      if (!flush_buf.empty()) {
        uint64_t sum = 0;
        for (size_t i = 0; i < flush_buf.size(); i += 64) sum += flush_buf[i];
        flush_sink += sum;
      }
      const double t0 = detail::NowMs();
      cr.status = adapter.RunOnce();
      const double t1 = detail::NowMs();
      if (!cr.status.ok()) break;
      times_ms.push_back(t1 - t0);
    }
    if (!cr.status.ok()) {
      results.push_back(std::move(cr));
      continue;
    }

    std::sort(times_ms.begin(), times_ms.end());
    cr.trials = static_cast<int>(times_ms.size());
    cr.min_ms = times_ms.front();
    cr.median_ms = times_ms[times_ms.size() / 2];
    cr.p95_ms = times_ms[static_cast<size_t>(std::min<size_t>(
        times_ms.size() - 1, static_cast<size_t>(times_ms.size() * 0.95)))];

    std::vector<double> ref_fp64;
    if (adapter.ComputeReferenceFp64(spec, factory, &ref_fp64)) {
      std::vector<float> out_fp32;
      std::vector<int64_t> out_shape;
      if (adapter.ReadOutput(&out_fp32, &out_shape).ok()) {
        cr.fidelity = ComputeFidelity(ref_fp64, out_fp32);
        cr.has_fidelity = true;
        if (cr.fidelity.nan_inf_count > 0) {
          cr.status = AdapterStatus::FidelityFail("NaN/Inf in output tensor");
        }
      }
    }
    results.push_back(std::move(cr));
  }
  (void)flush_sink;
  return results;
}

inline AdapterStatus WriteAdapterResultsJson(
    const std::string& out_path, const std::string& adapter_name,
    const std::string& machine, const std::vector<CaseResult>& results) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(6);
  os << "{\n"
     << "  \"schema\": \"aeb.layer.adapter_results/1\",\n"
     << "  \"adapter\": \"" << detail::EscapeJson(adapter_name) << "\",\n"
     << "  \"machine\": \"" << detail::EscapeJson(machine) << "\",\n"
     << "  \"results\": [\n";
  for (size_t i = 0; i < results.size(); ++i) {
    const auto& r = results[i];
    os << "    {\n"
       << "      \"case_id\": \"" << detail::EscapeJson(r.case_id) << "\",\n"
       << "      \"kind\": \"" << detail::EscapeJson(r.kind) << "\",\n"
       << "      \"status\": \"" << StatusCodeName(r.status.code) << "\",\n"
       << "      \"reason\": \"" << detail::EscapeJson(r.status.message)
       << "\",\n"
       << "      \"median_ms\": " << r.median_ms << ",\n"
       << "      \"min_ms\": " << r.min_ms << ",\n"
       << "      \"p95_ms\": " << r.p95_ms << ",\n"
       << "      \"trials\": " << r.trials;
    if (r.has_fidelity) {
      os << ",\n"
         << "      \"cosine_sim\": " << r.fidelity.cosine_sim << ",\n"
         << "      \"max_rel_l2\": " << r.fidelity.max_rel_l2 << ",\n"
         << "      \"sqnr_db\": " << r.fidelity.sqnr_db << ",\n"
         << "      \"nan_inf_count\": " << r.fidelity.nan_inf_count << "\n";
    } else {
      os << "\n";
    }
    os << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
  }
  os << "  ]\n}\n";

  if (out_path.empty() || out_path == "-") {
    std::cout << os.str();
    return AdapterStatus::Ok();
  }
  std::ofstream f(out_path);
  if (!f) {
    return AdapterStatus::Error("Cannot write results JSON: " + out_path);
  }
  f << os.str();
  return AdapterStatus::Ok();
}

}  // namespace aeb::layer

#endif  // AEB_LAYER_ADAPTER_BLOCK_ADAPTER_H_
