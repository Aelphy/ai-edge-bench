# Layer Runner, Roofline & Dashboard Scripts (`layer/scripts/`)

Orchestration, whole-subgraph roofline calculation, and dashboard generation scripts for Level 2 (`layer/`):

- [layer_catalog.py](layer_catalog.py) — Validates `layer/catalog/` and `layer/suites/` schemas, summarizes deduplicated canonical layers, scouts HuggingFace `config.json` files (`scout --merge-into`), and resolves catalog-backed suites (`resolve`).
- [test_layer_catalog.py](test_layer_catalog.py) — Hermetic unit tests covering catalog/hyperparam schema validation, HF config scouting, suite resolution, and CLI error handling.
- [layer_sweep.py](layer_sweep.py) — Expands unseen-config and custom/mixed-dtype sweep specs (`sweep`), converts catalog suites to workload plans (`plan`), and builds proactive decision reports with Roofline ceilings, kernel-gap rankings, and cliff alerts (`decide`).
- [test_layer_sweep.py](test_layer_sweep.py) — Hermetic unit and C++17 end-to-end tests for `aeb.sweep` and `layer/adapter/`.
- [generate_layer_report.py](generate_layer_report.py) — Combines Level 1 empirical hardware ceilings (`kernel/reports/.../ceilings_*.json`), Level 2 raw benchmark & two-level FP64 verification JSONs (`layer/reports/<date>-<suite>/raw/`), and Level 3 end-to-end model metrics (`model/reports/.../data.json`) to compute Whole-Subgraph Practical Roofline Utilization (%), 60-layer L2→L3 projections, and emit `layer_report_*.json` and `layer_report_*.md` (with Mermaid charts).
- [update_dashboard.py](update_dashboard.py) — Aggregates dated `layer/reports/YYYY-MM-DD-<suite>/` reports and emits the interactive HTML/SVG dashboard ([../dashboards/index.html](../dashboards/index.html)), structured JSON ([../dashboards/data.json](../dashboards/data.json)), and GitHub Markdown dashboard ([../dashboards/README.md](../dashboards/README.md)).

## Usage

```bash
# Regenerate the 2026-11-26 Gemma 4 31B Apple M5 Max report and dashboard:
make -C layer report-arm64

# Update layer/dashboards/ across all dated reports:
make layer-dashboard
```
