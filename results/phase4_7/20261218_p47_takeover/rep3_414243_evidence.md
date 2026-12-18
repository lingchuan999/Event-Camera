# rep3 请求 41/42/43 证据归档（Phase 4.7 冻结版本 5d5b8b4）

原始文件位于 Jetson：`results/phase4_7/20261218_p47/a3_short/source_5m_x3/rep3/`（`run/trigger_accounting.jsonl`、`logs/alerts.jsonl`、`worker.log`、`model.log`）。本目录不复制原始大日志，仅归档核实结论与关键行。

## 对账时间线（ts_mono_ms）

- `41 written` 14888154 frame 3647 → `claimed` 14888189.05 → `http_sent` 14888189.46 → `vlm_returned` 14895206.77 → `vlm_failed` 14895207.13 `json_parse_error: Unterminated string starting at: line 1 column 44 (char 43)` → `evidence_written` 14895216.12 `ok=False,level=error`；告警 `id=41, level=error, end_to_end_s=7.054, latency_s=7.02`。
- `42 written` 14891155 frame 3737 → `overwritten` 14894221 `replaced_by=43`（未 claimed、未推理、无告警）。
- `43 written` 14894221 frame 3829 → `claimed` 14895216.9 → `http_sent` 14895217.19 → `vlm_succeeded` 14897215.47 `normal` → `evidence_written` 14897225.24；告警 `id=43, level=normal, end_to_end_s=2.996, latency_s=2.0`。

## 模型日志核对

- `model.log` 共 98 个任务；`task 1664` 是唯一 `eval_tokens=160` 的任务：`prompt_ms=546.74 (250 tok)`、`eval_ms=6448.85 (160 tok)`、`total_ms=6995.59 (410 tok)`、`n_tokens=489`，与 `#41` 的 7.02s/7.054s 完全对应。
- `finish_reason` 字段未写入 model.log/alerts.jsonl；结合 `eval_tokens==max_tokens=160` 与未闭合 JSON，判定为 `max_tokens=160` 截断（强证据推断，非字段直读）。

## 汇总与判定

- 99 个 trigger_id：97 成功 + 1 失败（41）+ 1 覆盖（42→43）；`partition_valid=true`，无未解释缺口、无重复终态。
- 结论：账目完整 ≠ 推理全部成功；`vlm_over_3s_count=1`（#41），失败按 `error` 记录，未降级为 normal。回归测试见 `tests/test_alert_audit.py::test_rep3_request41_max_token_truncation_and_42_overwrite_no_duplicate_alert`。
