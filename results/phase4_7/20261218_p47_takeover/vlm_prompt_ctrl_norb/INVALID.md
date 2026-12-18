# 无效实验记录：vlm_prompt_ctrl_norb

- 实验命令/条件：`evaluate_p47_vlm_prompt_ctrl.py --conditions P4_MODE_A`，llama-server **未传** `--reasoning-budget 0`（其余 `-ngl 99 -c 1024 --parallel 1 --cache-ram 0` 与正常服务一致）。
- 结果：40 个请求 **40 个失败**（全部 error 级别），P95 延迟 4225.7 ms，未获得合法 JSON。
- 原因（已验证）：不关闭 reasoning 时生成内容耗尽 `max_tokens=160`，输出未闭合/非 JSON，解析失败；当前服务配置必须使用 `--reasoning-budget 0`（正常对照 0 错误）。
- **判定：该实验无效（INVALID）。严格 alert 召回、含 warn 召回、正常误报率、准确率一律为 N/A，禁止写成 0% 或与有效实验混算。**
- 原始失败记录：`evidence/results/phase4_7/20261218_p47_takeover/vlm_prompt_ctrl_norb/vlm_prompt_ctrl.csv`（40 行全为 error），保留不删除。
