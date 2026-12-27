# EventCamera 文档索引

本目录收录 EventCamera 的架构设计、接口规范、算法分析与各阶段验证报告。原始历史报告均保持只读存档，如有勘误或边界声明以对应阶段最新报告为准。

## 一、核心架构与接口
- [系统架构说明](architecture.md)
- [HTTP / 网关 API 参考](api-reference.md)
- [Phase 5.1-A4-R3 运维与操作指南](phase5-1-a4-r3-operator-guide.md)
- [总体技术路线](../ROADMAP.md)
- [模型清单与重建说明](../models/README.md)
- [Jetson 线上常驻服务部署模板](../deploy/jetson-live/README.md)
- [笔记本边缘转发部署说明](../deploy/laptop-edge/README.md)

## 二、Phase 5.1：精度整改、手持目标追踪与音视频联合核验
- [Phase 5.1-A1 报告（时序跌倒、小目标提示、去重与离线音频评测）](phase5-1-a1-report.md)
- [Phase 5.1-A2 报告（6 项审计缺陷修复与测试证据）](phase5-1-a2-report.md)
- [Phase 5.1-A3 报告（告警链验证、正式页时序与 C922 序列处理）](phase5-1-a3-report.md)
- [Phase 5.1-A4 报告（持续手持目标追踪、异步 VLM 复核与页面叠加）](phase5-1-a4-report.md)
- [Phase 5.1-A4-R1 报告（目标过期、隐私 IPC、页面选择与实测 Qwen 复核）](phase5-1-a4-r1-report.md)
- [Phase 5.1-A4-R2 报告（原生细节保留与低质量目标复核门控）](phase5-1-a4-r2-report.md)
- [Phase 5.1-A4-R3 报告（仅目标证据打分、多视图去重与隔离验收）](phase5-1-a4-r3-report.md)
- [v1.1.0 场景先验与 17 关键点多动作识别最终报告](pose-fall-final-report.md)

## 三、Phase 5.0：网络摄像头网关与多端浏览器观看
- [Phase 5.0-R3 报告（完整性修复、真实浏览器播放与 1960s 模拟长测）](phase5-0-r3-report.md) · [脱敏证据索引](phase5-0-r3-evidence-index.json)
- [Phase 5.0-R4 报告（HD/SD/live 分档输出、正式页与 1961s 联合长测）](phase5-0-r4-report.md) · [脱敏证据索引](phase5-0-r4-evidence-index.json)

## 四、Phase 4 – 4.8：告警复核、软件可信度与长时稳定性
- [Phase 4 报告](phase4-report.md) · [进度](phase4-progress.md) · [告警全量复核](phase4-alert-review.md)
- [Phase 4.5 报告](phase4-5-report.md) · [进度](phase4-5-progress.md)
- [Phase 4.6 报告](phase4-6-report.md) · [进度](phase4-6-progress.md)
- [Phase 4.7 报告](phase4-7-report.md) · [进度](phase4-7-progress.md) · [接管收尾](phase4-7-takeover.md)
- [Phase 4.8 阶段性报告](phase4-8-report.md) · [原速调度诊断 (B)](phase4-8-b-pacing.md) · [VLM 输出可靠性 (C)](phase4-8-c-vlm-output.md) · [独立盲测集规范 (D)](phase4-8-dataset-spec.md) · [混合分辨率实验 (E)](phase4-8-e-detection.md) · [WorkBuddy 核对记录](phase4-8-workbuddy.md)

## 五、Phase 2 – 3.5：算法基准、评测可信度与盲测验收
- **Phase 3.5**：[最终验收报告](phase3-5-acceptance.md) · [验收进度](phase3-5-acceptance-progress.md) · [可信度修复结论](phase3-5-conclusion.md) · [收官总结](phase3-5-final.md) · [路线图](phase3-5-roadmap.md) · [进度](phase3-5-progress.md) · [遗留项](phase3-5-remaining.md)
- **Phase 3**：[综合结论](phase3-conclusion.md) · [路线图](phase3-roadmap.md) · [评测方法论](evaluation-methodology.md) · [误差分析](detection-error-analysis.md) · [模型对照 M1–M6](model-comparison.md) · [640 vs 960 对照](model-960-comparison.md) · [追踪分析](tracking-analysis.md) · [标准库交叉核对](metric-cross-validation.md) · [多 ROI 小目标](roi-small-object.md) · [数据集扩充](dataset-expansion.md) · [实机采集方案](real-camera-validation.md) · [2h 稳定性](stability-2h.md) · [帧完整性](frame-integrity.md)
- **Phase 2 & 1**：[Phase 2 总结](phase2-conclusion.md) · [Phase 2 性能报告](phase2-performance-report.md) · [Phase 2 路线图](phase2-roadmap.md) · [Phase 1 性能报告](performance-report.md) · [基准计划](benchmark-plan.md) · [验证说明](validation.md)

## 六、专题模块分析
- **事件与 CUDA**：[事件分析](event-analysis.md) · [BAF 一致性](baf-consistency.md) · [CUDA 优化](cuda-optimization.md) · [自适应调度](adaptive-scheduling.md) · [通用优化记录](optimization.md)
- **检测与追踪**：[YOLO 分析](yolo-analysis.md) · [追踪优化](tracking-optimization.md) · [数据集验证](dataset-validation.md)
- **语义研判（VLM）**：[VLM 评测 v1](vlm-evaluation.md) · [VLM 评测 v2（见 Phase 3.5 勘误）](vlm-evaluation-v2.md) · [真实视频盲测](vlm-real-blind-test.md)
