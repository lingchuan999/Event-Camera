"""evtest —— EventCamera 上线门槛独立验收工具包。

设计约束（来自 START-HERE.md 的 Flash 岗位边界）：
  * 仅使用 Python 标准库；
  * 所有输入都是「参数化文件」或「本机模拟服务」，不接触真实相机、不 SSH、不写仓库；
  * 任何判定都必须能追溯到原始计数、分母和证据位置；
  * 缺日志、未足时、只有网页响应没有新解码帧，一律不得报通过。

模块划分：
  numstat     统计基础（分位数、完整秒分桶），不依赖 numpy
  verdict     判定状态机与「不得 PASS」硬规则
  contract    接口契约加载与字段映射（对齐 MiniMax 的 INTERFACE.md）
  frames      帧时间戳 / 帧率 / 重复旧帧 / 时钟倒退分析
  stream      延迟、卡顿、断流与恢复、可用率分析
  session     目标时长 / 单调时钟跨度 / 退出信号 / 触发终态核验
  multidevice 多端首帧、延迟采样、三端重叠时长
  authz       权限负测（仅对本地模拟服务）
  faults      故障注入编排（仅模拟环境）
  mock_server 契约形状的本地模拟 HTTP 服务
  report      JSON + Markdown 导出
  cli         命令行入口
"""

__version__ = "1.1.0-r1"
__all__ = ["__version__"]
