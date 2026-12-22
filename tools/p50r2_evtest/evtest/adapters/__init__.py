"""只读适配器：把项目既有证据格式映射到 evtest 的归一化结构。

  p48  Phase 4.8 运行目录（trace.csv / trigger_accounting.jsonl / stats.log …）
  p50  Phase 5.0 网关日志（stream_events / client_sessions / health / auth）
"""

from . import p48, p50

__all__ = ["p48", "p50"]
