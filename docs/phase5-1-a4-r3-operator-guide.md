# Phase 5.1-A4-R3 隔离实机验收：操作提示与自动脚本

本文件是实机验收的操作手册，不是验收结果。当前所有需要用户同意摄像头采集的项目均为 **BLOCKED**；本仓库不包含任何私人画面、原图、原始录音、模型权重或设备地址。所有采集脚本默认拒绝真实采集，必须显式传入同意参数。隔离版本在 Jetson 上位于 `/tmp/ec_r3_build`，与正式部署 `~/EventCamera` 分离；不推送 GitHub、不替换常驻服务、不改网络配置。

## 0. 需要用户同意的事项

在用户明确同意前，不打开 C922、不启动音频采集、不打开正式页面、不录制私人场景。需要同意的操作：

1. 15 秒 C922 双声道有效信号检查：用户可在麦克风前讲话/敲击，使左右声道均有有效信号。
2. 120 秒声画联合采集：只记录统计数字，不保存图像/音频。
3. 摄像头前的物品展示序列：U 盘晃动 → 停住 → 转动露接口 → 短遮挡 → 拿走 → 换手机；全程不手动点选页面。
4. 6 类补充场景：无框、错误手机提示、断流、反光、空手、物理拔插（拔插需单独约定）。
5. 独立盲测：U 盘与手机各 ≥30 段（按物理物品与拍摄批次隔离），每段 5–10 秒。
6. 第二台电脑登录/解码/高清/恢复、真手机登录与蜂窝恢复：人工配合项。

## 1. 隔离版本核对（无采集，可先执行）

在 Jetson 上执行，逐文件哈希必须全 PASS 才能开始实机验收：

```bash
ssh jetson-wifi
cd /tmp/ec_r3_build
python3 tools/phase5_1_a4_r3_verify_hashes.py \
  --root /tmp/ec_r3_build \
  --manifest results/phase5_1_a4_r3/version_manifest.json
```

只读设备检查（不打开流）：

```bash
python3 tools/phase5_1_a4_r3_audio_signal_check.py --dry-run \
  --out /tmp/ec_r3_audio_dryrun.json
python3 tools/phase5_1_a4_r3_av_joint_check.py --dry-run \
  --out /tmp/ec_r3_av_dryrun.json
```

## 2. 隔离启动（同意后）

不触碰正式部署；仅复用只读模型/引擎文件：

```bash
cd /tmp/ec_r3_build
test -e models || ln -s /home/jetson/EventCamera/models models
ss -ltn | grep -E ':(18080|18081|18090|18443) ' && echo 'PORT BUSY - STOP' || echo 'PORTS FREE'
python3 scripts/run_jetson.py c922 --no-tune --no-evidence \
  --port 18080 --model-port 18081 --tcp-port 18090 \
  --object-tracking \
  --object-config tools/phase5_1_a4_r3_object_config.json \
  --vlm-ctx 4096
```

说明：

* 默认正式 `--vlm-ctx 1024` 保留不变。R3 实测 3×480 原生拼图需要 1200–1384 prompt tokens；1024 上下文下 llama-server 直接 HTTP 400（不是静默截断），4096 下 `truncated=0` 且正常解析。因此隔离实机验收显式使用 `--vlm-ctx 4096`；该差异必须在报告中单列，不能掩盖。
* `--no-evidence` 只关闭 NVMe 快照/片段落盘，仍保留告警 JSONL；候选走内存 abstract UNIX socket，不落盘。
* 如要检查正式页 `netcam/web/watch.html`，可另起隔离网关（不替换正式服务），并使用临时用户文件（权限 0600，口令只在会话内使用、不入库）：

```bash
python3 - <<'PY'
import json, os, pathlib
from netcam.auth import hash_password
p = pathlib.Path('/tmp/ec_r3_users.json')
p.write_text(json.dumps({'users': [{
    'username': 'r3viewer', 'role': 'viewer',
    'password': hash_password('REPLACE_WITH_ONE_TIME_PASSWORD')}]}))
os.chmod(p, 0o600)
PY
python3 netcam/gateway.py --host 127.0.0.1 --port 18443 \
  --backend-host 127.0.0.1 --backend-port 18080 \
  --users /tmp/ec_r3_users.json --log-dir /tmp/ec_r3_gateway_logs
```

本机可经 `ssh -L 18443:127.0.0.1:18443 jetson-wifi` 打开 `http://127.0.0.1:18443/`，核对页面命名与浏览器播报。会话结束删除临时用户文件与转发。

## 3. 15 秒双声道信号检查（需同意）

用户在 C922 前持续讲话或敲击，使左右声道都有信号：

```bash
python3 tools/phase5_1_a4_r3_audio_signal_check.py --consent-capture \
  --out results/phase5_1_a4_r3/device/c922_audio_15s.json
```

记录：采样率、每声道 RMS/线性能量/峰值 dBFS、削波计数与比例、直流偏置、每秒 RMS、丢帧数与 ALSA overrun。输出 JSON 不含原始 PCM，原始音频只在内存中分析后丢弃。判定见脚本顶部 `THRESHOLDS`；静音或单声道无效会明确 FAIL，不伪装成通过。声音分类另行验收，不用本检查冒充。

## 4. 120 秒声画联合（需同意）

```bash
python3 tools/phase5_1_a4_r3_av_joint_check.py --consent-capture \
  --out results/phase5_1_a4_r3/device/c922_av_joint_120s.json
```

记录：有效帧率、每秒帧数、帧间隔 p95/最大、长间隔与估计丢帧、音频块缺口与 ALSA overrun、音画时间戳偏差、进程 RSS 与系统可用内存。图像与音频均不落盘。物理拔插不在本脚本中执行；未发生实际断流时 `stream_drop_recovery.status=BLOCKED`，须另行约定拔插时间再记录恢复耗时。

## 5. 自动模式物品全链路（需同意，不手动点选）

启动隔离运行后，用户依次展示：

| 阶段 | 操作 | 预期观察 |
| --- | --- | --- |
| U 盘出现 | 手持 U 盘距镜头 30–50 cm | 出现候选与 track_id、显示原框尺寸 |
| 晃动 | 缓慢晃动 2–3 秒 | 追踪保持，未确定/待复核，无无效请求 |
| 停住 | 稳定展示 2–3 秒 | 获得清晰不同视角，自动复核并命名 U 盘 |
| 转动露接口 | 转 20–90° 露出接口 | 保持同一 ID，不误判手机 |
| 短遮挡 | 手或纸遮挡 1 秒 | 不误撤销旧确认，不产生确定错误标签 |
| 拿走 | 移出画面 3 秒 | 2 秒内撤销旧确认/回到未确定 |
| 换手机 | 换真手机展示 3–5 秒 | 正确命名手机，页面与播报一致 |

采集期间只让脚本轮询页面 API，不点击/拖拽页面：

```bash
python3 tools/phase5_1_a4_r3_object_acceptance.py snapshot --api-base http://127.0.0.1:18080
python3 tools/phase5_1_a4_r3_object_acceptance.py record --consent-record \
  --api-base http://127.0.0.1:18080 --seconds 60 --poll-ms 200 \
  --phase guided_auto_flow --out results/phase5_1_a4_r3/device/guided_auto_flow.json
```

输出包含：候选是否出现、track_id/generation、原框尺寸、选帧与请求统计、确认标签、通知事件、页面展示阶段、首个失败阶段。核对顺序：候选 → 追踪 → 证据选帧 → 真实 VLM HTTP 请求 → 解析 → 发布 → 通知 → 页面。发现第一个失败阶段后先修实现再盲测，不用公开图代替实机。

补充负例（各自单独 record 并注明 `--phase`）：无框、错误手机提示、断流、反光、空手。断流若需真实 USB 拔插，必须单独约定时间；否则写 BLOCKED。

## 6. 独立盲测（需同意）

每个片段独立、对象移出画面且旧确认消失后再开始下一段；同一物理物品/批次只用于同一类，U 盘与手机不得共享 `batch_id` 或 `physical_object_id`。盲测期间操作者不看页面/终端输出，脚本用 `--quiet` 不回显预测：

```bash
python3 tools/phase5_1_a4_r3_object_acceptance.py blind --consent-record --quiet \
  --api-base http://127.0.0.1:18080 --seconds 8 --poll-ms 100 \
  --segment-id usb_b01_s01 --object-class usb --ground-truth U盘 \
  --physical-object-id usb_a --batch-id batch_usb_a --clear \
  --out-dir results/phase5_1_a4_r3/device/blind
```

手机片段把 `--object-class phone --ground-truth 手机 --physical-object-id phone_a --batch-id batch_phone_a`。每组至少 30 段。统计门槛沿用 R2 冻结值，不重新拟合：

* 清晰 U 盘召回 ≥80%，U 盘误判手机 ≤5%，手机召回 ≥85%；
* 可见框 IoU≥0.5 占比 ≥85%（需要逐段真值框标注，缺标注则该门 BLOCKED，不伪造）；
* 稳定展示至页面正确命名 P95 ≤5 s（脚本以 100 ms 页面 API 轮询作为代理，页面 DOM 延迟需人工复核）；
* 消失后 2 秒内撤销旧确认、10 秒内同物同结论重复通知 0；
* 报告未命名数、错绑、换 ID、请求数与分母。

完成 30+30 后评分：

```bash
python3 tools/phase5_1_a4_r3_object_acceptance.py evaluate \
  --results results/phase5_1_a4_r3/device/blind/blind_results.jsonl \
  --out-dir results/phase5_1_a4_r3/device/blind
```

`evaluate` 复用 `tools/phase5_1_a4_eval.py` 的冻结门槛与计分函数；任何单项无样本（例如缺真值框）都会使整体状态为 BLOCKED，而不是跳过该项报 PASS。

## 7. 收尾

```bash
# 结束隔离进程（Ctrl-C 或只向本会话进程发 TERM，不使用通配 pkill）
ss -ltn | grep -E ':(18080|18081|18090|18443) ' || echo 'ALL_ISOLATED_PORTS_FREE'
rm -f /tmp/ec_r3_users.json /tmp/ec_r3_audio_dryrun.json /tmp/ec_r3_av_dryrun.json
```

## 8. 人工配合项（脚本无法替代）

* 第二台电脑：隔离账号登录、页面解码、高清流、网络恢复后重连；结果写入报告，未执行写 BLOCKED。
* 真手机：蜂窝网络登录与恢复；未执行写 BLOCKED。
* 跌倒风险：历史离线 16/30、误报 9/40 未达标，继续单列 BLOCKED，不作安全保证。

## 9. 隐私与证据边界

所有输出 JSON 只保留聚合统计与必要计数；不提交画面、原图、原始 PCM/录音、凭据、模型权重或设备地址。公开图仅用于合成筛选压力测试，不计入冻结门槛，也不替代 C922 实机。
