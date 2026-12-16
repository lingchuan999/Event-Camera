# EventCamera 公开数据验证与 Jetson 实机验收计划

基线提交 `01af842`。本次交付为计划和术语整理。下文 D1–D4 为建议实施顺序，公开数据和 C922 的数值待测。

## 已有证据和文件清单

[历史验收](validation.md)和[原始汇总](soak-30m.json)记录了 Jetson Orin Nano Super 上 640×400 合成输入的 30 分钟运行。88,072 帧 / 1,802.71 秒约为 48.86 FPS。检测函数耗时均值 10.33 ms，P95 为 13.78 ms。593 次触发完成 593 次，全部为 normal。完成率只衡量请求处理，无法据此评价告警准确率。短测的 0.17 / 0.30 MEv/s 约为 57%，只可粗估该次背景活动过滤通过率。

| 阶段 | 文件和调用 | 要核对的量 |
|---|---|---|
| 模型构建 | `scripts/build_trt_engine.sh` 在缺少 `models/yolov8n.onnx` 时下载，再用 trtexec 生成 `models/yolov8n_fp16.engine` | 两个模型文件，运行 YOLO 只需引擎。记录字节数、SHA-256、TensorRT 版本和构建参数 |
| 视觉模块 | `src/event_sim.cpp` 调度，`src/trt_detector.h` 声明，`src/trt_detector.cpp` 实现。另由 `src/tracker.h` 关联轨迹，`src/trigger_gate.h` 决定是否触发 | 每次 detect 处理一张彩色帧，进程内 enqueueV3，无 YOLO HTTP 请求。核对引擎实际输入输出维度，常见输入 1×3×640×640，输出 1×84×8400 或转置 |
| 语义研判模块 | 正常导出一次触发生成一张四格 JPEG 并更新一个 `pending_trigger.json`。后者是共享槽位，可能被覆盖。`src/vlm_worker.py` 向默认本机 `POST http://127.0.0.1:8081/v1/chat/completions` 发送 Base64 JPEG 和文字 | 按运行编号和 trigger_id 关联写入、覆盖、领取、POST、超时、解析失败和成功。返回 target、action、description、level。报告实际 POST 次数和每分钟请求数 |
| 存证模块 | `alerts.jsonl` 及 `snapshots/*.jpg`，alert 另请求 `.mjpg`、`.csv`、`.events` 三件套 | 逐条检查写入、录像覆盖时长和缺帧，不按文件数推算推理次数 |

## D1 · 固定输入与基线

1. 在 Jetson 项目目录运行以下现有命令。记录电源模式、温度、软件版本和模型校验值。缺引擎时先按 README 构建。

```bash
cd ~/EventCamera
wc -c models/yolov8n.onnx models/yolov8n_fp16.engine
sha256sum models/yolov8n.onnx models/yolov8n_fp16.engine
make -j2 && make test && python3 tests/integration.py
```

2. 在笔记本下载 [MOT17](https://motchallenge.net/data/MOT17/) 完整包，解压到仓库外的 ~/datasets/MOT17。使用 train 下 02、04 的 FRCNN 目录各一次，共 600 + 1050 帧，覆盖广场和夜间街道。读取 seqinfo.ini、img1 和 gt/gt.txt，不读取预计算检测框。只用 02 调试，冻结参数后在 04 验收，分开报告。这是公开训练集上的本地评估。使用前核对原始素材条款，不上传图像。
3. 补充 [KITTI Tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php) 左彩色图与训练标签，取 training/image_02/0000 和 0001 及对应 label_02 文本，检查移动相机下车辆、行人及全局运动抑制。按[官方许可](https://www.cvlibs.net/datasets/kitti/)署名 Geiger 等，限非商业用途，衍生材料遵守相同许可。两套数据均由 RGB 模拟事件，不能验证原生事件传感器时序。
4. 生成 manifest，含文件校验值、序列、帧号、原尺寸、时间戳、标注数。检查连续性。另生成相同帧重复 300 次、全屏亮度突变、局部移动方块三组可控输入，分别检查静止误触发、全局抑制和运动漏触发。

## D2 · 实现逐帧回放与计数

以下文件和命令属于待开发接口。新增 scripts/prepare_eval.py、scripts/evaluate.py、scripts/report_eval.py，在 src/event_sim.cpp 增加顺序读图和逐帧 CSV，事件模块在 src/event_cuda.cu 与 CPU 路径同时增加不应期前计数。时间戳取自源帧序号和源帧率，耗时使用单调时钟。每条序列重置历史、追踪器和冷却状态。首帧只初始化，单列统计。

| 指标 | 计算与验收 |
|---|---|
| 事件通过率 | A 为超过亮度阈值的候选像素数，B 为通过不应期的 raw_events，C 为 filtered_events。报告 ΣB/ΣA、ΣC/ΣB 和总通过率 ΣC/ΣA。逐帧检查 A≥B≥C，分母为零记 N/A |
| 帧级门控 | 活跃度为 C/图像像素数。分别统计达到 0.4% 调度阈值、达到默认 2% 触发阈值、最终触发的帧数及占有效帧比例。调度阈值实际取 min(0.4%, 配置阈值)，静止时每 10 帧巡检 |
| YOLO 调用 | 分列运动推理、巡检推理、缓存、关闭与失败。实际调用次数/有效帧数为调用率，次数/墙钟秒为推理 FPS。缓存帧不重复计时。单列 detect 全函数耗时和引擎执行耗时 |
| 画面性能 | 分别记录源 FPS、成功采集 FPS、主循环 FPS、预览接收 FPS、丢帧数和队列覆盖数。总帧数/墙钟秒算平均，每秒采样算 P5，延迟报 P50/P95。分开统计采集到检测、触发到研判完成 |
| 目标质量 | 按帧将框映射回原图，以 IoU≥0.5 一对一匹配，报告精确率、召回率和漏检数。MOT17 仅评有效行人，处理忽略区域，KITTI 单列 Car、Pedestrian，排除 DontCare。新推理帧评检测，全帧含缓存评实际输出。无异常标签时不评危险告警准确率 |

## D3 · 同输入做三组对照

A 每帧检测，B 事件调度检测，C 在 B 上开启本地语义研判和存证。固定检测置信度、分辨率、模型和电源模式。每组独立预热 100 帧后重置状态，重复三次，保留每次结果和中位数。按原速回放测请求和准确率，无限速回放测 A/B 吞吐。禁止用现有 --benchmark 代替正常调度，它强制逐帧检测并跳过触发导出。

待实现后的运行示例，数据和脚本需在同一台 Jetson 上可读。

```bash
python3 scripts/prepare_eval.py --mot-root ~/datasets/MOT17/train --kitti-root ~/datasets/KITTI/training --out logs/eval/manifest.json
python3 scripts/evaluate.py --manifest logs/eval/manifest.json --modes A,B,C --pace source --repeat 3 --out logs/eval/realtime
python3 scripts/evaluate.py --manifest logs/eval/manifest.json --modes A,B --pace unlimited --repeat 3 --out logs/eval/throughput
python3 scripts/report_eval.py --root logs/eval --out docs/benchmark-results.md
```

## D4 · 实机复核和发布

在 Jetson 执行现有命令 `python3 scripts/run_jetson.py c922`，核实实际协商的 1280×720 MJPG 帧率。静止、人员走动、多人交叉各录制指标 10 分钟。以真实采集计数核对 60 FPS 请求值。30 FPS 素材无法验证 60 FPS 采集能力。

建议验收线为 C922 主循环均值 ≥30 FPS、检测函数 P95 ≤20 ms、研判端到端 P95 ≤3 秒。B 相对 A 在保留序列上的全帧召回率下降不超过 2 个百分点，同时报告节省调用比例。无请求时研判延迟标记未验证。事件通过率随场景变化，不设置统一目标。任何失败保留序列和帧号，调整参数后另开实验，保留原记录。

每阶段提交代码、测试和脱敏汇总到 GitHub 专用分支。发布前核对 git diff、模型哈希、运行提交号和表格分母，排除原始数据、模型、抓拍、录像及设备私有信息。README 链接最终报告，复核远端提交后再合并。
