# Jetson 线上常驻服务部署模板（`live-r3`）

本目录收纳 Jetson Orin Nano Super 实机上 6 个用户级 `systemd` 服务与启动脚本的脱敏参数化模板（对应实机 `~/.config/systemd/user/ec-*.service` 与 `~/.local/share/eventcamera/live-r3/`，不含任何用户口令、私钥或私网凭证；实机脚本与本模板在环境变量参数化与排版上略有差异）。

## 服务拓扑

| 服务单元 | 说明 |
|---|---|
| `ec-camera.service` | 启动 Logitech C922 Pro 采集、CUDA 事件处理、TensorRT YOLO11n 检测、目标追踪与本地 VLM 研判（`127.0.0.1:18080` / `18081`） |
| `ec-web@lan.service` | 局域网 HTTPS 监控网关（端口 `18443`，自动签发并按期续期本机自签证书） |
| `ec-web@private.service` | 本机环回网关（`127.0.0.1:18444`），供 Tailscale Serve 与笔记本 SSH 隧道复用 |
| `ec-private.service` | 独立用户态 `tailscaled` 进程，用于私网加密通道 |
| `ec-serve.service` | 等待 `ec-private.service` 就绪后，将 `127.0.0.1:18444` 通过 `tailscale serve --https=443` 暴露给受信任设备 |
| `ec-health.service` | 看门狗与日志轮转：监控 `18080/api/stats` 帧率、`ec-web@lan` 监听与证书有效期 |

## 启动参数行为说明

`start-camera.sh` 当前默认使用以下参数：
* `--no-evidence`：关闭 NVMe 抓拍与视频片段落盘（仍保留内存/运行态告警 JSONL），保护存储并避免意外录制私人画面。
* `--no-tune`：启动时不自动改写 C922 V4L2 曝光/对焦参数（如需调优请单独执行 `bash scripts/tune_c922.sh /dev/video0`）。
* 音频事件分类：实机虽已安装 `yamnet.tflite`，但当前默认启动命令**未开启** `--audio-events`，按需启用。

## 部署步骤（在 Jetson 上执行）

1. **编译二进制与准备代码**：在仓库根目录执行 `make -j2` 编译 `build/event_sim`，并将源码（`src/`、`netcam/`、`scripts/`、`config/`、`tools/`、`build/event_sim`）部署到 `~/.local/share/eventcamera/live-r3/`，将 `models` 软链到 `~/EventCamera/models`。
2. **安装启动与看门狗脚本**：复制本目录下 `start-camera.sh`、`start-web.sh`、`serve.sh`、`check.py` 到 `~/.local/share/eventcamera/live-r3/`，按需通过环境变量 `LAN_IFACE`（默认 `wlP1p1s0`）和 `LAN_PREFIX`（默认 `192.168.1.`）适配网卡。
3. **初始化账号数据库**（权限 `0600`）：
   ```bash
   mkdir -p ~/.config/eventcamera && chmod 700 ~/.config/eventcamera
   python3 netcam/manage_users.py --config ~/.config/eventcamera/users.json add-user --username admin --role admin
   ```
4. **准备私网通道（如需远程访问）**：将独立 `tailscale` / `tailscaled` 二进制放入 `~/.local/share/eventcamera/remote/`，并在启动 `ec-private.service` 后通过该专用 socket 完成节点登录授权。
5. **安装并启停 systemd 用户服务**（如需开机自启执行 `loginctl enable-linger $USER`）：
   ```bash
   cp units/*.service ~/.config/systemd/user/
   systemctl --user daemon-reload
   systemctl --user enable --now ec-camera ec-web@lan ec-web@private ec-private ec-serve ec-health
   ```
   停止全部线上服务（释放摄像头、GPU 与端口）：
   ```bash
   systemctl --user stop ec-health ec-serve ec-private ec-web@lan ec-web@private ec-camera
   ```
