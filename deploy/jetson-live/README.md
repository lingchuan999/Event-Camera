# Jetson 线上常驻服务部署模板（`live-r3`）

本目录收纳 Jetson Orin Nano Super 实机上 6 个用户级 `systemd` 服务与启动脚本的脱敏模板（与实机 `~/.config/systemd/user/ec-*.service` 及 `~/.local/share/eventcamera/live-r3/` 对应，不含任何用户口令、私钥或私网凭证）。

## 服务拓扑

| 服务单元 | 说明 |
|---|---|
| `ec-camera.service` | 启动 Logitech C922 Pro 采集、CUDA 事件处理、TensorRT YOLO11n 检测、目标追踪与本地 VLM 研判（`127.0.0.1:18080` / `18081`） |
| `ec-web@lan.service` | 局域网 HTTPS 监控网关（端口 `18443`，自动签发并按期续期本机自签证书） |
| `ec-web@private.service` | 本机环回网关（`127.0.0.1:18444`），供 Tailscale Serve 与笔记本 SSH 隧道复用 |
| `ec-private.service` | 独立用户态 `tailscaled` 进程，用于私网加密通道 |
| `ec-serve.service` | 等待 `ec-private.service` 就绪后，将 `127.0.0.1:18444` 通过 `tailscale serve --https=443` 暴露给受信任设备 |
| `ec-health.service` | 看门狗与日志轮转：监控 `18080/api/stats` 帧率、`ec-web@lan` 监听与证书有效期 |

## 部署步骤（在 Jetson 上执行）

1. 将仓库代码部署到 `~/.local/share/eventcamera/live-r3/`，并将 `models` 软链到 `~/EventCamera/models`。
2. 复制本目录下的 `start-camera.sh`、`start-web.sh`、`serve.sh`、`check.py` 到 `~/.local/share/eventcamera/live-r3/`，按需通过环境变量 `LAN_IFACE`（默认 `wlP1p1s0`）和 `LAN_PREFIX`（默认 `192.168.1.`）适配局域网网卡。
3. 使用 `python3 netcam/manage_users.py` 在 `~/.config/eventcamera/users.json`（权限 `0600`）创建管理员与观看账号。
4. 将 `units/*.service` 复制到 `~/.config/systemd/user/` 并执行：

```bash
systemctl --user daemon-reload
systemctl --user enable --now ec-camera ec-web@lan ec-web@private ec-private ec-serve ec-health
```

停止所有线上服务（释放摄像头、GPU 与端口）：

```bash
systemctl --user stop ec-health ec-serve ec-private ec-web@lan ec-web@private ec-camera
```
