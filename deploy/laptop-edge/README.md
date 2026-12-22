# Laptop Edge 转发与公网入口部署

本目录提供笔记本作为边缘代理节点（Laptop Edge）转发 Jetson 监控台服务（USB/Wi-Fi 双上行隧道 + 本地 Web 聚合 + 局域网 HTTPS + Tailscale Funnel 公网 HTTPS）的配置与脚本模板。

## 目录内容

| 文件 | 说明 |
|---|---|
| `server.py` | 本机 `127.0.0.1:19440` 反向代理与多上行（USB / Wi-Fi）故障切换 |
| `lan.py` | 局域网 HTTPS 入口服务（限制内网来源网段） |
| `publish.sh` | 等待专用 `tailscaled` 就绪后通过 Tailscale Funnel 发布 `127.0.0.1:19440` |
| `remote-status.sh` | 检查边缘节点登录状态、Funnel 开关与外网登录入口 URL |
| `requirements.txt` | 边缘代理 Python 依赖（`aiohttp` 等） |
| `usb.env.example` / `wifi.env.example` | 上行 SSH 隧道环境变量模板（实际 `*.env` 已被 `.gitignore` 忽略） |
| `units/` | 5 个 systemd 用户服务模板（`ec-edge-link@`、`ec-edge-web`、`ec-edge-lan`、`ec-edge-net`、`ec-edge-public`） |

## 使用方式

1. 复制 `usb.env.example`、`wifi.env.example` 为 `usb.env`、`wifi.env`，按 `~/.ssh/config` 中的主机别名调整 `TARGET` 与本地转发端口 `PORT`。
2. 将代码与配置部署到 `~/.local/share/eventcamera/site/`，安装依赖：`pip install -r requirements.txt`。
3. 将 `units/*.service` 复制到 `~/.config/systemd/user/` 并执行 `systemctl --user daemon-reload`，按需启用对应服务。
4. 运行 `bash remote-status.sh` 查看外网访问状态。
