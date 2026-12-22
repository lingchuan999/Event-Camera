# Laptop Edge 转发与公网入口部署

本目录提供笔记本作为边缘代理节点（Laptop Edge）转发 Jetson 监控台服务（USB / Wi-Fi 双上行 SSH 隧道 + 本地 Web 聚合 + 局域网 HTTPS + Tailscale Funnel 公网 HTTPS）的配置与脚本模板。

## 目录内容

| 文件 | 说明 |
|---|---|
| `server.py` | 本机 `127.0.0.1:19440` 反向代理与多上行（USB / Wi-Fi）故障切换 |
| `lan.py` | 局域网 HTTPS 入口服务（绑定前校验本机网卡处于预期内网网段，非逐客户端来源 IP 过滤） |
| `publish.sh` | 等待专用 `tailscaled` 就绪后通过 Tailscale Funnel 发布 `127.0.0.1:19440` |
| `remote-status.sh` | 检查边缘节点登录状态、Funnel 开关与外网登录入口 URL |
| `requirements.txt` | 边缘代理 Python 依赖（`aiohttp` 等） |
| `usb.env.example` / `wifi.env.example` | 上行 SSH 隧道环境变量模板（实际 `*.env` 已被 `.gitignore` 忽略，建议权限设为 `0600`） |
| `units/` | 5 个 systemd 用户服务模板（`ec-edge-link@`、`ec-edge-web`、`ec-edge-lan`、`ec-edge-net`、`ec-edge-public`） |

## 完整部署步骤（在笔记本上执行）

1. **SSH 双上行前置**：在 `~/.ssh/config` 配置 `jetson`（USB `192.168.55.1`）与 `jetson-wifi` 免密登录并确认主机密钥已写入 `~/.ssh/known_hosts`。
2. **准备站点目录与依赖**：
   ```bash
   mkdir -p ~/.local/share/eventcamera/site/web ~/.local/share/eventcamera/site/lib ~/.local/share/eventcamera/edge
   cp server.py lan.py publish.sh remote-status.sh ~/.local/share/eventcamera/site/
   cp ../../netcam/web/{login.html,register.html,watch.html,player.js} ~/.local/share/eventcamera/site/web/
   pip install --target ~/.local/share/eventcamera/site/lib -r requirements.txt
   ```
3. **配置上行环境变量**（权限 `0600`）：
   ```bash
   cp usb.env.example ~/.local/share/eventcamera/site/usb.env
   cp wifi.env.example ~/.local/share/eventcamera/site/wifi.env
   chmod 600 ~/.local/share/eventcamera/site/{usb,wifi}.env
   ```
4. **安装并启用用户服务**（如需开机驻留执行 `loginctl enable-linger $USER`）：
   ```bash
   cp units/*.service ~/.config/systemd/user/
   systemctl --user daemon-reload
   systemctl --user enable --now ec-edge-link@usb ec-edge-link@wifi ec-edge-web ec-edge-lan ec-edge-net ec-edge-public
   ```
5. **完成 Tailscale Funnel 授权与状态核查**：运行 `bash remote-status.sh`，按提示在浏览器授权节点并确认外网登录地址。
