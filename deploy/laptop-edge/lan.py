"""Laptop LAN TLS site, serving the same allowlist as the remote endpoint."""
import json,ssl,subprocess,os,ipaddress,asyncio
from server import app,web,Path

def lan_ip():
    data=json.loads(subprocess.check_output(['ip','-4','-j','addr','show','dev','wlp8s0']))
    addr=data[0]['addr_info'][0]['local']
    if ipaddress.ip_address(addr) not in ipaddress.ip_network('192.168.1.0/24'):
        raise RuntimeError('Outside home subnet')
    return addr

async def monitor(app):
    while True:
        await asyncio.sleep(15)
        try:
            if lan_ip()!=ip: break
        except Exception: break
    os._exit(1)
async def start(app):
    app['ip_task']=asyncio.create_task(monitor(app))
ip=lan_ip()
cert=Path.home()/'.config/eventcamera/laptop.pem'
key=cert.with_suffix('.key')
if not cert.exists() or not key.exists() or 'does match' not in subprocess.check_output(['openssl','x509','-noout','-in',cert,'-checkip',ip],text=True) or subprocess.call(['openssl','x509','-in',cert,'-noout','-checkend','604800']):
    subprocess.run(['openssl','req','-x509','-newkey','ec','-pkeyopt','ec_paramgen_curve:prime256v1','-nodes','-keyout',key,'-out',cert,'-days','365','-subj','/CN=EventCamera-Laptop','-addext','subjectAltName=IP:'+ip],check=True)
ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
ctx.load_cert_chain(cert,key)
app.on_startup.append(start)
web.run_app(app,host=ip,port=19443,ssl_context=ctx,access_log=None,handler_cancellation=True,shutdown_timeout=3)
