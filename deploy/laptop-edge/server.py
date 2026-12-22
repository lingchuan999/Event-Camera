"""Private-origin viewer site. Public TLS is terminated locally by Funnel."""
import asyncio, json, time, re
from collections import deque
from pathlib import Path
from aiohttp import web, ClientSession, ClientTimeout, ClientError, ClientConnectorError, DummyCookieJar

ROOT = Path(__file__).resolve().parent
GET = {'/api/v1/'+k for k in ['status','alerts','object_tracks','object_events','stream/sd','stream/live','stream/raw']}
POST = {'/api/v1/'+k for k in ['auth/login','auth/logout','auth/register','object_select']}
PUBLIC = {'/login.html','/register.html'}
SAFE = {'Cache-Control':'no-store','Referrer-Policy':'no-referrer','X-Frame-Options':'DENY',
        'X-Content-Type-Options':'nosniff','Content-Security-Policy':"default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'"}
attempts=deque()
async def init(app):
    global client
    client=ClientSession(cookie_jar=DummyCookieJar(), auto_decompress=False,
                         timeout=ClientTimeout(total=None,connect=4,sock_read=12))
    yield
    await client.close()

async def frames(content):
    """Read complete parts from the trusted Jetson relay, regardless of TCP splits."""
    while True:
        marker = await content.readline()
        if not marker:
            return
        if marker != b'--frame\r\n':
            raise ValueError("invalid boundary")
        header = await content.readuntil(b'\r\n\r\n')
        length = re.search(br'(?im)^content-length: *(\d+)\r?$', header)
        if not length or not 0 < int(length[1]) <= 8 * 1024 * 1024:
            raise ValueError("invalid frame size")
        body = await content.readexactly(int(length[1])+2)
        if not body.endswith(b'\r\n'):
            raise ValueError("invalid trailer")
        yield marker + header + body


async def relay_public(content, out, tier):
    # Keep only the newest complete JPEG while a mobile connection is slow.
    target_fps, bytes_per_sec = {'sd':(12,115000), 'raw':(8,195000),
                                'live':(10,150000)}[tier]
    latest = asyncio.Queue(maxsize=1)
    async def produce():
        try:
            async for frame in frames(content):
                if latest.full():
                    latest.get_nowait()
                latest.put_nowait(frame)
        finally:
            if latest.full():
                latest.get_nowait()
            latest.put_nowait(None)
    task = asyncio.create_task(produce())
    try:
        while True:
            frame = await latest.get()
            if frame is None:
                await task
                return
            start = time.monotonic()
            await asyncio.wait_for(out.write(frame), timeout=5)
            budget = max(1/target_fps, len(frame)/bytes_per_sec)
            await asyncio.sleep(min(1.0, budget) - (time.monotonic()-start))
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def handle(r):
    path=r.path
    if r.method=='GET' and path in PUBLIC:
        return web.Response(body=(ROOT/'web'/path[1:]).read_bytes(),content_type='text/html',charset='utf-8',headers=SAFE)
    page=path in ('/','/index.html')
    js=path=='/static/player.js'
    post=r.method=='POST'
    if not (post and path in POST or r.method=='GET' and (path in GET or page or js)):
        raise web.HTTPNotFound()
    data=None
    hdr={'User-Agent':r.headers.get('User-Agent','')[:300], 'Accept-Encoding':'identity'}
    if post:
        if r.headers.get('Sec-Fetch-Site','same-origin')!='same-origin':
            raise web.HTTPForbidden()
        origin=r.headers.get('Origin')
        if origin and origin!='https://'+r.host:
            raise web.HTTPForbidden()
        if not path.endswith('/logout') and r.content_type!='application/json':
            raise web.HTTPUnsupportedMediaType()
        if path.endswith(('/login','/register')):
            now=time.monotonic()
            while attempts and now-attempts[0]>60: attempts.popleft()
            if len(attempts)>=20:
                return web.json_response({'message':'尝试过多，请一分钟后再试。'},status=429)
            attempts.append(now)
        data=await r.read()
        hdr['Content-Type']='application/json'
    token=r.cookies.get('ec_session','')
    if re.fullmatch(r'[A-Za-z0-9_-]{16,256}', token):
        hdr['Cookie']='ec_session='+token
    elif path not in ('/api/v1/auth/login','/api/v1/auth/register'):
        if page: raise web.HTTPSeeOther('/login.html')
        raise web.HTTPUnauthorized()
    stream=path.startswith('/api/v1/stream/')
    if stream: hdr['Accept']='application/octet-stream'
    endpoint='/api/v1/status' if page or js else path
    for port in (19441,19442):
        try:
            async with client.request(r.method, f'http://127.0.0.1:{port}'+endpoint, data=data,headers=hdr,allow_redirects=False) as resp:
                if page and resp.status==401: raise web.HTTPSeeOther('/login.html')
                if (page or js) and resp.status==200:
                    await resp.read()
                    return web.Response(body=(ROOT/'web'/('watch.html' if page else 'player.js')).read_bytes(),
                        content_type='text/html' if page else 'application/javascript',charset='utf-8',headers=SAFE)
                headers=SAFE.copy()
                for k in ('Content-Type','Set-Cookie','X-Connection-Id','X-Gateway-Clock-Id','X-Run-Id'):
                    if k in resp.headers: headers[k]=resp.headers[k]
                if stream and resp.status==200:
                    out=web.StreamResponse(headers=headers)
                    await out.prepare(r)
                    try:
                        if r.transport.get_extra_info('sockname')[1] == 19440:
                            await relay_public(resp.content, out, path.rsplit('/',1)[1])
                        else:
                            async for chunk in resp.content.iter_any():
                                await asyncio.wait_for(out.write(chunk),timeout=8)
                    except (ClientError,TimeoutError,ConnectionError,ValueError,asyncio.IncompleteReadError):
                        out.force_close()
                    return out
                body=await resp.read()
                if path.endswith('/login') and resp.status==200:
                    body=b'{"authenticated":true}'
                return web.Response(status=resp.status,body=body,headers=headers)
        except (ClientError,TimeoutError,ConnectionError) as exc:
            if post and not isinstance(exc,ClientConnectorError):
                break
    return web.json_response({'message':'摄像头正在重连，请稍后重试。'},status=503,headers=SAFE)

app=web.Application(client_max_size=8192)
app.cleanup_ctx.append(init)
app.router.add_route('*','/{tail:.*}', handle)
if __name__=='__main__':
    web.run_app(app,host='127.0.0.1',port=19440,access_log=None,handler_cancellation=True,shutdown_timeout=3)
