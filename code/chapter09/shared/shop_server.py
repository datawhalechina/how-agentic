"""Local interactive serving shop backed by live SAPIEN and learned actions.

The simulator has one owner thread. HTTP handlers only submit commands and
read snapshots, so reset, pause and inference cannot mutate physics together.
Interactive episodes are development runs, never held-out benchmark results.
"""
import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import queue
import threading
import time
from urllib.parse import urlparse

from PIL import Image
import requests
from evaluate_closed_loop import encode
from food_scene import FoodServingScene
from local_policy_client import LocalPolicyClient

INSTRUCTION = 'Place the burger and fries on the tray.'
ACTIVE = {'observing','thinking','moving','checking','paused'}


class Shop:
    def __init__(self, assets, endpoint, output):
        self.assets,self.endpoint,self.output = assets,endpoint.rstrip('/'),Path(output)
        self.output.mkdir(parents=True,exist_ok=True)
        self.lock = threading.Lock()
        self.commands = queue.Queue()
        self.stop = threading.Event()
        self.paused = threading.Event()
        self.frames = {}
        self.status = {'phase':'loading','seed':0,'steps':0,'calls':0,'grade':None,
                       'policy':None,'error':None,'run':None,'instruction':INSTRUCTION}
        self.thread = threading.Thread(target=self.worker,daemon=True,name='physics-owner')
        self.thread.start()

    def update(self, **values):
        with self.lock: self.status.update(values)

    def snapshot(self):
        with self.lock: return dict(self.status)

    def publish(self, env, cameras=False):
        frames = {'observer':env.observer_frame()}
        if cameras:
            _,images = env.observe()
            frames.update(images)
        encoded = {}
        for name,frame in frames.items():
            buffer = io.BytesIO()
            Image.fromarray(frame).save(buffer,'JPEG',quality=88)
            encoded[name] = buffer.getvalue()
        with self.lock: self.frames.update(encoded)
        self.update(steps=env.steps,grade=env.grade(),frame_time=time.time())

    def submit(self, action, seed=None):
        with self.lock:
            phase = self.status['phase']
            if action=='pause':
                if phase not in ACTIVE or phase=='paused': raise ValueError('当前没有可暂停的任务')
                self.paused.set()
            elif action=='resume':
                if not self.paused.is_set(): raise ValueError('当前没有暂停的任务')
                self.paused.clear()
            elif action=='stop':
                if phase not in ACTIVE: raise ValueError('当前没有正在执行的任务')
                self.stop.set()
                self.paused.clear()
            elif action in ('start','reset'):
                if phase in ACTIVE or phase=='loading': raise ValueError('请先结束当前任务')
                if action=='start' and phase!='ready': raise ValueError('请先重新摆放，再开始新任务')
                if action=='reset' and (not isinstance(seed,int) or not 0<=seed<20000):
                    raise ValueError('场景编号应在 0 到 19999 之间')
                self.status['phase']='loading' if action=='reset' else 'observing'
                self.stop.clear()
                self.paused.clear()
                self.commands.put((action,seed))
            else: raise ValueError('未知操作')

    def worker(self):
        session = requests.Session()
        session.trust_env = False
        try:
            env = self.make_scene(0)
        except Exception as exc:
            self.update(phase='error',error=f'仿真启动失败：{exc}')
            return
        while True:
            action,seed = self.commands.get()
            try:
                if action=='reset':
                    # Release the old renderer scene before allocating another one.
                    env = None
                    import gc
                    gc.collect()
                    env = self.make_scene(seed)
                elif action=='start':
                    self.run(env,session)
            except Exception as exc:
                self.update(phase='error',error=str(exc))
                print(f'{type(exc).__name__}: {exc}',flush=True)

    def make_scene(self,seed):
        env = FoodServingScene(self.assets,seed=seed)
        env.add_observer()
        self.update(seed=seed,steps=0,calls=0,grade=None,error=None,run=None,policy=None)
        self.publish(env,cameras=True)
        self.update(phase='ready')
        return env

    def run(self,env,session):
        client = LocalPolicyClient(session, self.endpoint)
        response = session.get(self.endpoint+'/health',timeout=10)
        response.raise_for_status()
        identity = response.json()
        if not identity.get('ready'): raise RuntimeError('本地动作模型尚未就绪')
        run_id = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        folder = self.output/run_id
        folder.mkdir()
        self.update(policy=identity,run=run_id,calls=0,error=None)
        protocol = {'purpose':'interactive development','seed':env.seed,'instruction':INSTRUCTION,
                    'policy':identity,'execute':10,'substeps':15,'max_steps':400,
                    'action_source':'SmolVLA model predictions','scripted_fallback':False}
        (folder/'protocol.json').write_text(json.dumps(protocol,indent=2))
        calls,clipped = 0,0
        error = None
        try:
            while env.steps<400 and not self.stop.is_set():
                self.wait_pause()
                if self.stop.is_set(): break
                self.update(phase='observing')
                state,images = env.observe()
                self.publish(env,cameras=True)
                self.update(phase='thinking')
                response = client.predict({
                    'state':state.tolist(),'images':encode(images),'instruction':INSTRUCTION,
                    'seed':20261128+env.seed*1000+calls})
                response.raise_for_status()
                prediction = response.json()
                if prediction['checkpoint']!=identity['checkpoint']:
                    raise RuntimeError('运行中模型发生变化，请重新摆放后再试')
                calls += 1
                self.update(calls=calls)
                with (folder/'chunks.jsonl').open('a') as f:
                    f.write(json.dumps({'step':env.steps,**prediction})+'\n')
                if len(prediction['actions'])!=50: raise RuntimeError('模型返回的动作不完整')
                for action in prediction['actions'][:min(10,400-env.steps)]:
                    self.wait_pause()
                    if self.stop.is_set(): break
                    self.update(phase='moving')
                    transition = env.step(action)
                    clipped += transition['clipped_channels']
                    with (folder/'trace.jsonl').open('a') as f:
                        f.write(json.dumps(transition)+'\n')
                    self.publish(env,cameras=env.steps%5==0)
                    if transition['dropped'] or transition['completion_confirmed']: break
                if env.grade()['dropped'] or env.grade()['completion_confirmed']: break
            self.update(phase='checking')
            grade, passed = env.settle_and_check()
            self.publish(env,cameras=True)
            phase = 'stopped' if self.stop.is_set() else ('success' if passed else 'incomplete')
        except Exception as exc:
            error = str(exc)
            grade,phase = env.grade(),'error'
        report = {**protocol,'steps':env.steps,'model_calls':calls,'clipped_channels':clipped,
                  'connection_retries':client.connection_retries,
                  'phase':phase,'successful':phase=='success','final_grade':grade,'error':error,
                  'finished_at':datetime.now(timezone.utc).isoformat()}
        (folder/'result.json').write_text(json.dumps(report,indent=2))
        self.update(phase=phase,grade=grade,error=error)

    def wait_pause(self):
        if self.paused.is_set(): self.update(phase='paused')
        while self.paused.is_set() and not self.stop.is_set(): time.sleep(.1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--endpoint',default='http://127.0.0.1:18790')
    p.add_argument('--port',type=int,default=18825)
    args = p.parse_args()
    shop = Shop(args.assets,args.endpoint,args.output)
    static = Path(__file__).with_name('shop_web')

    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def send(self,code,body,kind='application/json; charset=utf-8'):
            if not isinstance(body,bytes): body = json.dumps(body,ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header('Content-Type',kind)
            self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.end_headers()
            try: self.wfile.write(body)
            except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError): pass

        def do_GET(self):
            route = urlparse(self.path).path
            if route=='/api/state': return self.send(200,shop.snapshot())
            if route.startswith('/frame/'):
                with shop.lock: frame = shop.frames.get(route[7:])
                return self.send(200,frame,'image/jpeg') if frame else self.send(503,{'error':'画面加载中'})
            files = {'/':('index.html','text/html; charset=utf-8'),
                     '/app.js':('app.js','text/javascript; charset=utf-8'),
                     '/style.css':('style.css','text/css; charset=utf-8')}
            if route not in files: return self.send(404,{'error':'not found'})
            name,kind = files[route]
            self.send(200,(static/name).read_bytes(),kind)

        def do_POST(self):
            if self.path!='/api/control': return self.send(404,{'error':'not found'})
            origin = self.headers.get('Origin')
            if origin and origin not in {f'http://127.0.0.1:{args.port}',f'http://localhost:{args.port}'}:
                return self.send(403,{'error':'不同来源的页面不能控制本地仿真'})
            try:
                length = int(self.headers.get('Content-Length','0'))
                if not 0<length<4096: raise ValueError('请求格式不正确')
                data = json.loads(self.rfile.read(length))
                shop.submit(data['action'],data.get('seed'))
                self.send(202,shop.snapshot())
            except (ValueError,KeyError,TypeError) as exc: self.send(400,{'error':str(exc)})

    print(f'Robot food shop: http://127.0.0.1:{args.port}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()


if __name__=='__main__': main()
