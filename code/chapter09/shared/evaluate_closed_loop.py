"""Evaluate learned actions in the native physics scene; never substitute a replay."""
import argparse
import base64
import io
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
import requests
from food_scene import FoodServingScene
from local_policy_client import LocalPolicyClient


def encode(images):
    result = {}
    for name,frame in images.items():
        buffer = io.BytesIO()
        Image.fromarray(frame).save(buffer,format='PNG')
        result[name] = base64.b64encode(buffer.getvalue()).decode()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--endpoint',default='http://127.0.0.1:18790')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--steps',type=int,default=400)
    p.add_argument('--execute',type=int,default=10)
    p.add_argument('--substeps',type=int,default=15)
    p.add_argument('--instruction',default='Place the burger and fries on the tray.')
    p.add_argument('--purpose',choices=['integration','development','heldout'],default='integration')
    args = p.parse_args()
    if not 1<=args.execute<=50: raise ValueError('execute must be between 1 and 50')
    out = Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'trace.jsonl').exists(): raise RuntimeError('Evaluation directory already used')
    session = requests.Session()
    session.trust_env = False
    client = LocalPolicyClient(session, args.endpoint)
    identity = session.get(args.endpoint+'/health',timeout=10).json()
    if not identity.get('ready'): raise RuntimeError('Policy is unavailable')
    env = FoodServingScene(args.assets,seed=args.seed,raytracing=True)
    environment = {'source_hashes':{name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                        for name in ['food_scene.py','scene_builder.py','evaluate_closed_loop.py','local_policy_client.py']},
                   'objects':{name:{'model_id':info['model_id'],'initial_position':info['initial_position']}
                              for name,info in env.details.items()},'physics_timestep':1/250}
    start = time.perf_counter()
    requests_count,clipped = 0,0
    failure = None
    images = None
    try:
        while env.steps<args.steps:
            state,images = env.observe()
            if requests_count==0:
                for name,frame in images.items(): Image.fromarray(frame).save(out/f'initial-{name}.png')
            response = client.predict({
                'state':state.tolist(),'images':encode(images),'instruction':args.instruction,
                'seed':20261128+args.seed*1000+requests_count})
            response.raise_for_status()
            prediction = response.json()
            if prediction['checkpoint']!=identity['checkpoint']:
                raise RuntimeError('Policy identity changed during an episode')
            requests_count += 1
            actions = prediction['actions']
            if len(actions)!=50: raise ValueError('Incomplete action chunk')
            with (out/'chunks.jsonl').open('a') as f:
                f.write(json.dumps({'call':requests_count,'step':env.steps,**prediction})+'\n')
            for action in actions[:min(args.execute,args.steps-env.steps)]:
                transition = env.step(action,args.substeps)
                clipped += transition['clipped_channels']
                with (out/'trace.jsonl').open('a') as f: f.write(json.dumps(transition)+'\n')
                if transition['dropped'] or transition['completion_confirmed']: break
            _,images = env.observe()
            Image.fromarray(images['cam_high']).save(out/f'step-{env.steps:04d}.png')
            print(json.dumps({'step':env.steps,'calls':requests_count,'grade':env.grade()}),flush=True)
            if transition['dropped'] or transition['completion_confirmed']: break
    except Exception as error:
        failure = f'{type(error).__name__}: {error}'
    final, passed = env.settle_and_check()
    _,images = env.observe()
    Image.fromarray(images['cam_high']).save(out/'final.png')
    report = {'protocol':vars(args),'policy':identity,'environment':environment,'steps':env.steps,'model_calls':requests_count,
              'connection_retries':client.connection_retries,
              'seconds':time.perf_counter()-start,'clipped_channels':clipped,'final_grade':final,
              'successful':failure is None and passed,'error':failure,
              'action_source':'SmolVLA model predictions','scripted_fallback':False,
              'official_robotwin_benchmark':False}
    (out/'result.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    if failure: raise RuntimeError(failure)


if __name__ == '__main__': main()
