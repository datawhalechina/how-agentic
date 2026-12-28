"""Adapter for the pinned verl-agent environment-manager contract.

The upstream collector, probability calculation, masks and GiGPO objective are
unchanged. Environment payloads carry IDs only; answers stay on the host.
"""
import hashlib
import json
import os
import time
from pathlib import Path
from returns_env import ReturnsEnv


def load_cases(path):
    """Use the same ordered cases and file bytes for CPU checks and rollouts."""
    payload = path.read_bytes()
    cases = {}
    id_type = None
    for number, line in enumerate(payload.splitlines(), 1):
        row = json.loads(line)
        key = row.get('case_id') if isinstance(row, dict) else None
        # The native Parquet export infers a single string or int64 column.
        is_int64 = type(key) is int and -(2**63) <= key < 2**63
        if not is_int64 and not (isinstance(key, str) and key.strip()):
            raise ValueError(f'{path.name}:{number}: missing or invalid case_id')
        if id_type is not None and type(key) is not id_type:
            raise ValueError(f'{path.name}:{number}: mixed case_id types')
        id_type = type(key)
        if key in cases:
            raise ValueError(f'{path.name}:{number}: duplicate case_id {key!r}')
        cases[key] = row
    if not cases:
        raise ValueError(f'{path.name}: empty split')
    return cases, hashlib.sha256(payload).hexdigest()


class ReturnsBatch:
    def __init__(self, data_root, split, group_n, max_steps=12):
        if split not in ('train','dev','test'): raise ValueError('Unknown split')
        self.path=Path(data_root)/f'{split}.jsonl'
        self.cases, self.fingerprint = load_cases(self.path)
        self.split,self.group_n,self.max_steps=split,group_n,max_steps
        self.envs=[]; self.histories=[]; self.case_ids=[]
        self.batch_number=0
        self.trace_root=Path(os.environ['RETURNS_TRACE_DIR']) if os.environ.get('RETURNS_TRACE_DIR') else None

    def record(self,event):
        # Host-side observations for checking behavior, never added to the prompt.
        if self.trace_root is None: return
        self.trace_root.mkdir(parents=True,exist_ok=True)
        with (self.trace_root/f'{self.split}-{os.getpid()}.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps({'time':time.time(),'split':self.split,'batch':self.batch_number,**event},ensure_ascii=False)+'\n')

    def reset(self, kwargs):
        if any(not e.ended for e in self.envs): raise RuntimeError('Active episodes must finish before reset')
        specs=list(kwargs)
        if not specs or len(specs)%self.group_n: raise ValueError('Invalid group size')
        for i,item in enumerate(specs):
            if set(item)!= {'case_id','split','fingerprint'} or item['split']!=self.split or item['fingerprint']!=self.fingerprint:
                raise ValueError('Wrong data identity or nonpublic fields')
            if item!=specs[(i//self.group_n)*self.group_n]: raise ValueError('A trajectory group mixes cases')
        self.envs=[]; self.histories=[]; self.case_ids=[]
        self.batch_number+=1
        for item in specs:
            env=ReturnsEnv(self.max_steps)
            opening=env.reset(self.cases[item['case_id']])
            self.envs.append(env); self.case_ids.append(item['case_id'])
            self.histories.append([{'role':'user','content':opening}])
            self.record({'event':'reset','slot':len(self.envs)-1,'case_id':item['case_id'],'observation':opening})
        return self.observations(),[self.info(i) for i in range(len(self.envs))]

    def info(self,i):
        env=self.envs[i]
        return {'data_source':'returns_v1','case_id':self.case_ids[i],
                'won':env.grade()['success'] if env.ended else False,
                'end_reason':env.end_reason}

    def observations(self):
        return {'text':['Read the conversation and output exactly one JSON object with tool and arguments.\n'+json.dumps(h,ensure_ascii=False) for h in self.histories],
                'image':None, 'anchor':[e.visible_state_key() for e in self.envs]}

    def step(self,text_actions):
        if len(text_actions)!=len(self.envs): raise ValueError('One response per slot required')
        rewards=[]; dones=[]; infos=[]
        for i,(env,text) in enumerate(zip(self.envs,text_actions)):
            if env.ended:
                rewards.append(0.0); dones.append(True); infos.append({**self.info(i),'is_action_valid':True,'already_done':True,'tool_calling':False})
                continue
            try: action=json.loads(text)
            except (ValueError,TypeError): action={}
            result=env.step(action)
            self.record({'event':'step','slot':i,'case_id':self.case_ids[i],'step':env.steps,
                         'response':text,'result':result,'grade':env.grade() if env.ended else None})
            self.histories[i].extend([{'role':'assistant','content':text}, {'role':'tool','content':result['observation']}])
            rewards.append(float(env.grade()['success']) if env.ended else 0.0)
            dones.append(env.ended)
            infos.append({**self.info(i),'is_action_valid':bool(result['observation']['ok']),
                          'tool_calling':isinstance(action,dict) and action.get('tool')!='finish'})
        return self.observations(),rewards,dones,infos

    def success_evaluator(self,**kwargs):
        if any(not e.ended for e in self.envs): raise RuntimeError('Collector stopped before environment termination')
        return {'success_rate':[float(e.grade()['success']) for e in self.envs]}

    def close(self):
        for env in self.envs:
            if not env.ended: env.ended,env.end_reason=True,'manager_closed'


def make_envs(config):
    import numpy as np
    from agent_system.environments.base import EnvironmentManagerBase
    if config.env.env_name!='returns_v1': raise ValueError('Wrong environment')
    if config.actor_rollout_ref.rollout.n!=1: raise ValueError('Grouping is owned by env.rollout.n')
    class Manager(EnvironmentManagerBase):
        def __init__(self,core): self.core=core; self.envs=core
        def reset(self,kwargs): return self.core.reset(kwargs)
        def step(self,actions):
            obs,r,d,i=self.core.step(actions)
            return obs,np.asarray(r,dtype=np.float32),np.asarray(d,dtype=bool),i
        def success_evaluator(self,**kwargs):
            return {k:np.asarray(v,dtype=np.float32) for k,v in self.core.success_evaluator(**kwargs).items()}
        def close(self): self.core.close()
    evaluation_split=config.env.returns.get('evaluation_split','dev')
    if evaluation_split=='test' and not config.trainer.get('val_only',False):
        raise ValueError('Test tasks cannot be used while training')
    return tuple(Manager(ReturnsBatch(config.env.returns.data_root,s,n,config.env.max_steps))
                 for s,n in [('train',config.env.rollout.n),(evaluation_split,1)])


def install():
    from dataset_compat import install as repair_dataset_classifier
    repair_dataset_classifier()
    from sampling_compat import install as repair_sampling_mode
    repair_sampling_mode()
    import agent_system.environments as package
    import agent_system.environments.env_manager as manager
    package.make_envs=make_envs
    manager.make_envs=make_envs
    from returns_monitor import install as install_monitor
    install_monitor()


def export_rows(data_root, output):
    import pyarrow as pa
    import pyarrow.parquet as pq
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    result={}
    for split in ['train','dev']:
        core=ReturnsBatch(data_root,split,1)
        rows=[{'data_source':'returns_v1','ability':'returns_processing',
               'prompt':[{'role':'user','content':c['opening']}],
               'env_kwargs':{'case_id':cid,'split':split,'fingerprint':core.fingerprint},
               'extra_info':{'case_id':cid,'split':split,'need_tools_kwargs':False}}
              for cid,c in core.cases.items()]
        path=output/f'{split}.parquet'
        if path.exists():
            if pq.read_table(path).to_pylist()!=rows: raise RuntimeError('Existing native dataset differs')
        else: pq.write_table(pa.Table.from_pylist(rows),path)
        assert pq.read_table(path).to_pylist()==rows
        result[split]={'rows':len(rows),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    (output/'manifest.json').write_text(json.dumps(result,indent=2))
    return result
