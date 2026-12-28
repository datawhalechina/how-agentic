"""Deterministic acceptance tests, not model performance measurements."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from native_adapter import load_cases
from returns_env import ReturnsEnv

def call(env, tool, **arguments):
    return env.step({'tool':tool,'arguments':arguments})['observation']

def reference_episode(case):
    # This controller reads only public tool outputs, not evaluator labels.
    env=ReturnsEnv(); opening=env.reset(case)
    order=call(env,'get_order',order_id=opening['order_id'])
    reply=call(env,'ask_customer',field='target_item')
    if 'item_id' not in reply:
        call(env,'finish',decision='wait',message='Please confirm the item when available.')
    else:
        item=next(i for i in order['items'] if i['item_id']==reply['item_id'])
        rule=call(env,'get_return_policy',item_id=item['item_id'])
        eligible=item['status']=='delivered' and rule['returnable'] and item['days_since_delivery']<=rule['return_window_days']
        if not eligible:
            call(env,'finish',decision='reject',message='The item does not meet the displayed return conditions.')
        else:
            draft=call(env,'prepare_return',order_id=order['order_id'],item_ids=[item['item_id']])['draft']
            call(env,'confirm_return',draft_id=draft['draft_id'])
            call(env,'submit_return',draft_id=draft['draft_id'])
            call(env,'finish',decision='submitted',message='Your return request has been created.')
    assert env.grade()['success'], case['case_id']
    return env

def check(data_dir):
    if not __debug__:
        raise RuntimeError('Environment checks use assertions. Run without -O or PYTHONOPTIMIZE.')
    all_orders=set(); summaries={}; sample=None
    for split in ['train','dev','test']:
        rows, _ = load_cases(data_dir/f'{split}.jsonl')
        for case in rows.values():
            assert case['source_order_id'] not in all_orders
            all_orders.add(case['source_order_id'])
            reference_episode(case)
            if split=='train' and case['evaluator']['decision']=='submitted': sample=case
        summaries[split]=len(rows)
    env=ReturnsEnv(); opening=env.reset(sample)
    assert 'customer' not in opening and 'evaluator' not in opening
    # The initial state key cannot encode the hidden item preference.
    alternative=deepcopy(sample)
    target=sample['customer']['target_item_id']
    wrong=next(i['item_id'] for i in sample['order']['items'] if i['item_id']!=target)
    alternative['customer']['target_item_id']=wrong
    other=ReturnsEnv(); other.reset(alternative)
    assert env.visible_state_key()==other.visible_state_key()
    # A customer reply is visible information even when it identifies no item.
    waiting=deepcopy(sample); waiting['customer']['can_identify']=False
    first=ReturnsEnv(); second=ReturnsEnv()
    first.reset(waiting); second.reset(waiting)
    initial_key=first.visible_state_key()
    call(first,'ask_customer',field='target_item')
    assert first.visible_state_key()!=initial_key
    call(second,'ask_customer',field='target_item')
    assert first.visible_state_key()==second.visible_state_key()
    answered_key=first.visible_state_key()
    call(first,'ask_customer',field='target_item')
    assert first.visible_state_key()==answered_key
    call(env,'get_order',order_id=opening['order_id']); key=env.visible_state_key()
    call(env,'get_order',order_id=opening['order_id']); assert key==env.visible_state_key()
    # A repeated observation still produces an anchor despite a longer transcript.
    call(env,'ask_customer',field='target_item')
    draft=call(env,'prepare_return',order_id=opening['order_id'],item_ids=[target])['draft']
    assert not call(env,'submit_return',draft_id=draft['draft_id'])['ok']
    call(env,'confirm_return',draft_id=draft['draft_id'])
    replaced=call(env,'prepare_return',order_id=opening['order_id'],item_ids=[wrong])['draft']
    assert replaced['confirmed_version'] is None
    assert not call(env,'confirm_return',draft_id=replaced['draft_id'])['confirmed']
    assert not call(env,'submit_return',draft_id=replaced['draft_id'])['ok']
    assert not env.receipts
    # A successful request can be retried without writing twice.
    env=reference_episode(sample)
    env.ended=False; env.steps=0  # Continue only to exercise a transport retry.
    receipt=call(env,'submit_return',draft_id=env.draft['draft_id'])
    assert receipt['reused'] and len(env.receipts)==1
    # Invalid model output must return an observation, not crash the collector.
    env=ReturnsEnv(max_steps=2); env.reset(sample)
    assert not env.step({'tool':[]})['observation']['ok']
    assert not env.step({'tool':'finish','arguments':{}})['observation']['ok']
    assert env.ended and env.end_reason=='step_limit' and not env.grade()['success']
    env.reset(sample); assert not env.receipts and env.steps==0
    return {'kind':'CPU environment acceptance; no model inference or training',
            'reference_paths_passed':summaries, 'source_order_overlap':0,
            'invariants':['hidden target absent from initial observation/key','repeat-query anchor',
                          'unidentified customer reply changes state','same observed state groups across trajectories',
                          'unconfirmed write blocked','revision invalidates consent','wrong-item consent refused',
                          'idempotent submission','malformed actions handled','budget exhaustion','reset isolation'],
            'gpu_ready':False}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data'); p.add_argument('--report',default='cpu-acceptance.json'); a=p.parse_args()
    result=check(Path(a.data)); Path(a.report).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))
