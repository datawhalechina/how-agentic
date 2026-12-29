"""Two storyboard members, shared review, and at most one targeted revision."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'shared'))
from chat import Session, save

HERE = Path(__file__).resolve().parent
FIRST_CUT = HERE.parent/'film_studio/examples/gudang/locked-plan-v1.json'


def original_cut():
    plan = json.loads(FIRST_CUT.read_text(encoding='utf8'))
    return {shot['id']: shot['action'] for shot in plan['shots'] if shot['id'] in ('s02', 's03')}


def show_cut(plan):
    shots = {shot['id']: shot for shot in plan['shots']}
    for label, value in [('前组 · 第二镜的动作', shots['s02']['action']),
                         ('前组 · 第二镜收在哪里', shots['s02']['end_state']),
                         ('前组 · 怎样切出', shots['s02']['transition']),
                         ('后组 · 第三镜从哪里接', shots['s03']['start_state']),
                         ('后组 · 接下来发生什么', shots['s03']['action'])]:
        print(f'{label}：{value}', file=sys.stderr)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def check_shots(value, expected):
    shots = value.get('shots')
    if not isinstance(shots, list) or [s.get('id') for s in shots] != expected:
        raise ValueError('Return exactly the assigned shots, in order')
    for shot in shots:
        for field in ('action', 'start_state', 'end_state', 'transition'):
            if not isinstance(shot.get(field), str) or not shot[field].strip():
                raise ValueError('Each shot requires '+field)
    return shots


def check_review(value, ids):
    if type(value.get('approved')) is not bool or not isinstance(value.get('issues'), list):
        raise ValueError('Review requires approved and issues')
    for issue in value['issues']:
        if issue.get('shot_id') not in ids or not all(isinstance(issue.get(k), str) and issue[k].strip()
                for k in ('problem', 'suggestion')):
            raise ValueError('Issues must identify an existing shot, problem and suggestion')
    if value['approved'] != (len(value['issues']) == 0):
        raise ValueError('Approval and issue list disagree')
    return value


def workflow(brief, ask, emit):
    ids = [s['id'] for s in brief['shots']]
    if ids != ['s01','s02','s03','s04']:
        raise ValueError('This exercise uses four shots: s01..s04')
    def draw(indices):
        assigned = ids[indices[0]:indices[1]]
        result = ask('分镜'+str(indices[0]+1),
            '根据共同故事细化指派镜头，返回 shots。每项包含 id, action, start_state, end_state, transition。'
            '保留故事顺序和结尾；transition说明与下一镜的连接或允许省略的动作。只交付指派范围。'
            '若有 cut_note，这是两组共同收到的剪辑约定。previous_cut 是待改的早期分镜。',
            {'shared_story': brief, 'assigned': assigned})
        return check_shots(result, assigned)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(draw, block) for block in [(0,2),(2,4)]]
        plan = {'shots': [s for future in futures for s in future.result()]}
    emit('plan-v1.json', plan)
    def review(candidate):
        value = check_review(ask('统一审阅',
            '检查整份分镜是否遵守共同故事，重点检查跨成员接点、道具和揭晓时机。'
            '只审文字，不能宣称看过视频。返回 approved:boolean, issues:[{shot_id,problem,suggestion}]。'
            '若有 cut_note，具体核对第二镜的动作与结束状态、第三镜的开场能否兑现约定。'
            '若已经符合要求，直接通过；不要为了产生反馈而编造问题。',
            {'brief': brief, 'plan': candidate}), ids)
        return {**value, 'plan_sha256': fingerprint(candidate)}
    first = review(plan)
    emit('review-v1.json', first)
    if first['approved']:
        return {'status':'text_review_passed','revision_performed':False,'final':plan}
    targets = [sid for sid in ids if any(x['shot_id']==sid for x in first['issues'])]
    patch = ask('局部修订',
        '依据审阅修订。只返回 requested 中的镜头，按其顺序提供完整字段；不要改写其他镜头。',
        {'brief':brief, 'plan':plan, 'review':first, 'requested':targets})
    revised = {s['id']:s for s in check_shots(patch, targets)}
    final = {'shots':[revised.get(s['id'],s) for s in plan['shots']]}
    emit('plan-v2.json', final)
    last = review(final)
    emit('review-v2.json', last)
    return {'status':'text_review_passed' if last['approved'] else 'needs_revision',
            'revision_performed':True,'changed_shots':targets,'final':final}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--brief',type=Path,default=HERE/'brief.json')
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--cut-note', metavar='TEXT', help='给前后两组同一句剪辑约定，一起修改咕铛早期的第二、三镜交界')
    args=parser.parse_args()
    brief=json.loads(args.brief.read_text(encoding='utf8'))
    if args.brief.resolve() == HERE/'brief.json' or args.cut_note is not None:
        brief['previous_cut'] = original_cut()
    if args.cut_note is not None:
        if not args.cut_note.strip():
            parser.error('--cut-note 需要填写想让两组共同遵守的剪辑约定')
        brief['cut_note'] = args.cut_note.strip()
    if not args.run:
        print(json.dumps({'mode':'preview','brief':brief,'text_request_cap':5,
                          'media_requests':0},ensure_ascii=False,indent=2));return
    out=args.output or HERE/'runs'/uuid4().hex[:10]
    session=Session(out,5)
    save(out/'brief.json',brief)
    try:
        result=workflow(brief,session.call,lambda name,value:save(out/name,value))
    except Exception as error:
        save(out/'summary.json',{'status':'failed','error_type':type(error).__name__,**session.usage()})
        raise SystemExit('Experiment stopped; partial artifacts and call records retained.') from None
    save(out/'summary.json',{**result,**session.usage(),
          'boundary':'Text storyboard only; requires human review and later inspection of real footage.'})
    show_cut(result['final'])
    print(json.dumps({'output':str(out),'status':result['status'],**session.usage()},ensure_ascii=False))


if __name__=='__main__':main()
