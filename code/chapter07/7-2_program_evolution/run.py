"""Generate one checker candidate, inspect feedback, validate and use it."""
import copy
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'town'))
from component import run_with_feedback
from lab_core import (digest, execute, main_error, new_task, operation, parser,
                      read, report_path, text_file)
from world import check_plan, checker_cases, mission, sample_plan


def validation_cases():
    """New task values. Inspection here makes them known, not a hidden benchmark."""
    cases = []
    for kind in ('river', 'square', 'library'):
        task = new_task(kind)
        plan = sample_plan(task)
        cases.append((kind+'-valid', plan, task))
        tight = copy.deepcopy(task)
        tight['venue']['power_limit'] = plan['lanterns']*2+plan['speakers']*30-1
        cases.append((kind+'-power', plan, tight))
        missing = dict(plan); del missing['chairs']
        cases.append((kind+'-missing', missing, task))
    return cases


def evaluate(source, cases):
    rows = []
    try:
        actual = run_with_feedback(source, [{'plan': p, 'task': t} for _,p,t in cases])
        error = next((row['error_type'] for row in actual if 'error_type' in row), None)
    except Exception as exc:
        # Syntax errors, timeouts and worker failures leave no usable batch.
        actual = [{'actual': None} for _ in cases]
        error = type(exc).__name__
    for (name, plan, task), result in zip(cases, actual):
        grade = check_plan(plan, task)
        rows.append({'case': name, 'expected': grade['ok'], **result,
                     'feedback': grade['errors'], 'plan': plan, 'task': task})
    valid = [r for r in rows if r['expected']]
    invalid = [r for r in rows if not r['expected']]
    return {'passed': error is None and all(r['expected'] == r['actual'] for r in rows),
            'error_type': error, 'valid_cases': len(valid), 'invalid_cases': len(invalid),
            'false_rejections': sum(r['actual'] is False for r in valid),
            'missed_violations': sum(r['actual'] is True for r in invalid),
            'execution_failures': sum(r['actual'] is None for r in rows), 'cases': rows}


def propose(op, skill='', previous=None):
    material = {'rules': mission(1)['rules'], 'schema_example': mission(1), 'skill': skill}
    if previous:
        source = text_file(previous.parent/'checker.py')
        feedback = read(previous)
        if feedback.get('phase') != 'development':
            raise ValueError('修订只接收开发反馈；验证记录不能冒充开发材料')
        material['previous'] = {'source': source, 'feedback': feedback}
    proposal = op.object('生成纯函数 check(plan, task)，返回 bool，完整检查所提供的规则。'
        '返回 source 与 explanation。只允许一个函数，不导入、不注解、不嵌套、不推导、不递归。'
        '可用 if/for/try/except，字典 get、列表 append，以及 len/min/max/sum/int/bool/str/isinstance/dict/list/type。'
        'plan 字段为 place, guests, start, end, lanterns, chairs, speakers, volume。'
        '数量和时间必须为非负整数，bool 不算整数，缺字段或异常返回 False。'
        '规则来自 task，每次重新读取，不写死本任务答案。若有开发反馈，根据它修订。', material)
    op.save('proposal.json', proposal)
    source = proposal.get('source')
    if not isinstance(source, str):
        raise ValueError('候选缺少 source')
    source = source.strip()
    op.text('checker.py', source)
    print('可修改的源码：'+str(op.draft('checker.py', source)))
    return source


def check(op, source):
    source = source.strip()
    op.text('checker.py', source)
    development = {'phase': 'development', **evaluate(source, checker_cases())}
    op.save('development.json', development)
    if development['passed']:
        validation = {'phase': 'validation', **evaluate(source, validation_cases())}
        op.save('validation.json', validation)
    else:
        validation = {'passed': False, 'not_run': True}
    gate = {'passed': development['passed'] and validation['passed'], 'source_sha256': digest(source),
            'meaning': '这些规则样例上的通过，不代表任意输入正确；继续修订后需另留新任务作最终评价。'}
    op.save('gate.json', gate)
    lines = ['检查结果', '', '| 样例 | 有效方案 | 违规方案 | 误拒绝 | 漏检 | 执行失败 |', '|---|---:|---:|---:|---:|---:|']
    for label, report in [('开发', development), ('验证', validation)]:
        if 'valid_cases' in report:
            lines.append('| '+label+' | '+' | '.join(str(report[k]) for k in ('valid_cases','invalid_cases','false_rejections','missed_violations','execution_failures'))+' |')
    lines += ['', '可以进入实际任务。' if gate['passed'] else '尚不可采用，查看反馈后修订。', gate['meaning']]
    op.text('RESULTS.md', '\n'.join(lines)+'\n')
    return gate


def main():
    p = parser('实验 7-2：候选程序 → 检查反馈 → 修订 → 实际调用')
    sub = p.add_subparsers(dest='command', required=True)
    g = sub.add_parser('generate', help='真实 API 生成一份候选并检查；每次只生成一份')
    g.add_argument('--skill', type=Path)
    g.add_argument('--feedback', type=Path, help='前一候选的 development.json')
    c = sub.add_parser('check', help='检查自己修改的源码，不调用模型')
    c.add_argument('--source', type=Path, required=True)
    u = sub.add_parser('use', help='真实新任务可调用已验证组件，环境独立验收')
    u.add_argument('--gate', type=Path, required=True)
    u.add_argument('--skill', type=Path)
    u.add_argument('--require-check', action='store_true',
                   help='交付入口只接收已由当前组件核对通过的同一份方案')
    args = p.parse_args()
    with operation(args.workspace, 'program-'+args.command) as op:
        if args.command == 'generate':
            source = propose(op, text_file(args.skill) if args.skill else '',
                             report_path(args.workspace, args.feedback) if args.feedback else None)
            gate = check(op, source)
            print('检查：'+('通过' if gate['passed'] else '未通过，开发反馈已保留'))
        elif args.command == 'check':
            print('检查：'+('通过' if check(op, text_file(args.source))['passed'] else '未通过'))
        else:
            path = report_path(args.workspace, args.gate)
            gate = read(path); source = text_file(path.parent/'checker.py')
            if not gate['passed'] or digest(source) != gate['source_sha256']:
                raise ValueError('组件未通过或已被改写，请先重新 check')
            op.save('delivery-policy.json', {'require_checked_plan': args.require_check})
            result = execute(op, new_task('square'), skill=text_file(args.skill) if args.skill else '',
                             component=source, require_check=args.require_check)
            print('实际交付：'+('通过' if result['passed'] else '未通过'))
            print('组件是否核对同一交付方案：'+str(result['observed']['component_checked_delivery']))


if __name__ == '__main__':
    main_error(main)
