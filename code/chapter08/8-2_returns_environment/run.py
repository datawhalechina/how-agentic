"""逐步操作训练使用的真实退货环境，不调用模型。"""
import argparse
import json
from pathlib import Path
import sys

CHAPTER = Path(__file__).resolve().parents[1]
STUDY = CHAPTER / 'shared/training/study-20261129'
sys.path.insert(0, str(STUDY / 'returns-v3'))
sys.path.insert(0, str(STUDY.parent))
from native_adapter import load_cases
from resource_data import dataset_root
from returns_env import ReturnsEnv
from verify_environment import check, reference_episode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify', action='store_true', help='检查全部数据上的环境约束，不测量模型能力')
    p.add_argument('--interactive', action='store_true', help='自己输入工具动作')
    p.add_argument('--case', type=int, default=0, help='训练集案例索引')
    p.add_argument('--output', type=Path, default=CHAPTER / 'results/my-environment.json')
    a = p.parse_args()
    data = dataset_root() / 'returns-v3'
    if a.output.exists():
        p.error('输出文件已存在，请用 --output 选择新文件。')
    if a.verify:
        report = check(data)
    else:
        cases, _ = load_cases(data / 'train.jsonl')
        if not 0 <= a.case < len(cases):
            p.error('案例索引超出训练集范围。')
        case = list(cases.values())[a.case]
        env = ReturnsEnv()
        initial = env.reset(case)
        print(json.dumps(initial, ensure_ascii=False, indent=2))
        if a.interactive:
            print('输入工具 JSON，例如 {"tool":"ask_customer","arguments":{"field":"target_item"}}；输入 q 退出。')
            while not env.ended:
                try:
                    raw = input('动作 > ')
                    if raw.strip() == 'q':
                        break
                    action = json.loads(raw)
                except json.JSONDecodeError:
                    print('请输入合法 JSON。')
                    continue
                except EOFError:
                    break
                print(json.dumps(env.step(action), ensure_ascii=False, indent=2))
        else:
            # A fixed controller illustrates the interface, not a trained policy result.
            env = reference_episode(case)
        report = {'mode': 'manual' if a.interactive else 'reference_controller',
                  'case_id': case['case_id'], 'initial_observation': initial,
                  'events': env.events, 'grade': env.grade(), 'model_called': False}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print('结果文件：', a.output)


if __name__ == '__main__':
    main()
