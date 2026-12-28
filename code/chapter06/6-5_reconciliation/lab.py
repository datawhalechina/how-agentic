"""Real edits, isolated work copies, independent test receipts and checked merges."""
from concurrent.futures import ThreadPoolExecutor
import difflib
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str((Path(__file__).resolve().parent / '../shared').resolve()))
from tool_runtime import Backend, Trace, save, tool, TEXT
from evaluator import FILES, digest, validate


def test_workspace(work, group='all', holdout=False):
    # No model credentials are inherited by generated-code evaluation.
    env = {k: v for k, v in os.environ.items() if k.upper() in {'SYSTEMROOT', 'WINDIR', 'TEMP', 'TMP', 'PATH'}}
    cmd = [sys.executable, '-I', '-X', 'utf8', str(HERE / 'evaluator.py'), str(work.resolve()), group]
    if holdout:
        cmd.append('--holdout')
    started = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8',
                              cwd=work, env=env, timeout=4)
        if proc.returncode != 0:
            result = {'passed': False, 'process_error': proc.returncode}
        else:
            result = json.loads(proc.stdout)
    except subprocess.TimeoutExpired:
        result = {'passed': False, 'process_error': 'timeout'}
    except (ValueError, OSError):
        result = {'passed': False, 'process_error': 'invalid_evaluator_response'}
    result['elapsed_seconds'] = round(time.perf_counter() - started, 3)
    result['contract_sha'] = digest(HERE / 'CONTRACT.md')
    return result


class Workspace:
    def __init__(self, root, name, allowed, trace, inject_stale=False):
        self.folder = root / 'work' / name
        self.folder.mkdir(parents=True)
        self.name, self.trace, self.allowed = name, trace, set(allowed)
        self.base = {}
        for f in FILES:
            shutil.copy2(HERE / 'fixtures' / f, self.folder / f)
            self.base[f] = digest(self.folder / f)
        self.receipts = {}
        self.read_hashes = set()
        self.inject_stale = inject_stale
        self.injected = False
        self.submitted = None
        self.out = root / 'members' / name
        self.out.mkdir(parents=True)

    def hashes(self):
        return {f: digest(self.folder / f) for f in FILES}

    def read(self, args):
        name = args['path']
        if name == 'CONTRACT.md':
            p = HERE / name
        elif name in FILES:
            p = self.folder / name
        else:
            raise ValueError('path_not_allowed')
        sha = digest(p)
        self.read_hashes.add((name, sha))
        return {'path': name, 'sha256': sha, 'content': p.read_text(encoding='utf-8')}

    def patch(self, args):
        name = args['path']
        if name not in self.allowed:
            raise ValueError('write_not_owned_by_member')
        p = self.folder / name
        if (name, args['base_sha']) not in self.read_hashes:
            raise ValueError('read_the_exact_version_before_editing')
        # A controlled external edit invalidates the first attempted patch.
        if self.inject_stale and not self.injected:
            p.write_text(p.read_text(encoding='utf-8') + '\n# Concurrent maintainer note: retain exact cents.\n', encoding='utf-8')
            self.injected = True
            self.trace.add('external_edit', actor=self.name, path=name, new_sha=digest(p))
        if digest(p) != args['base_sha']:
            self.trace.add('stale_patch_rejected', actor=self.name, path=name)
            raise ValueError('version_conflict: re-read the file and rebase the patch')
        old, new = args['old'], args['new']
        source = p.read_text(encoding='utf-8')
        if not isinstance(old, str) or not old or source.count(old) != 1:
            raise ValueError('old_text_must_match_exactly_once')
        if not isinstance(new, str) or len(new) > 16000:
            raise ValueError('patch_too_large')
        changed = source.replace(old, new, 1)
        if len(changed) > 24000:
            raise ValueError('file_too_large')
        validate(changed)
        p.write_text(changed, encoding='utf-8')
        self.trace.add('patch_applied', actor=self.name, path=name, before=args['base_sha'], after=digest(p))
        return {'updated': name, 'sha256': digest(p)}

    def check(self, args):
        group = args['group']
        if group not in {'all', 'normalizer', 'ledger', 'report', 'integration'}:
            raise ValueError('unknown_test_group')
        receipt = test_workspace(self.folder, group)
        rid = f'{self.name}-{len(self.receipts)+1}'
        self.receipts[rid] = receipt
        save(self.out / f'{rid}.json', receipt)
        self.trace.add('tested', actor=self.name, receipt=rid, passed=receipt['passed'], group=group)
        return {'receipt': rid, **receipt}

    def submit(self, args, required_group):
        receipt = self.receipts.get(args['receipt'])
        if not receipt or not receipt.get('passed'):
            raise ValueError('passing_test_receipt_required')
        if receipt.get('group') not in {required_group, 'all'}:
            raise ValueError('wrong_test_scope')
        if receipt.get('hashes') != self.hashes():
            raise ValueError('stale_test_receipt: rerun tests after editing')
        if receipt.get('contract_sha') != digest(HERE / 'CONTRACT.md') or receipt.get('evaluator_sha') != digest(HERE / 'evaluator.py'):
            raise ValueError('test_basis_changed')
        self.submitted = {'receipt': args['receipt'], 'summary': args['summary'], 'hashes': receipt['hashes']}
        return {'accepted': True}


def merge(sources, target):
    """Check the whole team before writing the first file. Use the bytes we checked."""
    staged = {}
    for source in sources:
        for name in sorted(source.allowed):
            if name in staged or digest(target.folder / name) != source.base[name]:
                raise ValueError('merge_conflict:' + name)
            data = (source.folder / name).read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            if sha != source.submitted['hashes'][name]:
                raise ValueError('stale_test_receipt:' + name)
            staged[name] = (source.name, data, sha)
    for name, (owner, data, sha) in staged.items():
        (target.folder / name).write_bytes(data)
        target.trace.add('merged', source=owner, target=target.name, path=name, sha=sha)


class CodingAgent:
    def __init__(self, workspace, backend, group):
        self.workspace, self.backend, self.group = workspace, backend, group
        self.name = workspace.name
        self.messages = [{'role': 'system', 'content':
            '你是代码修复成员。必须实际使用工具读取约定与代码、修改文件、运行测试并提交。'
            '不要只描述修复。不能修改约定和测试。工具错误是反馈：版本冲突时重新读取，测试失败时修订。'
            '文件只能定义函数，无需 import；运行环境提供 Decimal、InvalidOperation、fullmatch。'
            'patch_file 的 old 必须是文件中原样的一段，推荐小块修改以免输出截断。'
            '只完成允许写入的模块，交付需要当前版本的通过报告。'}]
        backend.agents[self.name] = self

    def run(self):
        w = self.workspace
        self.messages.append({'role': 'user', 'content':
            f'修复订单事件对账。先读 CONTRACT.md。可读取文件：{FILES}；你可修改：{sorted(w.allowed)}。'
            f'你的验收测试组为 {self.group}。先运行该组观察失败，再修复；完成后运行测试并 submit。'
            '优先满足整个约定而不是只满足已展示用例，最终还有边界输入检查。'})
        schemas = [tool('read_file', '读取允许的文件并返回内容哈希。', {'path': TEXT}),
            tool('patch_file', '基于读到的哈希精确替换一段文本；版本不一致时拒绝。',
                 {'path': TEXT, 'base_sha': TEXT, 'old': TEXT, 'new': TEXT}),
            tool('run_tests', '在独立进程运行公开测试，返回可引用的验收凭据。',
                 {'group': {'type': 'string', 'enum': ['normalizer', 'ledger', 'report', 'integration', 'all']}}),
            tool('submit', '提交当前版本的通过凭据与交接摘要。', {'receipt': TEXT, 'summary': TEXT})]
        handlers = {'read_file': w.read, 'patch_file': w.patch, 'run_tests': w.check,
                    'submit': lambda a: w.submit(a, self.group)}
        actions = 0
        for _ in range(18):
            msg = self.backend.reply(self.name, self.messages, schemas)
            self.messages.append(msg)
            calls = msg.get('tool_calls', [])
            if not calls:
                self.messages.append({'role': 'user', 'content': '请实际使用工具，取得当前版本的测试凭据后 submit。'})
            for call in calls:
                actions += 1
                if actions > 50:
                    raise RuntimeError('member_tool_budget_exhausted')
                args = {}
                try:
                    args = json.loads(call['function']['arguments'])
                    if w.submitted:
                        result = {'error': 'already_submitted'}
                    else:
                        result = handlers[call['function']['name']](args)
                except (KeyError, TypeError, ValueError, SyntaxError) as exc:
                    result = {'error': str(exc)}
                w.trace.add('tool', actor=self.name, name=call['function']['name'], arguments=args, result=result)
                self.messages.append({'role': 'tool', 'tool_call_id': call['id'],
                                      'content': json.dumps(result, ensure_ascii=False)})
            if w.submitted:
                return w.submitted
        raise RuntimeError('member_turn_budget_exhausted')


def execute(mode, output, inject_stale=False):
    output.mkdir(parents=True, exist_ok=False)
    sources = [HERE/'lab.py', HERE/'run.py', HERE/'evaluator.py', HERE/'CONTRACT.md',
               (Path(__file__).resolve().parent / '../shared/tool_runtime.py').resolve(), *[HERE/'fixtures'/f for f in FILES]]
    for source in sources:
        target = output/'source'/source.relative_to(HERE.parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    trace = Trace()
    backend = Backend(mode != 'baseline', max_calls=48, max_output_tokens=2200)
    final = Workspace(output, 'final', FILES, trace, inject_stale=inject_stale and mode == 'solo')
    baseline = test_workspace(final.folder, 'all')
    save(output / 'baseline.json', baseline)
    record = {'mode': mode, 'inject_stale': inject_stale, 'baseline': baseline,
              'workflow_completed': False, 'members': {}}
    start = time.perf_counter()
    try:
        if mode == 'solo':
            record['members']['final'] = CodingAgent(final, backend, 'all').run()
        elif mode == 'team':
            normalizer = Workspace(output, 'normalizer', ['normalizer.py'], trace, inject_stale)
            ledger = Workspace(output, 'ledger', ['ledger.py'], trace)
            def work(w):
                try:
                    return CodingAgent(w, backend, w.name).run()
                except Exception as exc:
                    return {'error_type': type(exc).__name__, 'error': str(exc)}
            branches = [normalizer, ledger]
            with ThreadPoolExecutor(max_workers=2) as pool:
                local = list(pool.map(work, branches))
            record['members'] = {w.name: result for w, result in zip(branches, local)}
            for w in branches:
                if not w.submitted or 'error' in record['members'][w.name]:
                    raise RuntimeError('local_member_did_not_submit:' + w.name)
            merge(branches, final)
            # This deliberately records whether local passes imply an integrated pass.
            save(output / 'after_merge.json', test_workspace(final.folder, 'all'))
            agent = CodingAgent(final, backend, 'all')
            agent.messages.append({'role': 'user', 'content': '前置成员交接：' + json.dumps(record['members'], ensure_ascii=False)})
            record['members']['final'] = agent.run()
        record['workflow_completed'] = mode != 'baseline'
    except Exception as exc:
        record.update(error_type=type(exc).__name__, error=str(exc))
    finally:
        acceptance = test_workspace(final.folder, 'all', holdout=True)
        save(output / 'acceptance.json', acceptance)
        record.update(final_passed=acceptance['passed'], final_test_count=acceptance.get('count'),
            public_test_count=baseline.get('count'), model_requests=backend.issued,
            elapsed_seconds=round(time.perf_counter() - start, 3),
            stale_patch_rejections=sum(e['kind'] == 'stale_patch_rejected' for e in trace.events),
            applied_patches=sum(e['kind'] == 'patch_applied' for e in trace.events),
            usage={k: sum(c.get('usage', {}).get(k, 0) for c in backend.calls if isinstance(c.get('usage'), dict))
                   for k in ['prompt_tokens', 'completion_tokens', 'total_tokens']})
        if backend.live:
            record.update(model=backend.model, base_url=backend.base, timeout_seconds=backend.timeout)
        secret = getattr(backend, 'key', None)
        save(output / 'summary.json', record, secret)
        save(output / 'events.json', trace.events, secret)
        save(output / 'calls.json', sorted(backend.calls, key=lambda x: x['id']), secret)
        save(output / 'sessions.json', {n: a.messages for n, a in backend.agents.items()}, secret)
        patch = []
        for name in FILES:
            before = (HERE / 'fixtures' / name).read_text(encoding='utf-8').splitlines(True)
            after = (final.folder / name).read_text(encoding='utf-8').splitlines(True)
            patch.extend(difflib.unified_diff(before, after, fromfile='before/' + name, tofile='after/' + name))
        (output / 'changes.diff').write_text(''.join(patch), encoding='utf-8')
        save(output / 'source_manifest.json', {str(p.relative_to(HERE.parent)): digest(p) for p in sources})
        shutil.copy2(HERE/'CONTRACT.md', output/'CONTRACT.md')
    return record
