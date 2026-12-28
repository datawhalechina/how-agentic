"""Run a small generated pure checker with AST restrictions and process timeout.

This is a limited language for a local book example, NOT a general Python sandbox.
"""
import ast
import json
from pathlib import Path
import subprocess
import sys

ALLOWED = (ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign,
           ast.AugAssign, ast.If, ast.For, ast.Expr, ast.Name, ast.Load, ast.Store,
           ast.Constant, ast.List, ast.Tuple, ast.Dict, ast.Subscript, ast.Call,
           ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Add, ast.Sub,
           ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.And, ast.Or, ast.Not, ast.USub,
           ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
           ast.Is, ast.IsNot, ast.Attribute, ast.Try, ast.ExceptHandler, ast.Pass)
BUILTINS = {'len', 'min', 'max', 'sum', 'int', 'bool', 'str', 'isinstance', 'dict', 'list', 'type'}


def validate_source(source):
    if not isinstance(source, str) or len(source) > 12000:
        raise ValueError('组件源码长度不符')
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef) or tree.body[0].name != 'check':
        raise ValueError('只允许一个 check(plan, task) 函数')
    fn = tree.body[0]
    if [arg.arg for arg in fn.args.args] != ['plan', 'task'] or fn.decorator_list or fn.args.defaults or fn.args.kwonlyargs or fn.args.vararg or fn.args.kwarg:
        raise ValueError('函数签名必须为 check(plan, task)')
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED):
            raise ValueError('不允许的语法: '+type(node).__name__)
        if isinstance(node, ast.FunctionDef) and node is not fn:
            raise ValueError('不能嵌套函数')
        if isinstance(node, ast.Name) and node.id.startswith('_'):
            raise ValueError('不允许私有名称')
        if isinstance(node, ast.Attribute) and node.attr not in ('get', 'append'):
            raise ValueError('只允许字典 get 和列表 append')
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id not in BUILTINS:
                raise ValueError('不允许的函数调用')
            if not isinstance(node.func, (ast.Name, ast.Attribute)):
                raise ValueError('不允许间接调用')
    return tree


def run_with_feedback(source, cases):
    """Keep per-case failures separate, under one worker and one batch timeout."""
    validate_source(source)
    process = subprocess.run([sys.executable, '-I', '-X', 'utf8', str(Path(__file__).resolve()), '--worker'],
                             input=json.dumps({'source': source, 'cases': cases}), text=True,
                             encoding='utf8', capture_output=True, timeout=4)
    if process.returncode != 0:
        raise ValueError('组件执行失败（检查字段、类型与返回值）')
    result = json.loads(process.stdout)
    if not isinstance(result, list) or len(result) != len(cases):
        raise ValueError('组件执行结果不完整')
    for row in result:
        if isinstance(row, dict):
            if row.keys() == {'actual'} and type(row['actual']) is bool:
                continue
            if (row.keys() == {'actual', 'error_type'} and row['actual'] is None
                    and isinstance(row['error_type'], str) and row['error_type']):
                continue
        raise ValueError('组件执行结果格式不符')
    return result


def run_many(source, cases):
    """Live component calls and town grading still require all boolean results."""
    values = [row['actual'] for row in run_with_feedback(source, cases)]
    if any(type(value) is not bool for value in values):
        raise ValueError('组件执行失败（检查字段、类型与返回值）')
    return values


def _check_case(check, case):
    try:
        value = check(case['plan'], case['task'])
        if type(value) is not bool:
            raise TypeError('组件必须返回 bool')
        return {'actual': value}
    except Exception as error:
        return {'actual': None, 'error_type': type(error).__name__}


def grade(source):
    from world import check_plan, checker_cases
    cases = checker_cases()
    values = run_many(source, [{'plan': p, 'task': t} for _, p, t in cases])
    rows = [{'case': name, 'expected': check_plan(plan, task)['ok'], 'actual': actual}
            for (name, plan, task), actual in zip(cases, values)]
    return {'ok': all(x['expected'] == x['actual'] for x in rows), 'cases': rows,
            'scope': '固定任务与边界样例；不代表任意 Python 程序或任意场景已安全、正确'}


if __name__ == '__main__':
    # -I avoids importing the host's current working directory in the child.
    data = json.load(sys.stdin)
    tree = validate_source(data['source'])
    import builtins
    permitted = {key: getattr(builtins, key) for key in BUILTINS}
    permitted.update(KeyError=KeyError, TypeError=TypeError, ValueError=ValueError, Exception=Exception)
    ns = {'__builtins__': permitted}
    exec(compile(tree, '<generated-checker>', 'exec'), ns)
    print(json.dumps([_check_case(ns['check'], case) for case in data['cases']]))
