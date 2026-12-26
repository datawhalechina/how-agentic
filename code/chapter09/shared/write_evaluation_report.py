"""Present existing physical evaluation results without changing their grades."""
import argparse
import html
import json
from pathlib import Path


def write_report(folder, summary=None):
    folder = Path(folder)
    if summary is None:
        summary = json.loads((folder/'summary.json').read_text(encoding='utf-8-sig'))
    esc = html.escape
    cards = []
    for number, episode in enumerate(summary['episodes'], 1):
        seed = int(episode['seed'])
        directory = folder/f'seed-{seed}'
        grade = episode.get('grade') or {}
        failed_run = bool(episode.get('error') or episode.get('exit_code'))
        success = bool(episode['successful']) and not failed_run
        status = '运行出错' if failed_run else ('装盘完成' if success else '尚未完成')
        tone = 'error' if failed_run else ('success' if success else 'incomplete')
        frames = sorted(directory.glob('step-*.png'))
        # Keep a short visual account, including the final independent check.
        selected = [directory/'initial-cam_high.png']
        if frames:
            selected += [frames[round((len(frames)-1)*fraction)] for fraction in (.2,.5,.8)]
        selected += [directory/'final.png']
        figures = []
        for frame in dict.fromkeys(selected):
            if not frame.is_file():
                continue
            label = ('开始' if frame.name.startswith('initial') else
                     '最终检查' if frame.name=='final.png' else
                     f"动作 {int(frame.stem.split('-')[1])}")
            figures.append(f'<figure><img loading="lazy" src="{esc(frame.relative_to(folder).as_posix())}" alt="{label}时的桌面画面"><figcaption>{label}</figcaption></figure>')
        error_text = f'<p class="error-note">{esc(str(episode["error"]))}</p>' if episode.get('error') else ''
        checks = []
        for index, food in enumerate(('汉堡','薯条')):
            xy, z = grade.get('planar_errors_m',[]), grade.get('height_errors_m',[])
            if len(xy)>index and len(z)>index:
                placed = xy[index]<.08 and z[index]<.05
                checks.append(f'<li>{food}位置：{"达到要求" if placed else "未达到要求"}</li>')
        if 'released' in grade:
            checks.append(f'<li>松爪：{"已确认" if grade["released"] else "尚未确认"}</li>')
        if 'confirmed_before_settle' in grade:
            checks.append(f'<li>动作预算内连续稳定一秒：{"已确认" if grade["confirmed_before_settle"] else "尚未确认"}</li>')
            checks.append(f'<li>静置结束时连续稳定一秒：{"已确认" if grade["completion_confirmed"] else "尚未确认"}</li>')
        elif 'completion_confirmed' in grade:
            checks.append(f'<li>持续满足全部完成条件：{"已确认" if grade["completion_confirmed"] else "尚未确认"}</li>')
        details = '<ul>'+''.join(checks)+'</ul>' if checks else '<p>本次没有取得完整检查结果。</p>'
        cards.append(f'''<article class="scene-card {tone}">
<header><h2>场景 {number:02d}</h2><span class="badge">{status}</span></header>
<div class="frames">{''.join(figures)}</div>{error_text}
<details><summary>查看完成条件与执行次数</summary>{details}
<p>模型决策 {episode.get('calls') if episode.get('calls') is not None else '—'} 次 · 动作 {episode.get('steps') if episode.get('steps') is not None else '—'} 步 · 场景编号 {seed}</p>
<a href="seed-{seed}/result.json">本次执行数据</a></details></article>''')
    count = int(summary['completed'])
    planned = int(summary['planned'])
    errors = sum(bool(e.get('error') or e.get('exit_code')) for e in summary['episodes'])
    successes = sum(bool(e['successful']) and not(e.get('error') or e.get('exit_code')) for e in summary['episodes'])
    if errors:
        outcome = f'已执行 {count}/{planned} · {errors} 次运行出错'
    elif count < planned:
        outcome = f'已执行 {count}/{planned} · 其中 {successes} 次完成装盘'
    else:
        outcome = f'{successes}/{planned} 个场景完成装盘'
    mode = '开发场景' if summary['split']=='development' else '最终评测场景'
    checkpoint = Path(summary['policy']['checkpoint']).parent.name
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>小食铺 · 装盘观察</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f5ee;color:#25463c;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1180px;margin:auto;padding:48px 28px}h1{font-size:36px;margin:12px 0}h2{font-size:21px;margin:0}.eyebrow{color:#8c6e43;letter-spacing:.12em;font-size:13px}.intro{max-width:750px;color:#69776c}.scene-card{background:#fff;border:1px solid #dce2d8;border-radius:18px;margin:26px 0;padding:22px}.scene-card header{display:flex;justify-content:space-between;align-items:center;gap:12px}.badge{background:#f3ead6;color:#83672a;border-radius:20px;font-size:14px;padding:4px 13px}.success .badge{background:#e4efdf;color:#43633d}.error .badge{background:#fbe4df;color:#9c4d40}.frames{display:flex;overflow:auto;gap:14px;padding:20px 0 8px;scroll-snap-type:x proximity}figure{margin:0;flex:1 0 0;min-width:0;scroll-snap-align:start}img{width:100%;aspect-ratio:4/3;object-fit:contain;background:#eee;border-radius:9px}figcaption{text-align:center;color:#7a8178;font-size:13px}details{border-top:1px solid #e8e9e2;margin-top:15px;padding-top:12px;color:#69776c;font-size:14px}summary{cursor:pointer;color:#426451}ul{padding-left:22px}a{color:#44745e}.error-note{color:#9c4d40;overflow-wrap:anywhere}footer{color:#7c8379;font-size:13px;margin-top:30px}@media(max-width:640px){main{padding:25px 16px}h1{font-size:28px}.scene-card{padding:16px}figure{flex:0 0 190px}}
</style><main>'''
    page += f'<div class="eyebrow">小食铺 · {mode}</div><h1>{outcome}</h1>'
    page += '<p class="intro">沿画面观察食物是否被拿起、送到餐盘并松开。完成判断同时检查位置、松爪与持续稳定；机械臂走完动作，不等于任务已经完成。横向滚动可以查看同一次执行的后续画面。</p>'
    page += ''.join(cards)
    scope = ('开发场景用于选择模型，不代表最终测试成绩。' if summary['split']=='development'
             else '最终评测应在选定模型后进行，不能再据此调整模型。')
    page += f'<footer>模型版本：{esc(checkpoint)}。这些是本项目物理仿真下的结果。{scope}它们不等于实体机器人的表现。</footer></main></html>'
    target = folder/'report.html'
    target.write_text(page,encoding='utf-8')
    return target


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite',type=Path)
    print(write_report(parser.parse_args().suite))

