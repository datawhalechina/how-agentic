"""实验与 Feya 使用同一数据库和 TemporalMemory，不按问题重建历史。"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

FEYA=Path(__file__).resolve().parents[1]/'feya'
sys.path.insert(0,str(FEYA))
from store import Store, uid
from engine import Engine, ModelError, Provider


def write_event(store, event):
    return store.temporal.record(event)


def seed(store):
    examples=[('general','global','2026-06-01','2026-06-01','set','20','一般每天读书二十分钟。'),
              ('initial','读书计划','2026-06-05','2026-06-05','set','10','这项读书计划从六月五日起每天十分钟。'),
              ('new','读书计划','2026-06-18','2026-06-16','set','25','六月十八日起每天改成二十五分钟。'),
              ('late','读书计划','2026-06-10','2026-06-19','set','12','补充：六月十日起曾改成每天十二分钟。'),
              ('release','读书计划','2026-06-25','2026-06-24','release','','六月二十五日起撤销专属安排，恢复一般偏好。')]
    for ident,scope,start,received,op,value,text in examples:
        write_event(store,dict(id=ident,key='daily_reading_minutes',scope=scope,valid_from=start,
            received_on=received,operation=op,value=value,quote=text,source_text=text))
    store.new_session('和 Feya 查询读书安排','读书计划')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('init','write','query','answer','serve'))
    p.add_argument('--data-dir',type=Path,default=Path('results/my-feya'))
    p.add_argument('--event',type=Path)
    p.add_argument('--compare-order', action='store_true', help='在 query 中比较同一事项按收到日期或生效日期选择的事件')
    p.add_argument('--key',default='daily_reading_minutes')
    p.add_argument('--scope',default='读书计划')
    p.add_argument('--effective-at',default='2026-06-20')
    p.add_argument('--known-at',default='2026-06-20')
    p.add_argument('--question',default='这项安排每天读书多少分钟？请说明依据。')
    p.add_argument('--port',type=int,default=8766)
    args=p.parse_args()
    folder=args.data_dir.resolve()
    if args.command=='init':
        if folder.exists(): p.error('请选择新目录，不覆盖已有助手')
        folder.mkdir(parents=True)
        seed(Store(folder/'feya.sqlite'))
        print('已写入五条构造来源。后续命令继续使用同一数据库：'+str(folder))
        return
    if not (folder/'feya.sqlite').is_file():p.error('请先 init 或指定已有实验数据目录')
    if args.command=='serve':
        subprocess.run([sys.executable,str(FEYA/'app.py'),'--data-dir',str(folder),'--port',str(args.port)],check=True)
        return
    store=Store(folder/'feya.sqlite')
    if args.command=='write':
        if not args.event:p.error('write 需要 --event JSON文件')
        print('新增事件' if write_event(store,json.loads(args.event.read_text(encoding='utf-8'))) else '同一事件已存在，未重复写入')
        return
    result=store.temporal.resolve(args.key,args.scope,args.effective_at,args.known_at)
    if args.compare_order and args.command == 'query':
        candidates = store.rows(
            'SELECT id, received_on, valid_from, payload FROM temporal_events '
            'WHERE key=? AND scope=? AND received_on<=? AND valid_from<=? ORDER BY valid_from',
            (args.key, args.scope, args.known_at, args.effective_at))
        print('所选事项内符合两个日期条件的事件（不含一般偏好回退）：')
        for row in candidates:
            event = json.loads(row['payload'])
            print(f"  {row['id']}：{event['quote']}  生效 {row['valid_from']}，收到 {row['received_on']}")
        for label, field in [('最近收到', 'received_on'), ('最近生效', 'valid_from')]:
            latest = max((row[field] for row in candidates), default=None)
            selected = [row['id'] for row in candidates if row[field] == latest]
            print(f"{label}：{', '.join(selected) or '无适用事件'}")
        print('Feya 实际采用的结果（含范围与撤销规则）：')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if args.command=='answer':
        settings={'base_url':os.environ.get('LLM_BASE_URL',''),'model':os.environ.get('LLM_MODEL_ID','')}
        key=os.environ.get('LLM_API_KEY','')
        if not key or not all(settings.values()):p.error('请设置 LLM_BASE_URL、LLM_MODEL_ID、LLM_API_KEY')
        e=Engine(store,Provider(store,settings,key))
        snapshot=e.snapshot(args.scope,args.question,{'key':args.key,'effective_at':args.effective_at,'known_at':args.known_at})
        data={'snapshot':snapshot,'question':args.question,'read_only':True}
        rid=store.start_run('temporal','',data,uid())
        try:
            data['answer']=e.respond(rid,args.question,snapshot,'memory',[])
        except Exception as exc:
            data['error']=str(exc) if isinstance(exc,ModelError) else '处理未完成，请查看记录。'
            store.finish(rid,data,'failed')
            raise
        store.finish(rid,data)
        print(data['answer']['text'])
        print('Feya 运行编号：'+rid)


if __name__=='__main__':main()
