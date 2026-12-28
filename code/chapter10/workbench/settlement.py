"""A reusable CSV task contract; checks run outside model-generated code."""
import base64
import csv
from decimal import Decimal
import io
import re
import zipfile

BRIEF = '''根据 input/materials/orders.csv 生成放映室的收入汇总。
每行是一个唯一订单。只统计 paid 状态；cancelled、pending 不参与收入。
按 screening 分组，amount 是人民币十进制金额，使用 Decimal，不能用浮点近似。
交付 output/summary.csv（列名 screening,paid_orders,revenue，金额两位小数），
output/report.md（解释规则与排除的订单），output/summarize.py（可重新运行）。
脚本用法：python summarize.py 输入CSV 输出CSV；只能使用 Python 标准库。
先读取材料，实际运行生成的脚本并核对总额，再完成交付。'''


def material(session='weekday'):
    # Constructed order materials, not real customer records or measured results.
    rows = [('A01','午后场','paid','39.90'),('A02','午后场','cancelled','39.90'),
            ('A03','晚间场','paid','59.80'),('A04','晚间场','pending','29.90'),
            ('A05','午后场','paid','0.10'),('A06','午后场','paid','0.20')]
    if session == 'weekend':
        rows = [('B01','家庭场','paid','120.00'),('B02','家庭场','paid','80.50'),
                ('B03','午夜场','pending','45.00'),('B04','午夜场','paid','45.00'),
                ('B05','家庭场','cancelled','120.00'),('B06','午夜场','paid','0.05')]
    stream=io.StringIO(newline='');writer=csv.writer(stream)
    writer.writerow(['order_id','screening','status','amount']);writer.writerows(rows)
    return {'name':'orders.csv','data':base64.b64encode(stream.getvalue().encode()).decode()}


def expected(source):
    totals={}
    for row in csv.DictReader(io.StringIO(source)):
        if row['status']!='paid':continue
        count,amount=totals.get(row['screening'],(0,Decimal('0')))
        totals[row['screening']]=(count+1,amount+Decimal(row['amount']))
    return {key:(n,format(amount,'.2f')) for key,(n,amount) in totals.items()}


def read_summary(text):
    """Validate the same CSV contract for the submitted and regenerated files."""
    rows = csv.DictReader(io.StringIO(text.removeprefix('\ufeff')), strict=True)
    if sorted(rows.fieldnames or []) != ['paid_orders', 'revenue', 'screening']:
        raise ValueError('收入汇总列名不符合要求')
    actual = {}
    for row in rows:
        key, count, amount = row['screening'], row['paid_orders'], row['revenue']
        if None in row or None in row.values() or key in actual:
            raise ValueError('场次重复或列数不符合要求')
        if not re.fullmatch(r'[0-9]+', count) or not re.fullmatch(r'-?[0-9]+\.[0-9]{2}', amount):
            raise ValueError('订单数应为非负整数，金额应保留两位小数')
        actual[key] = (int(count), format(Decimal(amount), '.2f'))
    return actual


def check_archive(task,data):
    source=next(item for item in task['attachments'] if item['name']=='orders.csv')
    wanted=expected(base64.b64decode(source['data']).decode('utf-8-sig'))
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            actual=read_summary(archive.read('summary.csv').decode('utf-8-sig'))
            files_present=all(archive.read(name).strip() for name in ['report.md','summarize.py'])
        passed=actual==wanted and bool(files_present)
        return {'passed':passed,'scope':'CSV 分组、订单数、金额及交付文件检查',
                'expected':wanted,'actual':actual,'files_present':bool(files_present)}
    except (KeyError,ValueError,ArithmeticError,UnicodeError,csv.Error,zipfile.BadZipFile) as error:
        return {'passed':False,'scope':'CSV 交付检查','error':type(error).__name__}
