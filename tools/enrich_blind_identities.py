"""为样例色样票补配订单与印版身份。

规则（完全确定性，可复算）：
- 历史窗（day < 83）：每 2 张同作业区相邻色样共用一个订单，订单每 3 单换一次印版，
  形成“同订单”和“同印版跨订单”两类泄漏边。
- 当班窗：使用独立订单号；约 1/3 复用历史印版，用于演示当班牵连导致整组退出盲测。
- 少量票仅留订单或全空，用于演示“身份不明照常派单、退出盲测评估”。
身份字段写入后保留原有全部字段与顺序。
"""

import json
from pathlib import Path

TARGET = Path(__file__).resolve().parents[1] / 'sample_data' / 'print_tickets_sample.json'


def main():
    document = json.loads(TARGET.read_text(encoding='utf-8'))
    records = document['records']
    historical = [row for row in records if row['day'] < 83]
    live = [row for row in records if row['day'] >= 88]

    order_counter = 0
    plate_counter = 0
    last_plate_by_cohort = {}
    order_to_plate = {}

    by_cohort = {}
    for row in historical:
        by_cohort.setdefault(row['cohort'], []).append(row)

    for cohort, rows in by_cohort.items():
        rows.sort(key=lambda item: (item['day'], item['key']))
        position = 0
        while position < len(rows):
            members = rows[position:position + 2]
            order_counter += 1
            order_id = f'ORD-H{order_counter:03d}'
            if order_counter % 3 == 1 or plate_counter == 0:
                plate_counter += 1
            plate_id = f'PLT-P{plate_counter:03d}'
            last_plate_by_cohort[cohort] = plate_id
            order_to_plate[order_id] = plate_id
            for offset, member in enumerate(members):
                member['order_id'] = order_id
                member['plate_id'] = plate_id
            position += 2

    # 历史窗里制造少量身份缺口：每 23 张抽一张只留订单，每 41 张抽一张身份全空。
    for index, row in enumerate(historical):
        if index % 41 == 17:
            row.pop('plate_id', None)
        if index % 23 == 11:
            row.pop('order_id', None)
            row.pop('plate_id', None)

    live_order = 0
    historical_plates = sorted({row['plate_id'] for row in historical if 'plate_id' in row})
    for index, row in enumerate(live):
        live_order += 1
        row['order_id'] = f'ORD-L{live_order:03d}'
        if index % 3 == 1 and historical_plates:
            row['plate_id'] = historical_plates[index % len(historical_plates)]
        else:
            plate_counter += 1
            row['plate_id'] = f'PLT-P{plate_counter:03d}'
    # 当班也保留一张身份不明的票，验证派单不受影响。
    live[3].pop('order_id', None)
    live[3].pop('plate_id', None)

    TARGET.write_text(json.dumps(document, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'orders={order_counter + live_order} plates={plate_counter} records={len(records)}')


if __name__ == '__main__':
    main()
