"""盲测环节的工作台证据表。"""

from .contracts import BlindTrialReport

DEFER_REASONS = {
    'NO_BLIND_GROUP_FEASIBLE': '没有可在保住两类实绩后整组留出的订单/印版分量',
    'FIT_SINGLE_CLASS': '留出后拟合窗只剩一类实绩，无法重训模型',
    'CALIBRATION_SINGLE_CLASS': '留出后校准窗只剩一类实绩，无法确认温度',
    'NO_BLIND_OUTCOME': '盲测组没有可核对实绩',
    'BLIND_SINGLE_CLASS': '盲测组只有一类实绩，暂缓出结论',
}


def selection_evidence(report):
    selection = report.selection
    if selection is None:
        return []
    rows = [
        {'核对项': '入选盲测色样', '数量': len(selection.held_keys)},
        {'核对项': '覆盖盲测订单', '数量': len(selection.held_orders)},
        {'核对项': '涉及印版', '数量': len(selection.held_plates)},
        {'核对项': '可选分量', '数量': len(selection.candidates)},
        {'核对项': '当班牵连退出盲测', '数量': len(selection.skipped_live)},
        {'核对项': '订单或印版不明退出盲测', '数量': len(selection.skipped_identity)},
        {'核对项': '拟合保留样本（阳性）', '数量': f"{selection.fit_remaining}（{selection.fit_positive_remaining}）"},
        {'核对项': '校准保留样本（阳性）', '数量': f"{selection.calibration_remaining}（{selection.calibration_positive_remaining}）"},
    ]
    return rows


def metric_evidence(report):
    if report.deferred():
        return [{'状态': '暂缓出结论', '原因': '、'.join(DEFER_REASONS.get(code, code) for code in report.reasons)}]
    rows = [
        {'盲测口径': '状态', '结果': report.status},
        {'盲测口径': '盲测色样 / 订单', '结果': f'{report.held_count} / {report.held_orders}'},
        {'盲测口径': '盲测阳性实绩', '结果': report.held_positives},
        {'盲测口径': '平均绝对误差', '结果': round(report.mae, 4)},
        {'盲测口径': '对数损失', '结果': round(report.log_loss, 4)},
        {'盲测口径': '阈值判断准确率', '结果': round(report.accuracy, 4)},
        {'盲测口径': '判定阈值', '结果': report.threshold},
        {'盲测口径': '校准方式', '结果': report.calibration_method},
        {'盲测口径': '盲测特征版本', '结果': report.feature_fingerprint},
    ]
    rows.extend({'盲测口径': name, '结果': value} for name, value in report.confusion)
    return rows


def ticket_rows(report):
    return [{'单号': item.key, '作业区': item.cohort, '订单': item.order_id, '印版': item.plate_id,
             '来源窗': item.window, '原始预测': round(item.score, 4), '校准预测': round(item.estimate, 4),
             '实绩': item.outcome, '阈值命中': '是' if item.estimate >= report.threshold else '否',
             '核对': '一致' if item.correct else '偏差'}
            for item in report.tickets]


def order_rows(report):
    return [{'订单': item.order_id, '印版': '、'.join(item.plate_ids), '色样数': item.tickets,
             '阳性实绩': item.positives, '预测超线': item.flagged, '核对一致': item.correct}
            for item in report.order_summaries]


def stage_summary(report):
    if report.deferred():
        return '盲测暂缓 · ' + '、'.join(DEFER_REASONS.get(code, code) for code in report.reasons)
    return (f'盲测 {report.held_orders} 个订单 / {report.held_count} 张色样 · '
            f'MAE {report.mae:.3f} · 准确率 {report.accuracy:.3f}')


def build_evidence(report: BlindTrialReport):
    return {
        'selection_rows': selection_evidence(report),
        'metric_rows': metric_evidence(report),
        'ticket_rows': ticket_rows(report),
        'order_rows': order_rows(report),
        'summary': stage_summary(report),
    }
