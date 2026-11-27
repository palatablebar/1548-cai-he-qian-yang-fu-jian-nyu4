from dataclasses import replace

import pytest

from proofswatch.print_tickets.service import read_assay
from proofswatch.press_shifts.service import build_windows
from proofswatch.blind_trial.service import (
    build_evidence, leakage_components, run_blind_trial, select_blind_groups,
)
from proofswatch.blind_trial.evidence import DEFER_REASONS

FOLD_DAY = {'train': 10, 'calibration': 50, 'replay': 70, 'live': 90}


def ticket(observation, key, fold, *, outcome=0.0, order=None, plate=None,
           cohort='专色机', day=None):
    day = FOLD_DAY[fold] if day is None else day
    payload = {**observation, 'key': key, 'cohort': cohort, 'day': day,
               'received': day, 'revision': 1}
    payload.pop('order_id', None)
    payload.pop('plate_id', None)
    if fold == 'live':
        payload.update(result_day=None, outcome=None)
    else:
        payload.update(result_day=day + 2, outcome=outcome, observed=True)
    if order is not None:
        payload['order_id'] = order
    if plate is not None:
        payload['plate_id'] = plate
    return read_assay(payload)


def windows_for(records):
    return build_windows(tuple(records))


def balanced_batch(observation, prefix='T', count=24):
    """同规模的拟合/校准双类样本，每两张同订单、每三个订单共用印版。"""
    rows = []
    serial = 0
    for fold, size in (('train', count), ('calibration', 12)):
        for index in range(size):
            serial += 1
            order = f'{prefix}-O{serial:03d}'
            plate = f'{prefix}-P{(serial // 3) + 1:03d}'
            outcome = 1.0 if index % 4 == 0 else 0.0
            rows.append(ticket(observation, f'{prefix}-{serial:03d}', fold,
                               outcome=outcome, order=order, plate=plate))
    return rows


def test_shared_order_or_plate_forms_one_leakage_component(observation):
    rows = [
        ticket(observation, 'A', 'train', order='O1', plate='P1'),
        ticket(observation, 'B', 'calibration', order='O1', plate='P2'),
        ticket(observation, 'C', 'replay', order='O2', plate='P2'),
        ticket(observation, 'D', 'train', order='O3', plate='P3'),
    ]
    components = leakage_components(rows)
    merged = next(group for group in components if len(group) == 3)
    assert {item.key for item in merged} == {'A', 'B', 'C'}
    assert [item.key for item in merged] == sorted(item.key for item in merged)


def test_held_component_never_crosses_retained_folds(observation):
    rows = balanced_batch(observation)
    # 让一个订单横跨拟合与校准，整组必须一起留出或一起保留。
    rows.append(ticket(observation, 'X1', 'train', order='CROSS', plate='CP'))
    rows.append(ticket(observation, 'X2', 'calibration', order='CROSS', plate='CP', outcome=1.0))
    windows = windows_for(rows)
    selection = select_blind_groups(windows)
    held = set(selection.held_keys)
    assert {'X1', 'X2'} <= held or not ({'X1', 'X2'} & held)
    held_orders, held_plates = set(selection.held_orders), set(selection.held_plates)
    for _, items in windows.partitions():
        for item in items:
            if item.key not in held:
                assert item.order_id not in held_orders
                assert item.plate_id not in held_plates


def test_unknown_identity_still_dispatched_but_excluded_from_blind(observation):
    rows = balanced_batch(observation)
    rows.append(ticket(observation, 'UNK1', 'train'))  # 订单与印版均不明
    rows.append(ticket(observation, 'UNK2', 'calibration', order='ONLY-ORDER'))
    windows = windows_for(rows)
    selection = select_blind_groups(windows)
    assert 'UNK1' in selection.skipped_identity and 'UNK2' in selection.skipped_identity
    assert 'UNK1' not in selection.held_keys and 'UNK2' not in selection.held_keys
    # 不明身份票仍按原分窗派单，不被隔离。
    assert len(windows.train) + len(windows.calibration) >= len(rows) - 1


def test_live_sharing_plate_pulls_whole_component_out_of_blind(observation):
    rows = balanced_batch(observation, prefix='L')
    rows.append(ticket(observation, 'H1', 'train', order='HO', plate='SHARED-PLATE'))
    rows.append(ticket(observation, 'L1', 'live', order='LO', plate='SHARED-PLATE'))
    windows = windows_for(rows)
    selection = select_blind_groups(windows)
    assert 'H1' in selection.skipped_live
    assert 'H1' not in selection.held_keys
    assert 'L1' not in selection.skipped_live  # 当班票不登记为历史退出


def test_greedy_keeps_two_classes_in_fit_and_calibration(observation):
    rows = balanced_batch(observation)
    windows = windows_for(rows)
    selection = select_blind_groups(windows)
    assert selection.fit_remaining >= 16 and selection.calibration_remaining >= 8
    assert 0 < selection.fit_positive_remaining < selection.fit_remaining
    assert 0 < selection.calibration_positive_remaining < selection.calibration_remaining
    assert selection.held_keys  # 尽量多留的前提下仍有盲测组


def test_single_class_after_holdout_defers_conclusion(observation):
    # 校准窗仅 8 张且阳性只有 2 张，任何盲测组的留出都会让校准不足 8 张或只剩一类。
    rows = []
    serial = 0
    for fold, size in (('train', 24), ('calibration', 8)):
        for index in range(size):
            serial += 1
            outcome = 1.0 if (fold == 'calibration' and index in (0, 1)) else 0.0
            rows.append(ticket(observation, f'S-{serial:03d}', fold,
                               outcome=outcome, order=f'S-O{serial:03d}',
                               plate=f'S-P{(serial // 2) + 1:03d}'))
    windows = windows_for(rows)
    report = run_blind_trial(windows)
    assert report.deferred()
    assert 'CALIBRATION_SINGLE_CLASS' in report.reasons or 'NO_BLIND_GROUP_FEASIBLE' in report.reasons
    assert report.tickets == () and report.mae is None
    assert all(reason in DEFER_REASONS for reason in report.reasons)


def test_blind_trial_rebuilds_features_and_reconciles_outcomes(observation):
    rows = balanced_batch(observation, prefix='R')
    # 加入回放窗盲测票，验证三个历史窗的票都可核对。
    rows.append(ticket(observation, 'RP1', 'replay', order='RP-O', plate='RP-P', outcome=1.0))
    rows.append(ticket(observation, 'RP2', 'replay', order='RP-O', plate='RP-P'))
    windows = windows_for(rows)
    report = run_blind_trial(windows)
    assert report.status == 'READY'
    assert report.feature_fingerprint and report.model_name == '高斯朴素贝叶斯签样'
    assert report.calibration_method == 'temper_swatch_posterior'
    assert {'RP1', 'RP2'} <= set(report.selection.held_keys)
    assert 0 < report.held_positives < report.held_count
    confusion = dict(report.confusion)
    assert sum(confusion.values()) == report.held_count
    for item in report.tickets:
        flagged = item.estimate >= report.threshold
        assert item.correct == (flagged == bool(item.outcome))
    order_summary = next(row for row in report.order_summaries if row.order_id == 'RP-O')
    assert order_summary.tickets == 2 and order_summary.positives == 1


def test_selection_is_input_order_invariant(observation):
    rows = balanced_batch(observation, prefix='I')
    first = select_blind_groups(windows_for(rows))
    second = select_blind_groups(windows_for(list(reversed(rows))))
    assert first == second
    assert run_blind_trial(windows_for(rows)).tickets == run_blind_trial(
        windows_for(list(reversed(rows)))).tickets


def test_evidence_tables_cover_each_held_ticket(observation):
    rows = balanced_batch(observation, prefix='E')
    report = run_blind_trial(windows_for(rows))
    view = build_evidence(report)
    assert len(view['ticket_rows']) == report.held_count
    assert {row['单号'] for row in view['ticket_rows']} == set(report.selection.held_keys)
    assert view['summary'].startswith('盲测')
    assert all(row['实绩'] in (0, 1) for row in view['ticket_rows'])


def test_blind_group_with_single_class_defers(observation):
    rows = balanced_batch(observation, prefix='C')
    windows = windows_for(rows)
    selection = select_blind_groups(windows)
    held = set(selection.held_keys)
    flattened = replace(
        windows,
        train=tuple(replace(item, outcome=0.0) if item.key in held else item for item in windows.train),
        calibration=tuple(replace(item, outcome=0.0) if item.key in held else item for item in windows.calibration),
        replay=tuple(replace(item, outcome=0.0) if item.key in held else item for item in windows.replay),
    )
    report = run_blind_trial(flattened)
    assert report.deferred() and report.reasons == ('BLIND_SINGLE_CLASS',)
    assert report.held_count > 0 and report.tickets == ()


def test_invalid_identity_text_is_rejected_at_intake(observation):
    with pytest.raises(ValueError, match='TEXT_INVALID'):
        read_assay({**observation, 'order_id': 123})
    with pytest.raises(ValueError, match='TEXT_INVALID'):
        read_assay({**observation, 'plate_id': 'x' * 65})
