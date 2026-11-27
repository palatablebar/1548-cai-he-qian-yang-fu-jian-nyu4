"""盲测重算链路：入选后重做特征、模型与校准，再核对盲测订单的预测和实绩。"""

from statistics import mean

from ..pigment_context import service as feature_service
from ..proof_bayes import service as model_service
from ..impression_reliability import service as calibration_service
from ..swatch_rescan.contracts import RISK_CUTOFF
from .contracts import BlindOrderSummary, BlindTicket, BlindTrialReport
from .selection import select_blind_groups

WINDOW_TITLES = {'train': '拟合', 'calibration': '校准', 'replay': '回放'}


def _split_windows(windows, held_keys):
    held = set(held_keys)
    retained = {}
    held_out = {}
    for name, items in windows.partitions():
        retained[name] = tuple(item for item in items if item.key not in held)
        held_out[name] = tuple(item for item in items if item.key in held)
    return retained, held_out


def _evaluate(retained, held_out):
    state = feature_service.fit_features(retained['train'])
    frame = state.fingerprint
    train_vectors = feature_service.transform_all(retained['train'], state)
    calibration_vectors = feature_service.transform_all(retained['calibration'], state)
    kernel = model_service.fit_model(train_vectors, frame)
    verification = calibration_service.prepare_verification(
        model_service.predict(kernel, calibration_vectors, frame))

    tickets = []
    for fold in ('train', 'calibration', 'replay'):
        vectors = feature_service.transform_all(held_out[fold], state)
        source = {item.key: item for item in held_out[fold]}
        scored = model_service.predict(kernel, vectors, frame)
        checked = calibration_service.validate_predictions(scored, verification)
        for assessment in checked:
            raw = assessment.raw
            outcome = int(raw.outcome)
            record = source[raw.key]
            flagged = assessment.estimate >= RISK_CUTOFF
            tickets.append(BlindTicket(
                key=raw.key, cohort=raw.cohort, order_id=record.order_id, plate_id=record.plate_id,
                window=WINDOW_TITLES[fold], score=raw.score, estimate=assessment.estimate,
                outcome=outcome, correct=(flagged == bool(outcome))))
    tickets.sort(key=lambda item: item.key)
    return state, kernel, verification, tickets


def _summarize_orders(tickets):
    grouped = {}
    for ticket in tickets:
        grouped.setdefault(ticket.order_id, []).append(ticket)
    summaries = []
    for order_id in sorted(grouped):
        members = grouped[order_id]
        summaries.append(BlindOrderSummary(
            order_id=order_id,
            plate_ids=tuple(sorted({item.plate_id for item in members})),
            tickets=len(members),
            positives=sum(item.outcome for item in members),
            flagged=sum(item.estimate >= RISK_CUTOFF for item in members),
            correct=sum(item.correct for item in members),
        ))
    return tuple(summaries)


def _metrics(tickets):
    if not tickets:
        return None, None, None
    mae = mean(abs(item.estimate - item.outcome) for item in tickets)
    log_loss = mean(calibration_service.stable_loss(item.estimate, item.outcome) for item in tickets)
    accuracy = mean(1.0 if item.correct else 0.0 for item in tickets)
    return mae, log_loss, accuracy


def run_blind_trial(windows):
    selection = select_blind_groups(windows)
    reasons = []
    if not selection.held_keys:
        reasons.append('NO_BLIND_GROUP_FEASIBLE')
    if selection.fit_remaining < 16 or selection.fit_positive_remaining in (0, selection.fit_remaining):
        reasons.append('FIT_SINGLE_CLASS')
    if (selection.calibration_remaining < 8
            or selection.calibration_positive_remaining in (0, selection.calibration_remaining)):
        reasons.append('CALIBRATION_SINGLE_CLASS')

    if reasons:
        return BlindTrialReport(
            status='DEFERRED', reasons=tuple(reasons), selection=selection,
            feature_fingerprint=None, model_name=None, calibration_method=None,
            held_count=len(selection.held_keys), held_orders=len(selection.held_orders),
            held_positives=0, threshold=RISK_CUTOFF, confusion=(), mae=None, log_loss=None,
            accuracy=None, tickets=(), order_summaries=())

    retained, held_out = _split_windows(windows, selection.held_keys)
    state, kernel, verification, tickets = _evaluate(retained, held_out)
    positives = sum(item.outcome for item in tickets)
    if not tickets or positives in (0, len(tickets)):
        reasons.append('BLIND_SINGLE_CLASS' if tickets else 'NO_BLIND_OUTCOME')
        return BlindTrialReport(
            status='DEFERRED', reasons=tuple(reasons), selection=selection,
            feature_fingerprint=state.fingerprint, model_name=kernel.name,
            calibration_method=verification.method,
            held_count=len(tickets), held_orders=len(selection.held_orders),
            held_positives=positives, threshold=RISK_CUTOFF, confusion=(), mae=None, log_loss=None,
            accuracy=None, tickets=(), order_summaries=())

    mae, log_loss, accuracy = _metrics(tickets)
    # 显式按实绩与阈值组合统计，避免布尔化简造成的口径歧义。
    tp = sum(item.outcome == 1 and item.estimate >= RISK_CUTOFF for item in tickets)
    fp = sum(item.outcome == 0 and item.estimate >= RISK_CUTOFF for item in tickets)
    fn = sum(item.outcome == 1 and item.estimate < RISK_CUTOFF for item in tickets)
    tn = sum(item.outcome == 0 and item.estimate < RISK_CUTOFF for item in tickets)
    confusion = (('真阳性', tp), ('假阳性', fp), ('漏查', fn), ('真阴性', tn))
    return BlindTrialReport(
        status='READY', reasons=(), selection=selection,
        feature_fingerprint=state.fingerprint, model_name=kernel.name,
        calibration_method=verification.method,
        held_count=len(tickets), held_orders=len(selection.held_orders),
        held_positives=positives, threshold=RISK_CUTOFF, confusion=confusion,
        mae=mae, log_loss=log_loss, accuracy=accuracy,
        tickets=tuple(tickets), order_summaries=_summarize_orders(tickets))
