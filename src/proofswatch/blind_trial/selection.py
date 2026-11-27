"""盲测选组：以订单/印版连通分量为不可分割单元，杜绝跨窗样本泄漏。"""

from .contracts import BlindSelection, CALIBRATION_MINIMUM, FIT_MINIMUM

HISTORICAL_FOLDS = ('train', 'calibration', 'replay')


class _UnionFind:
    def __init__(self, size):
        self.parent = list(range(size))

    def find(self, index):
        root = index
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[index] != index:
            index, self.parent[index] = self.parent[index], root
        return root

    def union(self, left, right):
        lr, rr = self.find(left), self.find(right)
        if lr != rr:
            # 固定并入较小下标，保证换序重算时分量代表不变。
            if lr < rr:
                self.parent[rr] = lr
            else:
                self.parent[lr] = rr


def leakage_components(records):
    """同订单或同印版的色样并入同一连通分量。身份不明的票不产生边。"""
    finder = _UnionFind(len(records))
    order_seen = {}
    plate_seen = {}
    for index, record in enumerate(records):
        if record.order_id is not None:
            if record.order_id in order_seen:
                finder.union(index, order_seen[record.order_id])
            else:
                order_seen[record.order_id] = index
        if record.plate_id is not None:
            if record.plate_id in plate_seen:
                finder.union(index, plate_seen[record.plate_id])
            else:
                plate_seen[record.plate_id] = index
    groups = {}
    for index, record in enumerate(records):
        groups.setdefault(finder.find(index), []).append(record)
    return tuple(sorted((tuple(sorted(members, key=lambda item: item.key))
                         for members in groups.values()),
                        key=lambda members: members[0].key))


def _fold_map(windows):
    mapping = {}
    for name, items in windows.partitions():
        for record in items:
            mapping[record.key] = name
    return mapping


def feasible(held, windows):
    """保留集必须让拟合、校准各自仍有两类实绩且达到最低样本量。"""
    for fold, minimum in (('train', FIT_MINIMUM), ('calibration', CALIBRATION_MINIMUM)):
        retained = [item for item in getattr(windows, fold) if item.key not in held]
        positives = sum(item.outcome == 1 for item in retained)
        if len(retained) < minimum or positives == 0 or positives == len(retained):
            return False
    return True


def select_blind_groups(windows):
    """确定性贪心：优先覆盖更多订单的分量，逐个在可行时纳入盲测。"""
    records = tuple(item for _, items in windows.partitions() for item in items)
    fold_by_key = _fold_map(windows)
    components = leakage_components(records)

    historical = [item for item in records if fold_by_key[item.key] in HISTORICAL_FOLDS]
    skipped_identity = tuple(sorted(item.key for item in historical if not item.identified()))
    candidates = []
    skipped_live = []
    unknown_keys = set(skipped_identity)
    for members in components:
        folds = {fold_by_key[item.key] for item in members}
        if 'live' in folds:
            # 身份不明的票已在 skipped_identity 登记，避免重复计数。
            skipped_live.extend(item.key for item in members
                                if fold_by_key[item.key] in HISTORICAL_FOLDS
                                and item.key not in unknown_keys)
            continue
        if not (folds & set(HISTORICAL_FOLDS)):
            continue
        # 身份不明的票不产生边，只会以孤立分量出现；它们照常派单但退出盲测。
        if not all(item.identified() for item in members):
            continue
        candidates.append(members)
    candidates.sort(key=lambda members: (-len({item.order_id for item in members}),
                                         -len(members), members[0].key))

    held = set()
    for members in candidates:
        trial = held | {item.key for item in members}
        if feasible(trial, windows):
            held = trial

    def remaining(fold):
        kept = [item for item in getattr(windows, fold) if item.key not in held]
        return len(kept), sum(item.outcome == 1 for item in kept)

    fit_count, fit_pos = remaining('train')
    cal_count, cal_pos = remaining('calibration')
    held_keys = tuple(sorted(held))
    held_records = {item.key: item for item in records if item.key in held}
    held_orders = tuple(sorted({held_records[key].order_id for key in held_keys}))
    held_plates = tuple(sorted({held_records[key].plate_id for key in held_keys}))
    return BlindSelection(
        held_keys=held_keys,
        held_orders=held_orders,
        held_plates=held_plates,
        candidates=tuple(members[0].key for members in candidates),
        skipped_live=tuple(sorted(skipped_live)),
        skipped_identity=skipped_identity,
        fit_remaining=fit_count,
        calibration_remaining=cal_count,
        fit_positive_remaining=fit_pos,
        calibration_positive_remaining=cal_pos,
    )
