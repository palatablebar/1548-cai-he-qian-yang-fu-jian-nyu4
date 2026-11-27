from dataclasses import dataclass, field


# 盲测可行性门槛：保住两类实绩，且样本量足以重算特征、模型与校准。
FIT_MINIMUM = 16
CALIBRATION_MINIMUM = 8


@dataclass(frozen=True, slots=True)
class BlindSelection:
    """一次确定性的盲测选组结果。"""
    held_keys: tuple[str, ...]
    held_orders: tuple[str, ...]
    held_plates: tuple[str, ...]
    candidates: tuple[str, ...]
    skipped_live: tuple[str, ...]
    skipped_identity: tuple[str, ...]
    fit_remaining: int
    calibration_remaining: int
    fit_positive_remaining: int
    calibration_positive_remaining: int

    def __post_init__(self):
        if len(set(self.held_keys)) != len(self.held_keys):
            raise ValueError('盲测色样重复入选')


@dataclass(frozen=True, slots=True)
class BlindTicket:
    key: str
    cohort: str
    order_id: str
    plate_id: str
    window: str
    score: float
    estimate: float
    outcome: int
    correct: bool


@dataclass(frozen=True, slots=True)
class BlindOrderSummary:
    order_id: str
    plate_ids: tuple[str, ...]
    tickets: int
    positives: int
    flagged: int
    correct: int


@dataclass(frozen=True, slots=True)
class BlindTrialReport:
    status: str
    reasons: tuple[str, ...]
    selection: BlindSelection | None
    feature_fingerprint: str | None
    model_name: str | None
    calibration_method: str | None
    held_count: int
    held_orders: int
    held_positives: int
    threshold: float
    confusion: tuple[tuple[str, int], ...]
    mae: float | None
    log_loss: float | None
    accuracy: float | None
    tickets: tuple[BlindTicket, ...]
    order_summaries: tuple[BlindOrderSummary, ...]
    evidence_rows: tuple[dict, ...] = field(default_factory=tuple)

    def deferred(self):
        return self.status == 'DEFERRED'
