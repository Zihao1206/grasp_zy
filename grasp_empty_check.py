from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Protocol, SupportsInt


GRIPPER_MODE_FULLY_OPEN: Final = 1
GRIPPER_MODE_FORCE_STOPPED: Final = 6


@dataclass(frozen=True, slots=True)
class GripperStateSample:
    mode: int
    actpos: int
    current_force: int
    status: int | None = None
    error: int | None = None
    enable_state: int | None = None


@dataclass(frozen=True, slots=True)
class EmptyGraspDecision:
    is_empty: bool | None
    reason: str


class GripperStateWithToDict(Protocol):
    def to_dict(self) -> Mapping[str, SupportsInt]: ...


GripperStatePayload = Mapping[str, SupportsInt] | GripperStateWithToDict
GripperStateReader = Callable[[], tuple[int, GripperStatePayload]]


def check_empty_grasp_from_reader(
    read_state: GripperStateReader,
    force_threshold: int = 50,
    object_position_min: int = 100,
    sample_count: int = 3,
    sample_interval_s: float = 0.1,
    emit: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    try:
        samples: list[GripperStateSample] = []
        for index in range(sample_count):
            tag, state = read_state()
            if tag != 0:
                emit(f"⚠ 读取夹爪状态失败: {tag}，默认视为空抓")
                return True

            sample = sample_from_payload(state)
            samples.append(sample)
            emit(f"夹爪状态采样 {index + 1}/{sample_count}: {format_gripper_sample(sample)}")

            if index < sample_count - 1:
                sleep(sample_interval_s)

        decision = decide_empty_grasp(
            samples,
            force_threshold=force_threshold,
            object_position_min=object_position_min,
        )
        emit(f"判定: {decision.reason} -> {_format_decision_outcome(decision)}")
        return decision.is_empty is not False

    except (AttributeError, TypeError, ValueError) as exc:
        emit(f"⚠ 空抓检测异常: {exc}，默认视为空抓")
        return True


def sample_from_payload(state: GripperStatePayload) -> GripperStateSample:
    if isinstance(state, Mapping):
        return sample_from_mapping(state)
    return sample_from_mapping(state.to_dict())


def sample_from_mapping(state: Mapping[str, SupportsInt]) -> GripperStateSample:
    return GripperStateSample(
        mode=_read_int(state, "mode", -1),
        actpos=_read_int(state, "actpos", 0),
        current_force=_read_int(state, "current_force", 0),
        status=_read_optional_int(state, "status"),
        error=_read_optional_int(state, "error"),
        enable_state=_read_optional_int(state, "enable_state"),
    )


def decide_empty_grasp(
    samples: Sequence[GripperStateSample],
    force_threshold: int = 50,
    object_position_min: int = 100,
) -> EmptyGraspDecision:
    if len(samples) == 0:
        return EmptyGraspDecision(is_empty=True, reason="no gripper state samples")

    if _all_samples_are_unavailable(samples):
        return EmptyGraspDecision(
            is_empty=None,
            reason="RM gripper state unavailable; cannot determine empty grasp",
        )

    error_sample = _first_sample(samples, lambda sample: sample.error is not None and sample.error != 0)
    if error_sample is not None:
        sample_index, sample = error_sample
        return EmptyGraspDecision(
            is_empty=True,
            reason=f"sample {sample_index}: gripper error={sample.error}",
        )

    offline_sample = _first_sample(samples, lambda sample: sample.status == 0)
    if offline_sample is not None:
        sample_index, _sample = offline_sample
        return EmptyGraspDecision(
            is_empty=True,
            reason=f"sample {sample_index}: gripper status=0 offline",
        )

    force_stop_sample = _first_sample(samples, lambda sample: sample.mode == GRIPPER_MODE_FORCE_STOPPED)
    if force_stop_sample is not None:
        sample_index, sample = force_stop_sample
        return EmptyGraspDecision(
            is_empty=False,
            reason=f"sample {sample_index}: mode=6 force-stop during closing",
        )

    force_sample = _first_sample(samples, lambda sample: sample.current_force >= force_threshold)
    if force_sample is not None:
        sample_index, sample = force_sample
        return EmptyGraspDecision(
            is_empty=False,
            reason=f"sample {sample_index}: force={sample.current_force}g >= {force_threshold}g",
        )

    position_sample = _first_sample(
        samples,
        lambda sample: sample.mode != GRIPPER_MODE_FULLY_OPEN and sample.actpos > object_position_min,
    )
    if position_sample is not None:
        sample_index, sample = position_sample
        return EmptyGraspDecision(
            is_empty=False,
            reason=f"sample {sample_index}: actpos={sample.actpos} > {object_position_min}",
        )

    open_sample = _first_sample(samples, lambda sample: sample.mode == GRIPPER_MODE_FULLY_OPEN)
    if open_sample is not None:
        sample_index, _sample = open_sample
        return EmptyGraspDecision(
            is_empty=True,
            reason=f"sample {sample_index}: mode=1 fully open and idle",
        )

    final_sample = samples[-1]
    if final_sample.actpos <= object_position_min and final_sample.current_force < force_threshold:
        return EmptyGraspDecision(
            is_empty=True,
            reason=(
                "closed without force: "
                f"actpos={final_sample.actpos} <= {object_position_min}, "
                f"force={final_sample.current_force}g < {force_threshold}g"
            ),
        )

    return EmptyGraspDecision(
        is_empty=True,
        reason=(
            "no contact evidence: "
            f"mode={final_sample.mode}, actpos={final_sample.actpos}, "
            f"force={final_sample.current_force}g"
        ),
    )


def format_gripper_sample(sample: GripperStateSample) -> str:
    fields = [
        f"mode={sample.mode}",
        f"actpos={sample.actpos}",
        f"current_force={sample.current_force}g",
    ]
    if sample.status is not None:
        fields.append(f"status={sample.status}")
    if sample.error is not None:
        fields.append(f"error={sample.error}")
    if sample.enable_state is not None:
        fields.append(f"enable_state={sample.enable_state}")
    return ", ".join(fields)


def _format_decision_outcome(decision: EmptyGraspDecision) -> str:
    match decision.is_empty:
        case True:
            return "空抓"
        case False:
            return "抓取成功"
        case None:
            return "不可判定，停止执行"


def _read_int(state: Mapping[str, SupportsInt], key: str, default: int) -> int:
    value = state.get(key)
    if value is None:
        return default
    return int(value)


def _read_optional_int(state: Mapping[str, SupportsInt], key: str) -> int | None:
    value = state.get(key)
    if value is None:
        return None
    return int(value)


def _all_samples_are_unavailable(samples: Sequence[GripperStateSample]) -> bool:
    return all(_is_unavailable_sample(sample) for sample in samples)


def _is_unavailable_sample(sample: GripperStateSample) -> bool:
    return (
        sample.mode == 0
        and sample.actpos == 0
        and sample.current_force == 0
        and sample.status == 0
        and sample.error == 0
        and sample.enable_state == 0
    )


def _first_sample(
    samples: Sequence[GripperStateSample],
    predicate: Callable[[GripperStateSample], bool],
) -> tuple[int, GripperStateSample] | None:
    for index, sample in enumerate(samples, start=1):
        if predicate(sample):
            return index, sample
    return None
