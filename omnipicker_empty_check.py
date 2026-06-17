from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, SupportsInt

from grasp_empty_check import EmptyGraspDecision


@dataclass(frozen=True, slots=True)
class OmniPickerStateSample:
    error_code: int
    status: int
    position: int
    speed: int
    current: int


class OmniPickerStateWithToDict(Protocol):
    def to_dict(self) -> Mapping[str, SupportsInt]: ...


OmniPickerStatePayload = Mapping[str, SupportsInt] | OmniPickerStateSample | OmniPickerStateWithToDict
OmniPickerStateReader = Callable[[], tuple[int, OmniPickerStatePayload]]


def check_omnipicker_empty_grasp_from_reader(
    read_state: OmniPickerStateReader,
    closed_position_max: int = 5,
    contact_current_min: int = 10,
    sample_count: int = 3,
    sample_interval_s: float = 0.1,
    emit: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    try:
        samples: list[OmniPickerStateSample] = []
        for index in range(sample_count):
            tag, state = read_state()
            if tag != 0:
                emit(f"⚠ 读取 OmniPicker 状态失败: {tag}，默认视为空抓")
                return True

            sample = omnipicker_sample_from_payload(state)
            samples.append(sample)
            emit(f"OmniPicker状态采样 {index + 1}/{sample_count}: {format_omnipicker_sample(sample)}")

            if index < sample_count - 1:
                sleep(sample_interval_s)

        decision = decide_omnipicker_empty_grasp(
            samples,
            closed_position_max=closed_position_max,
            contact_current_min=contact_current_min,
        )
        emit(f"判定: {decision.reason} -> {_format_decision_outcome(decision)}")
        return decision.is_empty is not False

    except (AttributeError, TypeError, ValueError) as exc:
        emit(f"⚠ OmniPicker空抓检测异常: {exc}，默认视为空抓")
        return True


def omnipicker_sample_from_payload(state: OmniPickerStatePayload) -> OmniPickerStateSample:
    if isinstance(state, OmniPickerStateSample):
        return state
    if isinstance(state, Mapping):
        return omnipicker_sample_from_mapping(state)
    return omnipicker_sample_from_mapping(state.to_dict())


def omnipicker_sample_from_mapping(state: Mapping[str, SupportsInt]) -> OmniPickerStateSample:
    return OmniPickerStateSample(
        error_code=_read_first_int(state, ("error_code", "error"), 0),
        status=_read_int(state, "status", 0),
        position=_read_int(state, "position", 0),
        speed=_read_int(state, "speed", 0),
        current=_read_int(state, "current", 0),
    )


def decide_omnipicker_empty_grasp(
    samples: Sequence[OmniPickerStateSample],
    closed_position_max: int = 5,
    contact_current_min: int = 10,
) -> EmptyGraspDecision:
    if len(samples) == 0:
        return EmptyGraspDecision(is_empty=True, reason="no OmniPicker state samples")

    error_sample = _first_error_sample(samples)
    if error_sample is not None:
        sample_index, sample = error_sample
        return EmptyGraspDecision(
            is_empty=True,
            reason=f"sample {sample_index}: OmniPicker error_code={sample.error_code}",
        )

    position_sample = _first_position_sample(samples, closed_position_max)
    if position_sample is not None:
        sample_index, sample = position_sample
        return EmptyGraspDecision(
            is_empty=False,
            reason=f"sample {sample_index}: position={sample.position} > {closed_position_max}",
        )

    final_sample = samples[-1]
    return EmptyGraspDecision(
        is_empty=True,
        reason=(
            "closed at target position: "
            f"position={final_sample.position} <= {closed_position_max}, "
            f"current={final_sample.current} ignored despite threshold={contact_current_min}"
        ),
    )


def format_omnipicker_sample(sample: OmniPickerStateSample) -> str:
    return (
        f"error={sample.error_code}, status={sample.status}, "
        f"position={sample.position}, speed={sample.speed}, current={sample.current}"
    )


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


def _read_first_int(state: Mapping[str, SupportsInt], keys: Sequence[str], default: int) -> int:
    for key in keys:
        value = state.get(key)
        if value is not None:
            return int(value)
    return default


def _first_error_sample(
    samples: Sequence[OmniPickerStateSample],
) -> tuple[int, OmniPickerStateSample] | None:
    for index, sample in enumerate(samples, start=1):
        if sample.error_code != 0:
            return index, sample
    return None


def _first_position_sample(
    samples: Sequence[OmniPickerStateSample],
    closed_position_max: int,
) -> tuple[int, OmniPickerStateSample] | None:
    for index, sample in enumerate(samples, start=1):
        if sample.position > closed_position_max:
            return index, sample
    return None
