from dataclasses import dataclass, field
from collections import deque


@dataclass
class VehicleState:
    last_time: float | None = None
    current_zones: set = field(default_factory=set)
    visited_count_zones: set = field(default_factory=set)

    entry_zone: str | None = None
    exit_zone: str | None = None
    turn_counted: bool = False

    last_speed_sample_time_by_zone: dict = field(default_factory=dict)

    history: deque = field(default_factory=lambda: deque(maxlen=1200))