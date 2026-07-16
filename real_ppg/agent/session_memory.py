from dataclasses import dataclass, field
from typing import List

try:
    from real_ppg.agent.observation import Observation
except ModuleNotFoundError:
    from observation import Observation


@dataclass
class SessionMemory:
    observations: List[Observation] = field(default_factory=list)

    def add_observation(self, observation: Observation) -> Observation:
        self.observations.append(observation)
        return observation

    def recent_observations(self, limit: int = 10) -> List[Observation]:
        if limit <= 0:
            return []

        return self.observations[-limit:]

    def clear(self) -> None:
        self.observations.clear()
