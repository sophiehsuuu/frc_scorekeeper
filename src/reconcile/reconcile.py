
from dataclasses import dataclass
from typing import List, Optional

@dataclass
class ProposedEvent:
    t_s: float
    alliance: str
    team: Optional[int]
    etype: str
    points: int

class Reconciler:
    def __init__(self, time_tolerance_s: float = 1.2):
        self.dt = time_tolerance_s

    def reconcile(self, steps: List[float], proposals: List[ProposedEvent]) -> List[ProposedEvent]:
        # Greedy nearest-neighbor assignment (stub)
        used = set()
        assigned = []
        for ts in steps:
            best = None
            best_err = 1e9
            for i, p in enumerate(proposals):
                if i in used: continue
                err = abs(p.t_s - ts)
                if err < best_err and err <= self.dt:
                    best, best_err = i, err
            if best is not None:
                used.add(best)
                assigned.append(proposals[best])
            else:
                # create unattributed placeholder if needed (not implemented in stub)
                pass
        # remaining proposals could be attempts/misses
        return assigned
