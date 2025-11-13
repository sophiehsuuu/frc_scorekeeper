
from dataclasses import dataclass
from typing import Any, Dict, List
import yaml

@dataclass
class Period:
    name: str
    start_s: float
    end_s: float
    multipliers: Dict[str, float]

class Rules:
    def __init__(self, data: Dict[str, Any]):
        self.raw = data
        self.periods = [Period(**p) for p in data.get('periods', [])]
        self.rois = data.get('rois', {})
        self.coop = data.get('co_op', {})
        self.scoring_objects = data.get('scoring_objects', [])
        self.endgame = data.get('endgame', [])
        self.attr = data.get('attribution', {})

    @classmethod
    def from_yaml(cls, path):
        with open(path, 'r') as f:
            data = yaml.safe_load(f)
        return cls(data)
