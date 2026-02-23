"""
Apply points & co-op/RP.

Key classes:
- Scorer(rules)
  - apply(events) -> events with points, plus:
    - co-op trigger recognition (≥2 algae in processor per alliance)
    - RP conditions (auto RP, CORAL RP thresholds, BARGE RP)
  - tally(events) -> per-team & per-alliance totals
"""

