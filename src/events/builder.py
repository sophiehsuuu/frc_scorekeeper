"""
State machines → events.

Key classes:
- EventBuilder(rules, rois, params) with:
  - ingest_frame(t_s, tracks) - updates coral/algae/robot state
  - emits Event:
    - coral_L1/L2/L3/L4 (with miss handling via dwell/settle/floor)
    - algae_processor, algae_net
    - leave_starting_line, park_barge_zone, cage_shallow/deep
"""

