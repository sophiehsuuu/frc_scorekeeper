"""
Shared data models.

Key dataclasses:
- @dataclass Detection - raw detector output
- @dataclass Track - tracker state + derived (speed, field_xy)
- @dataclass Event - canonical event:
  {t_s, period, alliance, team?, etype, points?, loc_field_m, source, conf}
"""

