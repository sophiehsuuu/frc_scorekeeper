"""
Pixel↔field mapping + helpers.

Key functions:
- compute_H(pixel_pts, field_pts) -> 3×3 H
- to_field(H, px_point) -> (x_m, y_m)
- warp_poly(H, poly_px) / unwarp_poly(...)
- load_cameras(path) -> dict of camera configs
- load_rois_from_yaml(rules) -> named polygons (0–1 normalized -> px)
"""

