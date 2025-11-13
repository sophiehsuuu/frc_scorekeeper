
import numpy as np
import cv2

def normalize_poly(poly, W, H):
    return [(int(x*W), int(y*H)) for x,y in poly]

def point_in_poly(pt, poly):
    return cv2.pointPolygonTest(np.array(poly, np.int32), pt, False) >= 0
