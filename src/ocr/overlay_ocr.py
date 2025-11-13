
# Stub: read digits from known overlay regions (clock, blue score, red score).
# Fill ROIs once you know the stream layout.
from typing import Tuple, Optional
import pytesseract, cv2

class OverlayOCR:
    def __init__(self, clock_roi: Tuple[int,int,int,int], blue_roi: Tuple[int,int,int,int], red_roi: Tuple[int,int,int,int]):
        self.clock_roi = clock_roi
        self.blue_roi = blue_roi
        self.red_roi = red_roi

    def _ocr_digits(self, img):
        cfg = '--psm 7 -c tessedit_char_whitelist=0123456789:'
        txt = pytesseract.image_to_string(img, config=cfg)
        return txt.strip()

    def read(self, frame) -> dict:
        x,y,w,h = self.clock_roi
        clock = self._ocr_digits(frame[y:y+h, x:x+w])
        x,y,w,h = self.blue_roi
        blue = self._ocr_digits(frame[y:y+h, x:x+w])
        x,y,w,h = self.red_roi
        red = self._ocr_digits(frame[y:y+h, x:x+w])
        return {"clock": clock, "blue": blue, "red": red}
