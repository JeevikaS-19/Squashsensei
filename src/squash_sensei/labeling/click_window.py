"""Shared OpenCV window helper that makes click -> original-pixel mapping exact and testable.

Why this exists: on Windows, OpenCV's WINDOW_NORMAL windows stretch the image and already convert mouse
coordinates to image coordinates. The first labelling tool divided by its own display scale on top of that
(a double correction), so dots landed 1/scale too far down-right. Here the window is WINDOW_AUTOSIZE and we
show an image we resized ourselves, so the callback's (x, y) are exactly pixels of the displayed image, and
ONE function (``DisplayMap.to_original``) converts them. No other scale is applied anywhere.

Pixel convention: integer coordinates are pixel centres (OpenCV/numpy indexing). Display pixel xd covers
original x in [(xd-0.5)/sx, (xd+0.5)/sx] in that convention, so its centre maps to (xd+0.5)/sx - 0.5.
"""
from __future__ import annotations
import ctypes, sys
from dataclasses import dataclass
import cv2

def enable_dpi_awareness() -> None:
    """Make Windows show the window at 1 image pixel = 1 screen pixel (no blurry 125% stretch)."""
    if sys.platform != "win32": return
    try: ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try: ctypes.windll.user32.SetProcessDPIAware()
        except Exception: pass

def screen_size() -> tuple[int, int]:
    if sys.platform == "win32":
        u = ctypes.windll.user32; return int(u.GetSystemMetrics(0)), int(u.GetSystemMetrics(1))
    return 1920, 1080

@dataclass(frozen=True)
class DisplayMap:
    """Maps displayed pixels <-> original pixels. Optional crop (x0, y0, cw, ch) in original pixels = a zoomed view."""
    src_w: int; src_h: int; disp_w: int; disp_h: int
    x0: float = 0.0; y0: float = 0.0; cw: float = 0.0; ch: float = 0.0   # cw/ch = 0 means the whole image
    @classmethod
    def fit(cls, src_w, src_h, max_w, max_h) -> "DisplayMap":
        s = min(1.0, max_w / src_w, max_h / src_h)
        return cls(src_w, src_h, max(1, round(src_w * s)), max(1, round(src_h * s)))
    def zoomed(self, cx, cy, factor) -> "DisplayMap":
        """A view of 1/factor of the image centred on original point (cx, cy) (clamped inside the image), same display size."""
        cw, ch = round(self.src_w / factor), round(self.src_h / factor)
        x0 = min(max(round(cx - cw / 2), 0), self.src_w - cw); y0 = min(max(round(cy - ch / 2), 0), self.src_h - ch)
        return DisplayMap(self.src_w, self.src_h, self.disp_w, self.disp_h, float(x0), float(y0), float(cw), float(ch))
    def full(self) -> "DisplayMap": return DisplayMap(self.src_w, self.src_h, self.disp_w, self.disp_h)
    @property
    def _cw(self): return self.cw or self.src_w
    @property
    def _ch(self): return self.ch or self.src_h
    @property
    def sx(self): return self.disp_w / self._cw
    @property
    def sy(self): return self.disp_h / self._ch
    def to_original(self, xd, yd):
        x = self.x0 + (xd + 0.5) / self.sx - 0.5; y = self.y0 + (yd + 0.5) / self.sy - 0.5
        return min(max(x, 0.0), self.src_w - 1.0), min(max(y, 0.0), self.src_h - 1.0)
    def to_display(self, x, y):
        return (x - self.x0 + 0.5) * self.sx - 0.5, (y - self.y0 + 0.5) * self.sy - 0.5
    def resize(self, img):
        if self.cw:
            img = img[int(self.y0):int(self.y0 + self.ch), int(self.x0):int(self.x0 + self.cw)]
        if (self.disp_w, self.disp_h) == (img.shape[1], img.shape[0]): return img
        interp = cv2.INTER_AREA if self.sx < 1 else cv2.INTER_NEAREST      # zoom in with no smoothing: what you see is the real pixels
        return cv2.resize(img, (self.disp_w, self.disp_h), interpolation=interp)

def work_area() -> tuple[int, int, int, int]:
    """Usable desktop rectangle (left, top, right, bottom) excluding the taskbar."""
    if sys.platform == "win32":
        import ctypes.wintypes as wt
        r = wt.RECT(); ctypes.windll.user32.SystemParametersInfoW(0x30, 0, ctypes.byref(r), 0)   # SPI_GETWORKAREA
        return r.left, r.top, r.right, r.bottom
    w, h = screen_size(); return 0, 0, w, h

def open_window(name, src_w, src_h, margin_w=40, margin_h=150) -> DisplayMap:
    """AUTOSIZE window sized to fit the work area (screen minus taskbar) with room for title bar and slider."""
    enable_dpi_awareness()
    l, t, r, b = work_area()
    dm = DisplayMap.fit(src_w, src_h, (r - l) - margin_w, (b - t) - margin_h)
    cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
    return dm

def place_window(name) -> None:
    """Call after the first imshow: put the window at the top-left of the work area so none of it is under the taskbar."""
    l, t, r, b = work_area(); cv2.moveWindow(name, l, t)

def window_fits(name) -> bool:
    """True if the whole window (including its image) lies inside the work area."""
    if sys.platform != "win32": return True
    import ctypes.wintypes as wt
    h = ctypes.windll.user32.FindWindowW(None, name); rc = wt.RECT(); ctypes.windll.user32.GetWindowRect(h, ctypes.byref(rc))
    l, t, r, b = work_area(); return rc.left >= l - 8 and rc.top >= t - 8 and rc.right <= r + 8 and rc.bottom <= b + 8
