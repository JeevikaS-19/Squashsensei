"""Live check of the labelling window: does a click save the pixel it should? Windows only.

Uses the real tool pieces (open_window, make_mouse_handler, render, identity_labels). Clicks are sent two ways:
 1. PostMessage(WM_LBUTTONDOWN) to the image child window (exact client coordinates),
 2. the real mouse cursor (SetCursorPos + mouse_event), which also exercises Windows display scaling.
Run:  python tools/gui_click_check.py        (the cursor will move for a few seconds)
"""
import ctypes, ctypes.wintypes as wt, json, sys, tempfile, time
from pathlib import Path
import cv2, numpy as np
from squash_sensei.labeling import identity_labels as L, identity_tool as T
from squash_sensei.labeling.click_window import open_window, place_window, window_fits, work_area

u = ctypes.windll.user32
W, H = 1732, 1150
img = np.full((H, W, 3), 50, np.uint8)
for x in range(0, W, 100): cv2.line(img, (x, 0), (x, H), (110, 110, 110), 1)
for y in range(0, H, 100): cv2.line(img, (0, y), (W, y), (110, 110, 110), 1)
name = "click check"
dm = open_window(name, W, H)
data = L.new_file("t", W, H, "a", "b"); tmp = Path(tempfile.mkdtemp()) / "l.json"
st = {"i": 0, "occ": False, "hover": None}; times = [0.0]
cv2.createTrackbar("frame", name, 0, 10, lambda v: None)
cv2.setMouseCallback(name, T.make_mouse_handler(dm, data, st, times, tmp))
def pump(n=6):
    for _ in range(n): cv2.imshow(name, dm.resize(img)); cv2.waitKey(25)
pump(5); place_window(name); pump(10)
print('work area', work_area(), '| window fully inside work area:', window_fits(name))
assert window_fits(name), 'window does not fit on screen'
top = u.FindWindowW(None, name); child = u.FindWindowExW(top, None, "HighGUI class", None)
cr = wt.RECT(); u.GetClientRect(child, ctypes.byref(cr))
print(f"source {W}x{H}; display {dm.disp_w}x{dm.disp_h} (sx={dm.sx:.4f}, sy={dm.sy:.4f}); image window client {cr.right}x{cr.bottom}")
assert (cr.right, cr.bottom) == (dm.disp_w, dm.disp_h), "window client area is not the display size: image is being stretched"
pts = [(0, 0), (dm.disp_w - 1, 0), (0, dm.disp_h - 1), (dm.disp_w - 1, dm.disp_h - 1),
       (1, 1), (dm.disp_w - 2, 1), (1, dm.disp_h - 2), (dm.disp_w - 2, dm.disp_h - 2),
       (dm.disp_w // 2, dm.disp_h // 2), (123, 456)]
worst = {"msg": 0.0, "mouse": 0.0}
for mode in ("msg", "mouse"):
    for k, (px, py) in enumerate(pts):
        data["frames"].clear()
        if mode == "msg":
            u.PostMessageW(child, 0x201, 1, (py << 16) | px)
        else:
            org = wt.POINT(px, py); u.ClientToScreen(child, ctypes.byref(org))
            u.SetCursorPos(org.x, org.y); time.sleep(0.05); u.mouse_event(2, 0, 0, 0, 0); u.mouse_event(4, 0, 0, 0, 0)
        pump(8)
        lab = L.labelled(data, 0).get("A")
        if lab is None: print(f"  [{mode}] click at client {(px,py)}: NOTHING SAVED"); sys.exit(1)
        # independent expectation straight from geometry: display pixel centre -> original pixel (centre convention)
        ex = ((px + 0.5) * W / dm.disp_w - 0.5, (py + 0.5) * H / dm.disp_h - 0.5)
        ex = (min(max(ex[0], 0), W - 1), min(max(ex[1], 0), H - 1))
        err = max(abs(lab["x"] - ex[0]), abs(lab["y"] - ex[1])); worst[mode] = max(worst[mode], err)
        print(f"  [{mode:5}] client {(px,py)!s:>12} -> saved ({lab['x']:8.2f},{lab['y']:8.2f})  expected ({ex[0]:8.2f},{ex[1]:8.2f})  err {err:.3f}px")
cv2.destroyAllWindows()
print("worst error px:", worst)
sys.exit(0 if max(worst.values()) <= 0.02 else 1)
