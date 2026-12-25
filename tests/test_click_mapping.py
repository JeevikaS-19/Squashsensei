import pytest
from squash_sensei.labeling.click_window import DisplayMap

SIZES = [(1732, 1150), (1766, 1198), (1428, 1172), (640, 480), (3840, 2160)]

@pytest.mark.parametrize("w,h", SIZES)
def test_all_four_edges_and_centre_round_trip(w, h):
    dm = DisplayMap.fit(w, h, 1480, 990)
    for xd, yd in [(0, 0), (dm.disp_w - 1, 0), (0, dm.disp_h - 1), (dm.disp_w - 1, dm.disp_h - 1), (dm.disp_w // 2, dm.disp_h // 2)]:
        x, y = dm.to_original(xd, yd)
        assert 0 <= x <= w - 1 and 0 <= y <= h - 1                       # never outside the real frame
        bx, by = dm.to_display(x, y)
        assert abs(bx - xd) < 1e-6 or x in (0.0, w - 1.0)                # round trip (unless clamped at the edge)
        assert abs(by - yd) < 1e-6 or y in (0.0, h - 1.0)

def test_no_second_scale_is_applied():
    # the old bug: dividing an already-correct coordinate by the display scale again
    dm = DisplayMap.fit(1732, 1150, 1500, 880)
    assert dm.sx < 1
    x, _ = dm.to_original(500, 500)
    assert x == pytest.approx((500 + 0.5) / dm.sx - 0.5)
    assert x != pytest.approx(500 / dm.sx / dm.sx, rel=0.05)

def test_small_image_is_not_upscaled():
    dm = DisplayMap.fit(640, 480, 1480, 990)
    assert (dm.disp_w, dm.disp_h) == (640, 480) and dm.to_original(10, 20) == (10.0, 20.0)


def test_zoomed_view_maps_back_to_original_pixels():
    dm = DisplayMap.fit(1732, 1150, 1480, 990).zoomed(430, 680, 4)
    assert (dm.cw, dm.ch) == (433, 288)
    for xd, yd in [(0, 0), (dm.disp_w - 1, 0), (0, dm.disp_h - 1), (dm.disp_w - 1, dm.disp_h - 1), (700, 400)]:
        x, y = dm.to_original(xd, yd)
        assert dm.x0 - 0.6 <= x <= dm.x0 + dm.cw and dm.y0 - 0.6 <= y <= dm.y0 + dm.ch      # stays inside the cropped region
        bx, by = dm.to_display(x, y); assert abs(bx - xd) < 1e-6 and abs(by - yd) < 1e-6
    # a feature at original (430, 680) is shown where the user sees it, and a click there returns (430, 680)
    xd, yd = dm.to_display(430, 680); assert dm.to_original(round(xd), round(yd)) == pytest.approx((430, 680), abs=0.2)

def test_zoom_near_edges_is_clamped_inside_image():
    dm = DisplayMap.fit(1732, 1150, 1480, 990).zoomed(2, 2, 3)
    assert dm.x0 == 0 and dm.y0 == 0
    dm = DisplayMap.fit(1732, 1150, 1480, 990).zoomed(1730, 1148, 3)
    assert dm.x0 + dm.cw == 1732 and dm.y0 + dm.ch == 1150
