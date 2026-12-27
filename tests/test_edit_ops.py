import math

import numpy as np

from catnesting.sketch import edit_ops as eo
from catnesting.sketch.model import Entity, rect_entity


def line(a, b):
    return Entity("line", "0", [a, b])


def test_ellipse_bbox_and_circle():
    e = eo.ellipse_entity((0, 0), (100, 60))
    assert e.kind == "path" and e.closed and len(e.bz) == 4
    x0, y0, x1, y1 = e.bbox()
    assert abs(x0) < 0.1 and abs(x1 - 100) < 0.1 and abs(y1 - 60) < 0.1
    c = eo.ellipse_entity((50, 50), (80, 70), circle=True, from_center=True)
    x0, y0, x1, y1 = c.bbox()
    assert abs((x1 - x0) - 60) < 0.1 and abs((y1 - y0) - 60) < 0.1


def test_trim_line_middle_and_end():
    a = line((0, 0), (100, 0))
    bounds = [(np.array([(30, -5), (30, 5)], float), False), (np.array([(70, -5), (70, 5)], float), False)]
    r = eo.trim(a, (50, 0), bounds)
    assert len(r) == 2
    assert abs(r[0].pts[1][0] - 30) < 1e-6 and abs(r[1].pts[0][0] - 70) < 1e-6
    r = eo.trim(a, (10, 0), bounds)
    assert len(r) == 1 and abs(r[0].pts[0][0] - 30) < 1e-6
    assert eo.trim(a, (10, 0), []) is None


def test_trim_by_guide():
    a = line((0, 0), (100, 0))
    r = eo.trim(a, (80, 0), eo.guide_polys([("v", 40)]))
    assert len(r) == 1 and abs(r[0].pts[1][0] - 40) < 1e-6


def test_trim_closed_poly_opens():
    sq = rect_entity(0, 0, 100, 100)
    r = eo.trim(sq, (50, 0), eo.guide_polys([("v", 25), ("v", 75)]))
    assert len(r) == 1 and not r[0].closed
    o = r[0].outline()
    assert abs(o[:, 1].min()) < 1e-6 and len(o) == 6        # путь вокруг через верх


def test_trim_circle_and_arc():
    c = Entity("circle", "0", [(0, 0)], r=10)
    r = eo.trim(c, (10, 0), eo.guide_polys([("h", 5), ("h", -5)]))
    assert len(r) == 1 and r[0].kind == "arc"
    assert abs(((r[0].a1 - r[0].a0) % 360) - (360 - 2 * math.degrees(math.asin(0.5)))) < 1e-3
    arc = Entity("arc", "0", [(0, 0)], r=10, a0=0, a1=180)
    r = eo.trim(arc, (0, 10), eo.guide_polys([("v", 0.0001)]))
    assert len(r) == 1 and r[0].a0 == 0 and abs(r[0].a1 - 90) < 0.1


def test_fillet_lines_corner():
    l1, l2 = line((0, 0), (100, 0)), line((0, 0), (0, 100))
    r = eo.fillet_pair(l1, l2, 10, (60, 0), (0, 60))
    n1, n2, arc = r
    assert arc.kind == "arc" and abs(arc.r - 10) < 1e-9
    assert np.allclose(arc.pts[0], (10, 10))
    assert abs(n1.pts[0][0] - 10) < 1e-6 and abs(n2.pts[0][1] - 10) < 1e-6
    assert abs(n1.pts[1][0] - 100) < 1e-6
    assert abs((arc.a1 - arc.a0) % 360 - 90) < 1e-6


def test_fillet_extends_short_lines():
    l1, l2 = line((50, 0), (100, 0)), line((0, 50), (0, 100))
    n1, n2, arc = eo.fillet_pair(l1, l2, 5, (80, 0), (0, 80))
    assert abs(n1.pts[0][0] - 5) < 1e-6 and abs(n2.pts[0][1] - 5) < 1e-6


def test_fillet_line_arc():
    ln = line((-50, 0), (50, 0))
    ar = Entity("arc", "0", [(0, 10)], r=20, a0=180, a1=360)
    r = eo.fillet_pair(ln, ar, 3, (40, 0), (17, -3))
    assert r is not None and r[2].kind == "arc"


def test_chamfer():
    l1, l2 = line((0, 0), (100, 0)), line((0, 0), (0, 100))
    n1, n2, ch = eo.chamfer_pair(l1, l2, 10, (60, 0), (0, 60))
    assert np.allclose(ch.pts[0], (10, 0)) and np.allclose(ch.pts[1], (0, 10))


def test_round_all_corners_rect():
    sq = rect_entity(0, 0, 100, 60)
    r = eo.round_corners(sq, 10)
    assert len(r.pts) == 8 and all(abs(b) in (0.0, round(math.tan(math.pi / 8), 6)) or abs(abs(b) - math.tan(math.pi / 8)) < 1e-9 for b in r.bulges)
    # площадь прямоугольника со скруглёнными углами
    from catnesting.core.geometry import poly_area
    area = abs(poly_area(r.outline(0.01)))
    assert abs(area - (6000 - (4 - math.pi) * 100)) < 3
    ch = eo.round_corners(sq, 10, chamfer=True)
    assert abs(abs(poly_area(ch.outline())) - (6000 - 4 * 50)) < 1e-6


def test_round_corner_radius_clamped_and_per_corner():
    sq = rect_entity(0, 0, 20, 20)
    r = eo.round_corners(sq, 50)                  # слишком большой — сожмётся до половины стороны
    assert len(r.pts) == 8
    x0, y0, x1, y1 = r.bbox()
    assert abs(x1 - 20) < 0.05
    one = eo.round_corners(rect_entity(0, 0, 100, 60), {2: 15})
    assert len(one.pts) == 5
