import math
import numpy as np
from catnesting.sketch.offset import offset_loop, offset_region, offset_open
from catnesting.sketch.boolean import signed_area, _region_area


def R(x, y, w, h):
    return np.array([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], float)


def area(loops):
    return sum(signed_area(l) for l in loops)


def test_rect_outward_miter_round_bevel():
    a = offset_loop(R(0, 0, 100, 60), 10, "miter")
    assert len(a) == 1 and abs(area(a) - 120 * 80) < 1e-3
    r = offset_loop(R(0, 0, 100, 60), 10, "round")
    assert abs(area(r) - (100 * 60 + 2 * 10 * (100 + 60) + math.pi * 100)) < 1.0
    b = offset_loop(R(0, 0, 100, 60), 10, "bevel")
    assert abs(area(b) - (100 * 60 + 2 * 10 * 160 + 4 * 50)) < 1e-3


def test_rect_inward_and_collapse():
    a = offset_loop(R(0, 0, 100, 60), -10, "round")
    assert abs(area(a) - 80 * 40) < 1e-3
    assert offset_loop(R(0, 0, 100, 60), -35, "round") == []          # полоса уже нуля — исчезла


def test_concave_L_inward_has_no_loops():
    L = np.array([(0, 0), (100, 0), (100, 40), (40, 40), (40, 100), (0, 100)], float)
    a = offset_loop(L, -5, "miter")
    assert len(a) == 1 and abs(area(a) - (area([L]) - 5 * (400 + 4 * 0) + 0)) < 400   # грубо: площадь уменьшилась
    assert area(a) < area([L])


def test_region_with_hole():
    outer = R(0, 0, 200, 200)
    hole = R(80, 80, 40, 40)[::-1]
    out = offset_region([outer, hole], 10, "miter")
    assert abs(_region_area(out) - (220 * 220 - 20 * 20)) < 1e-3
    inn = offset_region([outer, hole], -10, "miter")
    assert abs(_region_area(inn) - (180 * 180 - 60 * 60)) < 1e-3


def test_open_line_sausage_and_parallel():
    P = np.array([(0, 0), (100, 0)], float)
    s = offset_open(P, 5, "sausage", cap="flat")
    assert len(s) == 1 and abs(area(s) - 100 * 10) < 1e-3
    sr = offset_open(P, 5, "sausage", cap="round")
    assert abs(area(sr) - (1000 + math.pi * 25)) < 0.5
    par = offset_open(P, 5, "parallel")
    assert len(par) == 1 and np.allclose(par[0][:, 1], -5) and abs(par[0][-1][0] - par[0][0][0]) > 99   # вправо по ходу = вниз
    par2 = offset_open(P, -5, "parallel")
    assert np.allclose(par2[0][:, 1], 5)


def test_parallel_polyline_trims_loops():
    P = np.array([(0, 0), (50, 0), (50, 50)], float)
    inner = offset_open(P, -10, "parallel", join="miter")             # влево — внутренний угол: хвост срезается
    assert len(inner) == 1 and any(np.allclose(q, (40, 10), atol=1e-6) for q in inner[0])
    L = sum(float(np.hypot(*(b - a))) for a, b in zip(inner[0], inner[0][1:]))
    assert abs(L - 80) < 1.0


def test_sketch_offset_objects_closed_open_and_copies():
    from catnesting.sketch.model import Sketch, rect_entity, Entity
    sk = Sketch()
    e = sk.add(rect_entity(0, 0, 100, 60, "FK_16"))
    n, msg, new = sk.offset_objects({e.id}, 10, join="miter")
    assert n == 1 and len(sk.entities) == 2                      # исходный остался
    n2, _m, new2 = sk.offset_objects({e.id}, -5, copies=3, step=5, join="miter")
    assert n2 == 3                                                # 5, 10 и 15 мм внутрь — полувысота 30, все три существуют
    ln = sk.add(Entity("line", "0", [(0, 100), (100, 100)]))
    n3, _m, new3 = sk.offset_objects({ln.id}, 4, open_mode="sausage", cap="flat")
    assert n3 == 1
    n4, _m, new4 = sk.offset_objects({ln.id}, 4, open_mode="parallel")
    assert n4 == 1 and not sk.get(next(iter(new4))).closed
    n5, msg5, _n = sk.offset_objects({e.id}, -40, join="round")  # внутрь больше полуширины — пусто
    assert n5 == 0
