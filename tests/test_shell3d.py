import math
import numpy as np
from catnesting.core.layers import parse_layer
from catnesting.sketch import shell3d as sh
from catnesting.sketch.scene3d import Camera, part_faces, section
from catnesting.sketch.boolean import signed_area


def test_plan_cylinder_matches_old_bend_formula():
    from catnesting.sketch.bend import BendRecipe, bend_plan
    sp = sh.ShellParam(r0=150, r1=150, height=300, angle=90, thickness=16, residual=1.5, tool_d=3)
    pl = sh.plan(sp)
    old = bend_plan(BendRecipe(radius=150, angle=90, thickness=16, residual=1.5, tool_d=3, flat_a=0, flat_b=0))
    assert pl["n"] == old["n"] and abs(pl["width"] - old["bend_len"]) < 1e-6 and pl["kind"] == "rect"
    assert pl["each_deg"] <= pl["phi_deg"] + 1e-6


def test_manual_pitch_and_warnings():
    sp = sh.ShellParam(r0=150, r1=150, angle=90, tool_d=3, pitch=60)
    pl = sh.plan(sp)
    assert pl["n"] == round(pl["pitch"] * pl["n"] / pl["pitch"]) and abs(pl["pitch"] * pl["n"] - sp_arc(sp)) < 1e-6
    assert any("канавок мало" in w for w in pl["warn"])
    tight = sh.plan(sh.ShellParam(r0=15, r1=15, angle=180, tool_d=8, residual=8))
    assert tight["warn"]


def sp_arc(sp):
    pl = sh.plan(sp)
    return (pl["rh0"] + pl["rh1"]) / 2 * math.radians(sp.angle)


def test_cone_development_preserves_arc_lengths():
    sp = sh.ShellParam(r0=100, r1=200, height=300, angle=180, thickness=16, residual=1.5, tool_d=3)
    dv = sh.develop(sp)
    assert dv["kind"] == "sector"
    for rho, rh in ((dv["rho0"], dv["rh0"]), (dv["rho1"], dv["rh1"])):
        assert abs(rho * dv["phi"] - rh * math.radians(180)) < 1e-6              # длина дуги сохраняется
    assert abs(dv["rho1"] - dv["rho0"] - dv["slant"]) < 1e-6
    assert len(dv["grooves"]) == dv["n"]
    assert signed_area(dv["outline"]) > 0
    # канавки — радиальные полосы: центры лежат на лучах сектора
    g = dv["grooves"][0].mean(axis=0)
    a = math.atan2(g[1], g[0])
    assert 0 < a < dv["phi"]


def test_dev_entities_layers_and_two_layers():
    sp = sh.ShellParam(r0=150, r1=150, height=200, angle=90, layers="outer")
    ents, info = sh.dev_entities(sp, 10, 20)
    outl = [e for e in ents if parse_layer(e.layer).kind == "panel"]
    grv = [e for e in ents if parse_layer(e.layer).kind == "pocket"]
    assert len(outl) == 2 and len(grv) == 2 * info["layers"][0]["n"]
    assert abs(parse_layer(grv[0].layer).depth - 14.5) < 1e-6
    b = outl[0].bbox()
    assert abs(b[0] - 10) < 1e-6 and abs(b[1] - 20) < 1e-6
    assert info["layers"][1]["width"] > info["layers"][0]["width"]               # наружная деталь длиннее


def test_shell_faces_render_and_flat_part():
    sp = sh.ShellParam(r0=100, r1=160, height=250, angle=120, margin_l=20, margin_r=20)
    fs = sh.shell_faces(sp)
    assert len(fs) > 50
    cols = {f.color for f in fs}
    from catnesting.sketch.scene3d import COLORS
    assert COLORS["pocket"] in cols and COLORS["panel"] in cols
    assert all(np.asarray(f.loops[0]).shape[1] == 3 for f in fs)
    p = sh.dev_part3d(sp)
    assert part_faces(p) and p.ops
    bb = sh.shell_bbox(sp)
    assert bb[5] - bb[2] == 250 and bb[3] > bb[0]
    assert len(sh.shell_snaps(sp)) > 10


def test_drag_handles():
    sp = sh.ShellParam(r0=100, r1=100, height=200, angle=90)
    c = Camera(35, 30, 1.0)
    start = sp.to_dict()
    hp = np.array(sh.handle_points(sp)["h"])
    px, py, _ = c.project(hp + [0, 0, 40])
    o, d = c.ray(px, py)
    out = sh.drag(sp, "h", o, d, start)
    assert abs(out.height - 240) < 1e-6
    hp = np.array(sh.handle_points(sp)["r1"])
    px, py, _ = c.project(hp + [25, 0, 0])
    o, d = c.ray(px, py)
    assert abs(sh.drag(sp, "r1", o, d, start).r1 - 125) < 1e-6 and sh.drag(sp, "r1", o, d, start).r0 == 100       # верх отдельно → конус
    # угол: курсор над точкой на 135°
    q = np.array([100 * math.cos(math.radians(135)), 100 * math.sin(math.radians(135)), 200.0])
    px, py, _ = c.project(q)
    o, d = c.ray(px, py)
    assert abs(sh.drag(sp, "ang", o, d, start).angle - 135) < 0.01


def test_from_circles_and_dict_roundtrip():
    sp = sh.from_circles(150, 120, 300, 16, 5, 6)
    assert (sp.r0, sp.r1, sp.cx, sp.cy, sp.angle) == (150, 120, 5, 6, 360)
    assert sh.ShellParam.from_dict(sp.to_dict()) == sp
    assert sh.ShellParam.from_dict({"junk": 1}).r0 == 150


def test_margins_left_right_only_and_through_grooves():
    sp = sh.ShellParam(r0=150, r1=150, height=200, angle=180, margin_l=40, margin_r=30)
    pl = sh.plan(sp)
    dv = sh.develop(sp)
    xs = sorted(float(g[:, 0].mean()) for g in dv["grooves"])
    assert xs[0] > 40 and xs[-1] < dv["width"] - 30                 # крайние канавки не заходят в отступы
    ys = np.vstack(dv["grooves"])[:, 1]
    assert ys.min() < 0 and ys.max() > 200                          # вдоль оси канавки идут насквозь
    assert abs(sum(1 for _ in dv["grooves"]) - pl["n"]) == 0
    base = sh.plan(sh.ShellParam(r0=150, r1=150, height=200, angle=180))
    assert pl["n"] <= base["n"] or pl["pitch"] <= base["pitch"] + 1e-6


def test_double_layer_inner_and_outer_offsets():
    sp = sh.ShellParam(r0=150, r1=150, height=200, angle=90, thickness=16, layers="inner")
    assert sh.layer_offsets(sp) == [0.0, -16.0]
    ents, info = sh.dev_entities(sp)
    assert len(info["layers"]) == 2 and info["layers"][1]["width"] < info["layers"][0]["width"]   # внутренняя деталь короче
    sp.layers = "outer"
    assert sh.layer_offsets(sp) == [0.0, 16.0]
    tiny = sh.ShellParam(r0=10, r1=10, layers="inner", thickness=16)
    assert any("радиус меньше" in w for w in sh.plan(tiny, -16)["warn"])
    assert len(sh.shell_faces(sp, 0, -16)) > 20


def test_shell_open_end_shows_teeth_and_outer_has_no_seams():
    sp = sh.ShellParam(r0=100, r1=100, height=150, angle=360, thickness=16, residual=1.5, tool_d=3)
    fs = sh.shell_faces(sp)
    ring = [f for f in fs if f.kind == "top"]
    radii = {round(float(np.hypot(*(f.loops[0][0][:2]))), 2) for f in ring}
    assert len(radii) >= 2                                          # в канавке кромка начинается глубже (r+d), вне канавки — с r
    outer = [f for f in fs if f.kind == "wall" and abs(float(np.hypot(*f.loops[0][0][:2])) - 116.0) < 1e-6 and f.loops[0][0][2] == 0.0
             and abs(float(np.hypot(*f.loops[0][1][:2])) - 116.0) < 1e-6]
    assert outer and all((not f.edge) and f.color == "#d7b27c" for f in outer)     # наружная поверхность — без рёбер и швов


def test_bbox_snaps_added():
    from catnesting.sketch.scene3d import bbox_snaps, snap_points, Part3D
    pts = bbox_snaps((0, 0, 0, 10, 20, 30))
    assert len(pts) == 27 and (5, 10, 15) in pts and (10, 0, 30) in pts
    p = Part3D("a", 10, 0, [np.array([(0, 0), (10, 0), (10, 20), (0, 20)], float)])
    sp = snap_points([p])
    assert any(np.allclose(q, (5, 0, 5)) for q in sp)               # середина ребра габарита
