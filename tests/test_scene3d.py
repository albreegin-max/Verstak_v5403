import numpy as np
from catnesting.sketch.model import Sketch, rect_entity, tool_layer_name
from catnesting.sketch.scene3d import (build_scene, part_faces, Camera, snap_points, pick_snap, axis_param, BoxGizmo, section, COLORS)


def make():
    sk = Sketch()
    sk.add(rect_entity(0, 0, 400, 300, "FK_16"))
    sk.add(rect_entity(50, 50, 150, 100, "NZ_6"))                               # выборка с лица, глубина 6
    sk.add(rect_entity(250, 50, 350, 100, "B_NZ_4"))                            # с обратной стороны, глубина 4
    sk.add(rect_entity(200, 200, 300, 250, tool_layer_name("chamfer", 3, 0, "V90")))
    return sk


def test_build_scene_assigns_ops_to_panel():
    parts = build_scene(make())
    assert len(parts) == 1 and parts[0].thickness == 16
    kinds = sorted((o.kind, o.back, o.depth) for o in parts[0].ops)
    assert kinds == [("chamfer", False, 3.0), ("pocket", False, 6.0), ("pocket", True, 4.0)]


def test_faces_colors_and_floor_depths():
    p = build_scene(make())[0]
    fs = part_faces(p)
    floors = [f for f in fs if f.kind == "floor"]
    assert {f.color for f in floors} == {COLORS["pocket"], COLORS["back"], COLORS["chamfer"]}
    z = sorted({round(f.loops[0][0][2], 3) for f in floors})
    assert z == [4.0, 10.0, 16.0]                                               # дно с обратной стороны 0+4, с лица 16−6, фаска на поверхности
    top = [f for f in fs if f.kind == "top"][0]
    assert len(top.loops) == 2                                                  # контур + вырез под лицевую выборку (чётно-нечётное правило)


def test_camera_roundtrip_ray_and_fit():
    c = Camera(35, 30, 2.0, 10, -5)
    p = np.array([120.0, 80.0, 16.0])
    sx, sy, d = c.project(p)
    q = c.unproject(sx, sy, d)
    assert np.allclose(p, q, atol=1e-6)
    o, dr = c.ray(sx, sy)
    assert np.linalg.norm(np.cross(p - o, dr)) < 1e-6
    pts = np.array([[0, 0, 0], [400, 300, 16]], float)
    c2 = Camera()
    c2.fit(pts)
    P = c2.project_many(pts)
    assert P[:, 0].min() >= 0 and P[:, 0].max() <= c2.w and P[:, 1].min() >= 0 and P[:, 1].max() <= c2.h


def test_snap_and_axis_drag_and_gizmo():
    parts = build_scene(make())
    pts = snap_points(parts)
    c = Camera(35, 30, 1.0)
    c.fit(pts)
    sx, sy, _ = c.project((400, 300, 16))
    r = pick_snap(c, pts, sx + 3, sy - 2)
    assert r is not None and np.allclose(r[0], (400, 300, 16))
    assert pick_snap(c, pts, -500, -500) is None
    g = BoxGizmo(parts[0].bbox())
    assert g.size() == (400, 300, 16)
    px, py, _ = c.project(g.handles()["x1"])
    assert g.pick(c, px + 2, py + 2) == "x1"
    # тянем грань x1 вправо на 50 мм: мышь над точкой (450, 150, 8)
    qx, qy, _ = c.project((450, 150, 8))
    o, d = c.ray(qx, qy)
    t = axis_param(g.handles()["x1"], BoxGizmo.axis_of("x1"), o, d)
    assert abs(t - 50) < 1e-6
    g.set_face("x1", 400 + t)
    assert abs(g.size()[0] - 450) < 1e-6
    g.set_face("x1", -999)
    assert g.size()[0] == 1.0                                                   # не вывернуть наизнанку


def test_section_layers():
    p = build_scene(make())[0]
    s = section(p, "y", 75)                                                     # линия y=75 пересекает обе выборки
    cols = {c for *_u, c in s}
    assert COLORS["pocket"] in cols and COLORS["back"] in cols and COLORS["panel"] in cols
    pk = [u for u in s if u[4] == COLORS["pocket"]][0]
    assert (pk[0], pk[1]) == (50, 150) and pk[2] == 0 and abs(pk[3] - 10) < 1e-9     # материал под выборкой: от 0 до 16−6
    bk = [u for u in s if u[4] == COLORS["back"]][0]
    assert abs(bk[2] - 4) < 1e-9 and bk[3] == 16


def test_scaled_part_and_matrix():
    from catnesting.sketch.scene3d import scaled_part, scale_matrix
    p = build_scene(make())[0]
    q = scaled_part(p, (0, 0, 0, 800, 300, 20))
    assert q.bbox() == (0, 0, 0, 800, 300, 20) and q.thickness == 20
    assert abs(q.ops[0].loops[0][:, 0].max() - 2 * p.ops[0].loops[0][:, 0].max()) < 1e-6
    assert q.ops[0].depth == p.ops[0].depth
    M = scale_matrix((10, 0, 0, 110, 50, 16), (10, 0, 0, 310, 50, 16))
    assert np.allclose(M @ [110, 50, 1], [310, 50, 1]) and np.allclose(M @ [10, 0, 1], [10, 0, 1])
