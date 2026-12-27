import numpy as np

from catnesting.sketch import place3d as pl
from catnesting.sketch.scene3d import Camera, Face


def test_identity_and_translate():
    b = (0, 0, 0, 100, 50, 16)
    assert pl.is_identity([0] * 6)
    assert np.allclose(pl.world_bbox(b, [10, 20, 30, 0, 0, 0]), (10, 20, 30, 110, 70, 46))


def test_rotation_about_centre():
    b = (0, 0, 0, 100, 50, 10)
    w = pl.world_bbox(b, [0, 0, 0, 0, 0, 90])               # поворот на 90° вокруг оси Z вокруг центра (50,25)
    assert np.allclose(w, (25, -25, 0, 75, 75, 10), atol=1e-9)


def test_set_min_corner():
    b = (5, 5, 0, 105, 55, 16)
    p = pl.set_min_corner(b, [0, 0, 0, 0, 0, 90], x=0, y=0, z=0)
    assert np.allclose(pl.world_bbox(b, p)[:3], (0, 0, 0), atol=1e-9)


def test_transform_faces_rotates_normal():
    f = Face([np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0.0]])], "#fff", "top", 0, (0, 0, 1))
    M = pl.matrix([0, 0, 0, 90, 0, 0], (0, 0, 0))
    g = pl.transform_faces([f], M)[0]
    assert np.allclose(g.normal, (0, -1, 0), atol=1e-9)
    assert np.allclose(g.loops[0][2], (1, 0, 1), atol=1e-9)


def test_ray_to_local_roundtrip():
    M = pl.matrix([10, 0, 0, 0, 0, 90], (0, 0, 0))
    o, d = pl.to_local_ray(M, (10, 5, 0), (0, 1, 0))
    assert np.allclose(o, (5, 0, 0), atol=1e-9)
    assert abs(np.linalg.norm(d) - 1) < 1e-9


def test_frame_roundtrip_and_snaps():
    f = pl.Frame3D("К", 1, 2, 3, 10, 20, 30)
    g = pl.Frame3D.from_dict(f.to_dict())
    assert g.bbox() == (1, 2, 3, 11, 22, 33)
    assert len(pl.frame_snaps(f)) == 27


def test_move_gizmo_pick():
    cam = Camera()
    cam.w, cam.h = 800, 600
    g = pl.MoveGizmo((0, 0, 0), 100)
    tip = cam.project(g.tips()["z"])
    assert g.pick(cam, tip[0], tip[1]) == "z"
    assert g.pick(cam, 5, 5) is None


def test_shell_place_roundtrip():
    from catnesting.sketch import shell3d as sh
    sp = sh.ShellParam()
    sp.place = [1, 2, 3, 0, 0, 45]
    assert sh.ShellParam.from_dict(sp.to_dict()).place == [1, 2, 3, 0, 0, 45]
