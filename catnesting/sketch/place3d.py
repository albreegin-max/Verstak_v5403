"""Положение тел в 3D-редакторе (без Qt): перенос + поворот вокруг центра габарита, габаритные рамки-ориентиры, стрелки осей для переноса.

Положение хранится списком из 6 чисел [tx, ty, tz, rx, ry, rz] (мм и градусы): сначала поворот вокруг центра габарита
(Rz·Ry·Rx, оси мировые), затем перенос. Эскиз 2D при этом не меняется — это положение детали в сборке."""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np

from .scene3d import Face, bbox_snaps, axis_param

IDENT = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def norm_place(pl) -> list:
    v = [float(x) for x in (pl or [])][:6]
    return v + [0.0] * (6 - len(v))


def is_identity(pl, tol: float = 1e-9) -> bool:
    return all(abs(x) < tol for x in norm_place(pl))


def has_rotation(pl, tol: float = 1e-9) -> bool:
    return any(abs(x) > tol for x in norm_place(pl)[3:])


def rot_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    a, b, c = (math.radians(v) for v in (rx, ry, rz))
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def matrix(pl, centre) -> np.ndarray:
    """4×4: точка → поворот вокруг centre → перенос."""
    t = norm_place(pl)
    c = np.asarray(centre, float)
    R = rot_matrix(*t[3:])
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = c - R @ c + np.array(t[:3])
    return M


def apply_pts(M: np.ndarray, P) -> np.ndarray:
    P = np.asarray(P, float)
    if not len(P):
        return P
    return P @ M[:3, :3].T + M[:3, 3]


def apply_dir(M: np.ndarray, v) -> np.ndarray:
    return M[:3, :3] @ np.asarray(v, float)


def inverse(M: np.ndarray) -> np.ndarray:
    return np.linalg.inv(M)


def transform_faces(faces: list, M: np.ndarray) -> list:
    out = []
    for f in faces:
        n = apply_dir(M, f.normal)
        out.append(dataclasses.replace(f, loops=[apply_pts(M, lp) for lp in f.loops], normal=tuple(float(x) for x in n)))
    return out


def to_local_ray(M: np.ndarray, o, d):
    """Луч из мировых координат в локальные тела (для перетаскивания узлов повёрнутой панели)."""
    Mi = inverse(M)
    lo = apply_pts(Mi, np.asarray(o, float)[None])[0]
    ld = Mi[:3, :3] @ np.asarray(d, float)
    return lo, ld / float(np.linalg.norm(ld))


def bbox_centre(b) -> np.ndarray:
    return np.array([(b[0] + b[3]) / 2, (b[1] + b[4]) / 2, (b[2] + b[5]) / 2])


def world_corners(b, pl) -> np.ndarray:
    C = np.array([(x, y, z) for z in (b[2], b[5]) for y in (b[1], b[4]) for x in (b[0], b[3])], float)
    return apply_pts(matrix(pl, bbox_centre(b)), C)


def world_bbox(b, pl) -> tuple:
    C = world_corners(b, pl)
    return (*C.min(axis=0), *C.max(axis=0))


def set_min_corner(b, pl, x=None, y=None, z=None) -> list:
    """Положение, при котором угол мин. (x,y,z) габарита после поворота оказывается в заданной точке (по осям, где задано)."""
    pl = norm_place(pl)
    cur = world_bbox(b, pl)
    for i, v in enumerate((x, y, z)):
        if v is not None:
            pl[i] += float(v) - cur[i]
    return pl


# ------------------------------------------------------------------ габаритные рамки-ориентиры
@dataclass
class Frame3D:
    name: str = "Рамка"
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    sx: float = 600.0
    sy: float = 400.0
    sz: float = 300.0
    place: list = field(default_factory=lambda: [0.0] * 6)

    def bbox(self) -> tuple:
        return (self.x, self.y, self.z, self.x + self.sx, self.y + self.sy, self.z + self.sz)

    def set_bbox(self, b):
        self.x, self.y, self.z = float(b[0]), float(b[1]), float(b[2])
        self.sx, self.sy, self.sz = float(b[3] - b[0]), float(b[4] - b[1]), float(b[5] - b[2])

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Frame3D":
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})


FRAME_EDGES = [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def frame_snaps(fr: Frame3D) -> np.ndarray:
    return apply_pts(matrix(fr.place, bbox_centre(fr.bbox())), np.array(bbox_snaps(fr.bbox()), float))


# ------------------------------------------------------------------ стрелки осей для переноса
class MoveGizmo:
    """Три стрелки X Y Z из точки origin; length — длина от точки. Клик по стрелке и тяга вдоль оси."""
    AX = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}

    def __init__(self, origin, length: float):
        self.o = np.asarray(origin, float)
        self.L = float(length)

    def tips(self) -> dict:
        return {k: self.o + np.array(v) * self.L for k, v in self.AX.items()}

    def pick(self, cam, px: float, py: float, tol: float = 8.0):
        best = None
        a = np.array(cam.project(self.o)[:2])
        for k, tip in self.tips().items():
            b = np.array(cam.project(tip)[:2])
            ab = b - a
            L2 = float(ab @ ab)
            t = 0.0 if L2 < 1e-9 else min(1.0, max(0.0, float((np.array([px, py]) - a) @ ab) / L2))
            d = float(np.hypot(*(a + t * ab - np.array([px, py]))))
            if d <= tol and (best is None or d < best[1]):
                best = (k, d)
        return best[0] if best else None


def drag_delta(origin, axis_name: str, cam_ray, start_t: float) -> float:
    """Смещение вдоль оси при перетаскивании: cam_ray = (o, d) текущего луча, start_t — параметр в момент нажатия."""
    o, d = cam_ray
    t = axis_param(origin, MoveGizmo.AX[axis_name], o, d)
    return t - start_t
