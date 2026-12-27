"""Модель для окна «3D-редактор» (без Qt): детали эскиза как тела (контур, выдавленный на толщину), обработки (пазы, выборки, фаски,
радиусы, отверстия, рельеф) с цветом по типу, камера, привязки по 3D-точкам, габаритная рамка с узлами и разрез.

Оси: X вправо, Y вглубь, Z вверх (как в БАЗИС / 3ds Max). Деталь лежит на z=z0 (низ) … z0+толщина (верх).
Слой с префиксом B_ — обработка с ОБРАТНОЙ стороны (от низа)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..cam import view3d_math as vm
from ..core.layers import parse_layer
from .boolean import points_in_region, signed_area

COLORS = {"panel": "#d7b27c", "wall": "#b8925c", "pocket": "#ffb030", "chamfer": "#5ade8c", "fillet": "#5ac8ff", "drill": "#e060e0",
          "relief": "#ffd24a", "back": "#d050d0", "hole": "#2a2d36"}
KIND_NAMES = {"pocket": "паз / выборка", "chamfer": "фаска", "fillet": "радиус кромки", "drill": "отверстие", "relief": "рельеф"}


@dataclass
class Op3D:
    kind: str                      # pocket | chamfer | fillet | drill | relief
    depth: float
    back: bool
    loops: list                    # область (внешние против часовой, дыры по часовой)
    tool: str = ""
    layer: str = ""
    ids: set = field(default_factory=set)

    @property
    def color(self) -> str:
        return COLORS["back"] if self.back and self.kind == "pocket" else COLORS.get(self.kind, COLORS["pocket"])


@dataclass
class Part3D:
    name: str
    thickness: float
    z0: float
    region: list                   # внешние против часовой, дыры по часовой
    ops: list = field(default_factory=list)
    ids: set = field(default_factory=set)
    layer: str = ""

    @property
    def z1(self) -> float:
        return self.z0 + self.thickness

    def bbox(self):
        pts = np.vstack(self.region) if self.region else np.zeros((1, 2))
        return (float(pts[:, 0].min()), float(pts[:, 1].min()), self.z0, float(pts[:, 0].max()), float(pts[:, 1].max()), self.z1)


@dataclass
class Face:
    loops: list                    # список (N,3); заливка по чётно-нечётному правилу
    color: str
    kind: str = "top"              # top | bottom | wall | floor
    part: int = -1
    normal: tuple = (0.0, 0.0, 1.0)
    edge: bool = True              # рисовать ребро (у гладких поверхностей — нет)


# ------------------------------------------------------------------ сборка сцены из эскиза
def build_scene(sk, default_thickness: float = 16.0) -> list:
    """Детали (замкнутые контуры на слоях FK_/IK_/S_<толщина>) + их обработки (замкнутые объекты на слоях Z_/NZ_/OP_… внутри контура)."""
    groups: dict = {}
    for e in sk.entities:
        if e.hidden or not e.is_closed():
            continue
        groups.setdefault(e.group if e.group else ("s", e.id), []).append(e)
    panels, ops = [], []
    for lst in groups.values():
        op = parse_layer(lst[0].layer)
        reg = sk._group_region(lst)
        if not reg:
            continue
        ids = {e.id for e in lst}
        if op.kind == "panel":
            panels.append(Part3D(f"деталь {len(panels) + 1}", op.thickness or default_thickness, 0.0, reg, [], ids, lst[0].layer))
        elif op.kind in ("pocket", "drill"):
            kind = op.sub if op.sub in ("chamfer", "fillet", "relief") else op.kind
            ops.append(Op3D(kind, op.depth, bool(op.back), reg, op.tool, lst[0].layer, ids))
    for o in ops:                                                   # обработка → деталь, в чей контур попадает её точка
        probe = o.loops[0][:1]
        host = None
        for p in panels:
            outers = [lp for lp in p.region if signed_area(lp) > 0]
            if any(bool(points_in_region(probe, [lp])[0]) for lp in outers):
                host = p
                break
        if host is not None:
            host.ops.append(o)
    return panels


# ------------------------------------------------------------------ грани для рисования
def _ring3(lp: np.ndarray, z: float) -> np.ndarray:
    return np.column_stack([lp, np.full(len(lp), z)])


def _walls(lp: np.ndarray, z0: float, z1: float, color: str, pi: int, flip: bool = False) -> list:
    out = []
    n = len(lp)
    for i in range(n):
        a, b = lp[i], lp[(i + 1) % n]
        e = b - a
        L = float(np.hypot(*e))
        if L < 1e-9:
            continue
        nx, ny = e[1] / L, -e[0] / L                                # наружу для контура против часовой
        if flip:
            nx, ny = -nx, -ny
        q = np.array([[a[0], a[1], z0], [b[0], b[1], z0], [b[0], b[1], z1], [a[0], a[1], z1]])
        out.append(Face([q], color, "wall", pi, (nx, ny, 0.0)))
    return out


def part_faces(part: Part3D, pi: int = 0) -> list:
    """Грани тела: верх и низ (с вырезами под выборки по чётно-нечётному правилу), стенки контура, стенки и дно выборок, цветные полосы
    фасок/радиусов. Сквозные обработки (глубина ≥ толщины) — просто отверстия."""
    t, z0, z1 = part.thickness, part.z0, part.z1
    faces = []
    top_loops = [_ring3(lp, z1) for lp in part.region]
    bot_loops = [_ring3(lp, z0) for lp in part.region]
    walls = []
    for lp in part.region:
        walls += _walls(lp if signed_area(lp) > 0 else lp[::-1], z0, z1, COLORS["wall"], pi, flip=signed_area(lp) <= 0)
    extra = []
    for o in part.ops:
        through = o.depth >= t - 1e-6
        d = min(o.depth, t)
        if o.kind in ("pocket", "drill") or through:
            side_top = not o.back
            for lp in o.loops:
                outer = signed_area(lp) > 0
                if not outer:
                    continue
                if through:
                    top_loops.append(_ring3(lp, z1))
                    bot_loops.append(_ring3(lp, z0))
                    walls += _walls(lp[::-1], z0, z1, COLORS["wall"], pi, flip=False)
                elif side_top:
                    top_loops.append(_ring3(lp, z1))
                    walls += _walls(lp[::-1], z1 - d, z1, COLORS["wall"], pi)
                    extra.append(Face([_ring3(lp, z1 - d)], o.color, "floor", pi, (0, 0, 1.0)))
                else:
                    bot_loops.append(_ring3(lp, z0))
                    walls += _walls(lp[::-1], z0, z0 + d, COLORS["wall"], pi)
                    extra.append(Face([_ring3(lp, z0 + d)], o.color, "floor", pi, (0, 0, -1.0)))
        elif o.kind in ("chamfer", "fillet"):                       # цветная полоса вдоль кромки шириной ≈ глубине реза (фаска 45°)
            from .offset import offset_loop
            zz = z0 if o.back else z1
            loops = []
            for lp in o.loops:
                if signed_area(lp) <= 0:
                    continue
                loops.append(_ring3(lp, zz))
                for inner in offset_loop(lp, -max(o.depth, 0.5), "miter"):
                    loops.append(_ring3(inner, zz))
            extra.append(Face(loops, o.color, "floor", pi, (0, 0, -1.0 if o.back else 1.0)))
        elif o.kind == "relief":
            zz = z0 if o.back else z1
            extra.append(Face([_ring3(lp, zz) for lp in o.loops], o.color, "floor", pi, (0, 0, -1.0 if o.back else 1.0)))
    faces.append(Face(top_loops, COLORS["panel"], "top", pi, (0, 0, 1.0)))
    faces.append(Face(bot_loops, COLORS["panel"], "bottom", pi, (0, 0, -1.0)))
    return faces + walls + extra


# ------------------------------------------------------------------ камера (ортографическая)
class Camera:
    def __init__(self, az: float = 35.0, el: float = 30.0, zoom: float = 1.0, cx: float = 0.0, cy: float = 0.0):
        self.az, self.el, self.zoom = az, el, zoom
        self.cx, self.cy = cx, cy                                    # смещение в пикселях
        self.w, self.h = 800, 600

    PRESETS = {"iso": (35.0, 30.0), "top": (0.0, 90.0), "front": (0.0, 0.0), "right": (90.0, 0.0), "back": (180.0, 0.0), "left": (270.0, 0.0)}

    def preset(self, name: str):
        self.az, self.el = self.PRESETS[name]

    def orbit(self, dx: float, dy: float, k: float = 0.4):
        self.az -= dx * k
        self.el = max(-90.0, min(90.0, self.el + dy * k))

    def project(self, p) -> tuple[float, float, float]:
        """3D → (пиксель x, пиксель y, глубина). Глубина больше — дальше от зрителя."""
        sx, sy, d = vm.project(float(p[0]), float(p[1]), float(p[2]), self.az, self.el)
        return self.w / 2 + self.cx + sx * self.zoom, self.h / 2 + self.cy - sy * self.zoom, d

    def project_many(self, P: np.ndarray) -> np.ndarray:
        a, e = math.radians(self.az), math.radians(self.el)
        xr = P[:, 0] * math.cos(a) - P[:, 1] * math.sin(a)
        yr = P[:, 0] * math.sin(a) + P[:, 1] * math.cos(a)
        sy = P[:, 2] * math.cos(e) + yr * math.sin(e)
        dp = yr * math.cos(e) - P[:, 2] * math.sin(e)
        return np.column_stack([self.w / 2 + self.cx + xr * self.zoom, self.h / 2 + self.cy - sy * self.zoom, dp])

    def unproject(self, px: float, py: float, depth: float = 0.0) -> np.ndarray:
        """Пиксель + глубина → точка сцены."""
        a, e = math.radians(self.az), math.radians(self.el)
        xr = (px - self.w / 2 - self.cx) / self.zoom
        sy = -(py - self.h / 2 - self.cy) / self.zoom
        z = sy * math.cos(e) - depth * math.sin(e)
        yr = sy * math.sin(e) + depth * math.cos(e)
        return np.array([xr * math.cos(a) + yr * math.sin(a), -xr * math.sin(a) + yr * math.cos(a), z])

    def ray(self, px: float, py: float):
        o = self.unproject(px, py, 0.0)
        d = self.unproject(px, py, 1.0) - o
        return o, d / float(np.linalg.norm(d))

    def fit(self, pts: np.ndarray, margin: float = 0.85):
        if not len(pts):
            return
        P = self.project_many(np.asarray(pts, float))
        ex = max(float(np.ptp(P[:, 0])), 1e-6) / self.zoom
        ey = max(float(np.ptp(P[:, 1])), 1e-6) / self.zoom
        z = margin * min(self.w / ex, self.h / ey)
        self.zoom = z
        P = self.project_many(np.asarray(pts, float))
        self.cx -= (P[:, 0].min() + P[:, 0].max()) / 2 - (self.w / 2 + self.cx)
        self.cy -= (P[:, 1].min() + P[:, 1].max()) / 2 - (self.h / 2 + self.cy)

    def zoom_at(self, px: float, py: float, k: float):
        mx, my = px - self.w / 2, py - self.h / 2
        self.cx = mx - (mx - self.cx) * k
        self.cy = my - (my - self.cy) * k
        self.zoom *= k


# ------------------------------------------------------------------ привязки и перетаскивание по оси
def bbox_snaps(b) -> list:
    """Точки привязки габаритной коробки: 8 углов, 12 середин рёбер, 6 центров граней и центр — вспомогательные линии и рамки тоже «липнут»."""
    x0, y0, z0, x1, y1, z1 = b
    xs, ys, zs = (x0, (x0 + x1) / 2, x1), (y0, (y0 + y1) / 2, y1), (z0, (z0 + z1) / 2, z1)
    return [(x, y, z) for x in xs for y in ys for z in zs]


def snap_points(parts: list) -> np.ndarray:
    """3D-точки привязки: вершины и середины рёбер верхнего и нижнего контуров, центры граней, габаритные точки."""
    out = []
    for p in parts:
        x0, y0, z0, x1, y1, z1 = p.bbox()
        out += bbox_snaps(p.bbox())
        for z in (p.z0, p.z1):
            for lp in p.region:
                n = len(lp)
                m = (lp + np.roll(lp, -1, axis=0)) / 2
                out += [(q[0], q[1], z) for q in lp[:: max(1, n // 400)]] + [(q[0], q[1], z) for q in m[:: max(1, n // 400)]]
            out.append(((x0 + x1) / 2, (y0 + y1) / 2, z))
        for x in (x0, x1):
            for y in (y0, y1):
                out.append((x, y, (z0 + z1) / 2))
        for o in p.ops:
            zz = p.z0 if o.back else p.z1
            zf = zz + (o.depth if o.back else -o.depth)
            for lp in o.loops:
                out += [(q[0], q[1], zf) for q in lp[:: max(1, len(lp) // 100)]]
                c = lp.mean(axis=0)
                out.append((c[0], c[1], zf))
    return np.array(out, float) if out else np.zeros((0, 3))


def pick_snap(cam: Camera, pts: np.ndarray, px: float, py: float, tol: float = 14.0):
    """Ближайшая к курсору точка привязки в пределах tol пикселей (при равенстве — ближе к зрителю). -> (точка, расстояние) или None."""
    if not len(pts):
        return None
    P = cam.project_many(pts)
    d = np.hypot(P[:, 0] - px, P[:, 1] - py)
    ok = np.nonzero(d <= tol)[0]
    if not len(ok):
        return None
    k = ok[np.lexsort((P[ok, 2], np.round(d[ok], 0)))[0]]
    return pts[k].copy(), float(d[k])


def axis_param(origin, axis, ray_o, ray_d) -> float:
    """Параметр t точки origin + t·axis, ближайшей к лучу взгляда: перетаскивание узла вдоль оси."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    w0 = np.asarray(origin, float) - np.asarray(ray_o, float)
    b = float(a @ ray_d)
    den = 1.0 - b * b
    if den < 1e-9:
        return 0.0
    return float((b * float(ray_d @ w0) - float(a @ w0)) / den)


class BoxGizmo:
    """Габаритная рамка выбранного: 6 узлов в серединах граней (тянут одну сторону) и 8 угловых (рисуются, для ориентира)."""
    FACES = (("x0", (-1, 0, 0)), ("x1", (1, 0, 0)), ("y0", (0, -1, 0)), ("y1", (0, 1, 0)), ("z0", (0, 0, -1)), ("z1", (0, 0, 1)))

    def __init__(self, bbox):
        self.b = list(map(float, bbox))                  # x0 y0 z0 x1 y1 z1

    def corners(self) -> np.ndarray:
        x0, y0, z0, x1, y1, z1 = self.b
        return np.array([(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], float)

    def handles(self) -> dict:
        x0, y0, z0, x1, y1, z1 = self.b
        cx, cy, cz = (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2
        return {"x0": (x0, cy, cz), "x1": (x1, cy, cz), "y0": (cx, y0, cz), "y1": (cx, y1, cz), "z0": (cx, cy, z0), "z1": (cx, cy, z1)}

    @staticmethod
    def axis_of(name: str):
        return {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[name[0]]

    def pick(self, cam: Camera, px: float, py: float, tol: float = 12.0):
        best = None
        for k, p in self.handles().items():
            sx, sy, d = cam.project(p)
            r = math.hypot(sx - px, sy - py)
            if r <= tol and (best is None or r < best[1]):
                best = (k, r)
        return best[0] if best else None

    def set_face(self, name: str, value: float, min_size: float = 1.0):
        """Передвинуть грань; размер по оси не меньше min_size."""
        i = {"x": 0, "y": 1, "z": 2}[name[0]]
        if name[1] == "0":
            self.b[i] = min(value, self.b[i + 3] - min_size)
        else:
            self.b[i + 3] = max(value, self.b[i] + min_size)

    def size(self):
        return (self.b[3] - self.b[0], self.b[4] - self.b[1], self.b[5] - self.b[2])


# ------------------------------------------------------------------ разрез
def section(part: Part3D, axis: str, value: float) -> list:
    """Разрез детали плоскостью x=value (axis 'x', по горизонтали в разрезе идёт Y) или y=value (axis 'y', по горизонтали X).
    -> [(u0, u1, zlo, zhi, цвет)] — слои материала вдоль линии разреза: сплошной материал и «дно» выборок (цвет по типу)."""
    ix = 0 if axis == "x" else 1
    iu = 1 - ix
    spans = _spans(part.region, ix, iu, value)
    out = []
    for u0, u1 in spans:
        cuts = []
        for o in part.ops:
            for a, b in _spans(o.loops, ix, iu, value):
                lo, hi = max(a, u0), min(b, u1)
                if hi - lo > 1e-6:
                    cuts.append((lo, hi, o))
        cuts.sort(key=lambda c: c[0])
        us = sorted({u0, u1} | {c[0] for c in cuts} | {c[1] for c in cuts})
        for a, b in zip(us, us[1:]):
            if b - a < 1e-9:
                continue
            mid = (a + b) / 2
            zlo, zhi, col = part.z0, part.z1, COLORS["panel"]
            for lo, hi, o in cuts:
                if lo <= mid <= hi:
                    d = min(o.depth, part.thickness)
                    if o.back:
                        zlo = max(zlo, part.z0 + d)
                    else:
                        zhi = min(zhi, part.z1 - d)
                    col = o.color
            if zhi - zlo > 1e-9:
                out.append((a, b, zlo, zhi, col))
    return out


def _spans(loops: list, ix: int, iu: int, value: float) -> list:
    """Отрезки внутри области вдоль линии «координата ix = value» (чётно-нечётное правило): [(u0, u1)]."""
    us = []
    for lp in loops:
        lp = np.asarray(lp, float)
        a, b = lp, np.roll(lp, -1, axis=0)
        ca, cb = a[:, ix] - value, b[:, ix] - value
        m = (ca * cb < 0) | ((ca == 0) & (cb != 0))
        for p, q, s, t in zip(a[m], b[m], ca[m], cb[m]):
            k = s / (s - t)
            us.append(float(p[iu] + k * (q[iu] - p[iu])))
    us.sort()
    return [(us[i], us[i + 1]) for i in range(0, len(us) - 1, 2)]


# ------------------------------------------------------------------ растяжение детали рамкой
def scale_matrix(old, new) -> np.ndarray:
    """Матрица 3×3 (однородная, XY) растяжения габарита old → new (x0 y0 z0 x1 y1 z1); Z здесь не участвует."""
    sx = (new[3] - new[0]) / max(old[3] - old[0], 1e-9)
    sy = (new[4] - new[1]) / max(old[4] - old[1], 1e-9)
    return np.array([[sx, 0, new[0] - old[0] * sx], [0, sy, new[1] - old[1] * sy], [0, 0, 1.0]])


def scaled_part(part: Part3D, new) -> Part3D:
    """Копия детали с габаритом new: контуры и обработки растянуты по X/Y, толщина = новая высота (глубины обработок не меняются)."""
    old = part.bbox()
    M = scale_matrix(old, new)

    def tf(loops):
        return [np.asarray(lp, float) @ M[:2, :2].T + M[:2, 2] for lp in loops]
    ops = [Op3D(o.kind, o.depth, o.back, tf(o.loops), o.tool, o.layer, set(o.ids)) for o in part.ops]
    return Part3D(part.name, max(new[5] - new[2], 0.1), new[2], tf(part.region), ops, set(part.ids), part.layer)
