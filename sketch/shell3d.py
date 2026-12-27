"""Гнутая панель в 3D (без Qt): труба / конус / сектор. Ось Z; внутренний радиус снизу r0 и сверху r1 (со стороны канавок), высота,
угол сектора, толщина, остаток под канавкой. Канавки идут по образующим. Из параметров считаются: число канавок, развёртка
(прямоугольник у трубы, кольцевой сектор у конуса) с канавками, грани для 3D и узлы управления мышью.

Развёртка по нейтральному слою: радиус r_h = r + d + остаток/2 (d — глубина канавки). Конус: длина образующей L = √(H² + Δr_h²),
расстояние от вершины развёртки ρ = k·r_h, k = L/|Δr_h|, угол сектора φ = θ/k (длина дуги сохраняется)."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields

import numpy as np

from .model import Entity, tool_layer_name
from .scene3d import COLORS, Face, Op3D, Part3D, bbox_snaps

# Ориентиры для первого прикидочного расчёта (не гарантия — всегда делайте пробный образец).
# Источники: Woodsmith «The secrets of kerf bending» (массив ≈ 3 мм остатка; фанера — режем до предпоследнего слоя, наружный остаётся;
# шаг не меньше ≈ 6 мм), Fine Woodworking «Calculated kerfs» (шаг считается по радиусу, углу, ширине пропила, толщине и минимальному остатку).
MATERIAL_HINTS = {
    "Фанера (берёза)": 1.5,
    "МДФ": 2.0,
    "ДСП": 3.0,
    "Массив (мягкий)": 3.0,
    "Оргалит / ХДФ": 1.0,
}


@dataclass
class ShellParam:
    name: str = "Гнутая панель"
    r0: float = 150.0            # внутренний радиус снизу (z=0), со стороны канавок
    r1: float = 150.0            # внутренний радиус сверху (z=высота)
    height: float = 300.0
    angle: float = 90.0          # сектор, ° (360 — полная труба)
    thickness: float = 16.0
    residual: float = 1.5
    tool: str = ""
    tool_d: float = 3.0          # ширина канавки (диаметр прямой фрезы)
    pitch: float = 0.0           # шаг канавок по нейтральной дуге; 0 — автоматически (минимум канавок)
    margin_l: float = 0.0        # отступ без канавок в начале дуги (слева), мм по нейтральной линии; вдоль оси канавки идут насквозь
    margin_r: float = 0.0        # в конце дуги (справа)
    layers: str = "single"       # single | outer (вторая деталь снаружи: R + толщина) | inner (вторая внутри: R − толщина)
    layer_gap: float = 20.0
    cx: float = 0.0
    cy: float = 0.0
    z0: float = 0.0
    place: list = field(default_factory=lambda: [0.0] * 6)   # положение в сборке: [tx, ty, tz, rx, ry, rz]

    @property
    def two_layers(self) -> bool:
        return self.layers != "single"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "ShellParam":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})


def layer_offsets(sp: ShellParam) -> list:
    """Добавки к радиусам для каждой детали: основная (0) и при двойном слое наложенная — снаружи (+t) или внутри (−t)."""
    return {"single": [0.0], "outer": [0.0, sp.thickness], "inner": [0.0, -sp.thickness]}.get(sp.layers, [0.0])


def groove_fractions(pl: dict, n: int) -> list:
    """Положения канавок как доли длины дуги (0…1) с учётом отступов слева/справа (сами отступы — без канавок)."""
    a = pl["ml"] / pl["arc"]
    b = 1.0 - pl["mr"] / pl["arc"]
    return [a + (b - a) * (i + 0.5) / n for i in range(n)]


def plan(sp: ShellParam, off: float = 0.0) -> dict:
    """Число канавок, развёртка и предупреждения. off — добавка к радиусам (внешняя деталь двойного слоя: off = толщина)."""
    t, w = sp.thickness, max(sp.tool_d, 0.1)
    d = t - sp.residual
    warn = []
    if d <= 0.2 or sp.residual < 0.3:
        warn.append("остаток должен быть меньше толщины и не меньше 0,3 мм")
        d = max(d, 0.2)
    th = math.radians(max(min(sp.angle, 360.0), 1.0))
    phi_max = 2.0 * math.atan(w / (2.0 * d))
    if min(sp.r0, sp.r1) + off < 1.0:
        warn.append("внутренний слой не помещается: радиус меньше 1 мм")
    rh0 = max(sp.r0 + off, 1.0) + d + sp.residual / 2.0
    rh1 = max(sp.r1 + off, 1.0) + d + sp.residual / 2.0
    rm = (rh0 + rh1) / 2.0
    arc = rm * th
    ml, mr = max(sp.margin_l, 0.0), max(sp.margin_r, 0.0)
    use = arc - ml - mr
    if use < w + 1.0:
        warn.append("отступы слева и справа съели всю дугу — канавкам не осталось места")
        ml = mr = 0.0
        use = arc
    th_use = use / rm
    n = max(1, math.ceil(th_use / phi_max - 1e-9)) if sp.pitch <= 0 else max(1, round(use / sp.pitch))
    each = math.degrees(th_use) / n
    pitch = use / n
    dr = rh1 - rh0
    L = math.hypot(sp.height, dr)
    if each > math.degrees(phi_max) + 1e-6:
        warn.append(f"канавок мало: на канавку приходится {each:.1f}°, а смыкаются они на {math.degrees(phi_max):.1f}° — уменьшите шаг")
    if pitch < w + 1.0:
        warn.append(f"шаг канавок {pitch:.1f} мм почти равен ширине фрезы {w:g} мм — радиус слишком мал или остаток велик")
    if sp.residual > t * 0.35:
        warn.append("остаток больше трети толщины — гнуться будет плохо")
    info = {"ml": ml, "mr": mr, "arc": arc, "n": n, "pitch": pitch, "depth": d, "each_deg": each, "phi_deg": math.degrees(phi_max), "rh0": rh0, "rh1": rh1, "slant": L,
            "warn": warn, "cone": abs(dr) > 1e-6}
    if abs(dr) <= 1e-6:
        info.update(kind="rect", width=rh0 * th, length=sp.height)
    else:
        k = L / abs(dr)
        info.update(kind="sector", k=k, rho0=k * rh0, rho1=k * rh1, phi=th / k)
    return info


# ------------------------------------------------------------------ развёртка
def develop(sp: ShellParam, off: float = 0.0) -> dict:
    """Развёртка на плоскость: контур (замкнутая ломаная против часовой) и канавки (четырёхугольники) в системе развёртки, мм."""
    pl = plan(sp, off)
    n, w = pl["n"], max(sp.tool_d, 0.1)
    ext = w / 2.0 + 1.0
    grooves = []
    if pl["kind"] == "rect":
        W, H = pl["width"], sp.height
        outline = np.array([(0, 0), (W, 0), (W, H), (0, H)], float)
        ya, yb = -ext, H + ext                                       # канавка идёт насквозь — иначе деталь не согнуть
        for f in groove_fractions(pl, n):
            x = f * W
            grooves.append(np.array([(x - w / 2, ya), (x + w / 2, ya), (x + w / 2, yb), (x - w / 2, yb)], float))
    else:
        r_lo, r_hi = sorted((pl["rho0"], pl["rho1"]))
        phi = pl["phi"]
        steps = max(8, int(math.degrees(phi) / 2.0))
        ang = np.linspace(0, phi, steps + 1)
        outline = np.vstack([np.column_stack([r_hi * np.cos(ang), r_hi * np.sin(ang)]),
                             np.column_stack([r_lo * np.cos(ang[::-1]), r_lo * np.sin(ang[::-1])])])
        ra, rb = r_lo - ext, r_hi + ext
        for f in groove_fractions(pl, n):
            a = phi * f
            u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
            grooves.append(np.array([u * ra - v * w / 2, u * ra + v * w / 2, u * rb + v * w / 2, u * rb - v * w / 2]))
    pl["outline"], pl["grooves"] = outline, grooves
    return pl


def _groove_layer(sp: ShellParam, depth: float) -> str:
    return tool_layer_name("pocket", depth, 0.0, sp.tool) if sp.tool else f"NZ_{depth:g}"


def dev_entities(sp: ShellParam, x: float = 0.0, y: float = 0.0) -> tuple[list, dict]:
    """Развёртка(и) как объекты эскиза: контур FK_t (у конуса — с дугами) и канавки выборкой с глубиной. Деталь на станке — канавками вверх."""
    out: list = []
    infos = []
    offs = layer_offsets(sp)
    cursor = x
    for k, off in enumerate(offs):
        dv = develop(sp, off)
        infos.append(dv)
        allp = np.vstack([dv["outline"]] + dv["grooves"])
        mn = dv["outline"].min(axis=0)
        sh = np.array([cursor, y]) - mn
        pts = dv["outline"] + sh
        if dv["kind"] == "rect":
            out.append(Entity("poly", f"FK_{sp.thickness:g}", [tuple(map(float, p)) for p in pts], [0.0] * len(pts), True))
        else:
            out.append(Entity("poly", f"FK_{sp.thickness:g}", [tuple(map(float, p)) for p in pts], [0.0] * len(pts), True))
        lay = _groove_layer(sp, round(dv["depth"], 2))
        for g in dv["grooves"]:
            gp = g + sh
            out.append(Entity("poly", lay, [tuple(map(float, p)) for p in gp], [0.0] * 4, True))
        cursor += float(dv["outline"][:, 0].max() - dv["outline"][:, 0].min()) + sp.layer_gap
    info = dict(infos[0])
    info["layers"] = infos
    info["warn"] = sorted({wn for p in infos for wn in p["warn"]})
    return out, info


def dev_part3d(sp: ShellParam, off: float = 0.0) -> Part3D:
    """Развёртка как плоская деталь для 3D-вида: контур + канавки с лицевой стороны."""
    from .boolean import ccw
    dv = develop(sp, off)
    ops = [Op3D("pocket", dv["depth"], False, [ccw(g)], sp.tool, "", set()) for g in dv["grooves"]]
    return Part3D(sp.name + " (развёртка)", sp.thickness, 0.0, [ccw(dv["outline"])], ops, set(), "")


# ------------------------------------------------------------------ 3D: свёрнутая форма
def _r_in(sp: ShellParam, z: float, off: float = 0.0) -> float:
    return sp.r0 + off + (sp.r1 - sp.r0) * z / max(sp.height, 1e-9)


def _ring_pt(sp: ShellParam, r: float, a: float, z: float) -> tuple:
    return (sp.cx + r * math.cos(a), sp.cy + r * math.sin(a), sp.z0 + z)


def shell_faces(sp: ShellParam, pi: int = 0, off: float = 0.0, dz: float = 0.0) -> list:
    """Грани свёрнутой панели: наружная и внутренняя поверхности (с выемками канавок: дно и стенки цветом выборки), кромки и торцы.
    Канавки идут насквозь по высоте, поэтому торец (верх и низ) тоже показывает зубчатый профиль."""
    pl = plan(sp, off)
    th = math.radians(max(min(sp.angle, 360.0), 1.0))
    t, d, H = sp.thickness, pl["depth"], sp.height
    m = (sp.r1 - sp.r0) / max(H, 1e-9)
    nz = 1.0 / math.sqrt(1 + m * m)
    k_out = math.sqrt(1 + m * m)                                          # толщина по нормали → радиальная добавка
    spd = SimpleSpan(sp, th, pl)
    faces = []
    pocket_col = COLORS["pocket"]

    def quad(pts, col, kind, normal, edge=True):
        n = np.asarray(normal, float)
        ln = float(np.linalg.norm(n)) or 1.0
        faces.append(Face([np.array(pts, float)], col, kind, pi, tuple(n / ln), edge))

    def r_at(z, extra):
        return max(_r_in(sp, z, off), 1.0) + extra

    base = max(4, int(math.degrees(th) / 3.0))
    for k in range(base):                                                  # наружная поверхность — ровная, без швов у канавок
        a0, a1 = th * k / base, th * (k + 1) / base
        am = (a0 + a1) / 2
        quad([_ring_pt(sp, r_at(0.0, t * k_out), a0, dz), _ring_pt(sp, r_at(0.0, t * k_out), a1, dz),
              _ring_pt(sp, r_at(H, t * k_out), a1, H + dz), _ring_pt(sp, r_at(H, t * k_out), a0, H + dz)],
             COLORS["panel"], "wall", (math.cos(am) * nz, math.sin(am) * nz, -m * nz), False)
    for a0, a1 in zip(*(lambda b: (b[:-1], b[1:]))(spd.breaks(th))):       # внутренняя: поверхность или дно канавки; торцы с зубцами
        am = (a0 + a1) / 2
        g = spd.in_groove(am)
        rin = r_at(0.0, d * k_out) if g else r_at(0.0, 0.0)
        rin1 = r_at(H, d * k_out) if g else r_at(H, 0.0)
        quad([_ring_pt(sp, rin, a0, dz), _ring_pt(sp, rin, a1, dz), _ring_pt(sp, rin1, a1, H + dz), _ring_pt(sp, rin1, a0, H + dz)],
             pocket_col if g else COLORS["panel"], "wall", (-math.cos(am) * nz, -math.sin(am) * nz, m * nz), not g)
        for z, sg in ((0.0, -1.0), (H, 1.0)):
            ri = r_at(z, d * k_out) if g else r_at(z, 0.0)
            quad([_ring_pt(sp, ri, a0, z + dz), _ring_pt(sp, ri, a1, z + dz), _ring_pt(sp, r_at(z, t * k_out), a1, z + dz),
                  _ring_pt(sp, r_at(z, t * k_out), a0, z + dz)], COLORS["wall"], "top" if sg > 0 else "bottom", (0, 0, sg))
    if th < 2 * math.pi - 1e-6:                                            # боковые торцы сектора
        for a, sg in ((0.0, -1.0), (th, 1.0)):
            nrm = (-math.sin(a) * sg, math.cos(a) * sg, 0.0)
            quad([_ring_pt(sp, r_at(0.0, 0.0), a, dz), _ring_pt(sp, r_at(0.0, t * k_out), a, dz),
                  _ring_pt(sp, r_at(H, t * k_out), a, H + dz), _ring_pt(sp, r_at(H, 0.0), a, H + dz)], COLORS["wall"], "wall", nrm)
    for (g0, g1) in spd.grooves():                                         # стенки канавок
        for a, sg in ((g0, 1.0), (g1, -1.0)):
            nrm = (-math.sin(a) * sg, math.cos(a) * sg, 0.0)
            quad([_ring_pt(sp, r_at(0.0, 0.0), a, dz), _ring_pt(sp, r_at(0.0, d * k_out), a, dz),
                  _ring_pt(sp, r_at(H, d * k_out), a, H + dz), _ring_pt(sp, r_at(H, 0.0), a, H + dz)], COLORS["wall"], "wall", nrm)
    return faces


class SimpleSpan:
    """Угловые интервалы канавок на свёрнутой панели (середина — по образующей, ширина — угловая на нейтральном радиусе)."""

    def __init__(self, sp: ShellParam, th: float, pl: dict):
        rm = (pl["rh0"] + pl["rh1"]) / 2
        half = (max(sp.tool_d, 0.1) / 2) / max(rm, 1e-6)
        self.iv = [(th * f - half, th * f + half) for f in groove_fractions(pl, pl["n"])]
        self.th = th

    def grooves(self):
        return self.iv

    def breaks(self, th: float) -> list:
        base = max(4, int(math.degrees(th) / 4.0))
        pts = {th * k / base for k in range(base + 1)}
        for a, b in self.iv:
            pts |= {min(max(a, 0.0), th), min(max(b, 0.0), th)}
        return sorted(pts)

    def in_groove(self, a: float) -> bool:
        return any(lo <= a <= hi for lo, hi in self.iv)


def shell_bbox(sp: ShellParam, off: float = 0.0) -> tuple:
    th = math.radians(max(min(sp.angle, 360.0), 1.0))
    ro = max(max(sp.r0, sp.r1) + off, 1.0) + sp.thickness * math.sqrt(1 + ((sp.r1 - sp.r0) / max(sp.height, 1e-9)) ** 2)
    angs = np.linspace(0, th, 73)
    xs, ys = np.cos(angs) * ro, np.sin(angs) * ro
    ri = max(min(sp.r0, sp.r1) + off, 1.0)
    xs = np.r_[xs, np.cos(angs) * ri]
    ys = np.r_[ys, np.sin(angs) * ri]
    return (sp.cx + float(xs.min()), sp.cy + float(ys.min()), sp.z0, sp.cx + float(xs.max()), sp.cy + float(ys.max()), sp.z0 + sp.height)


def shell_snaps(sp: ShellParam) -> np.ndarray:
    th = math.radians(max(min(sp.angle, 360.0), 1.0))
    pts = []
    for a in (0.0, th / 2, th):
        for z, r in ((0.0, sp.r0), (sp.height, sp.r1)):
            for rr in (r, r + sp.thickness):
                pts.append(_ring_pt(sp, rr, a, z))
    pts.append((sp.cx, sp.cy, sp.z0))
    pts.append((sp.cx, sp.cy, sp.z0 + sp.height))
    pts.append((sp.cx, sp.cy, sp.z0 + sp.height / 2))
    pts += bbox_snaps(shell_bbox(sp, max(layer_offsets(sp)) if sp.layers == "outer" else 0.0))
    return np.array(pts, float)


# ------------------------------------------------------------------ узлы управления мышью
HANDLES = ("r0", "r1", "h", "ang")


def handle_points(sp: ShellParam) -> dict:
    th = math.radians(max(min(sp.angle, 360.0), 1.0))
    return {"r0": _ring_pt(sp, sp.r0, 0.0, 0.0), "r1": _ring_pt(sp, sp.r1, 0.0, sp.height),
            "h": (sp.cx, sp.cy, sp.z0 + sp.height), "ang": _ring_pt(sp, sp.r1 + sp.thickness / 2, th, sp.height)}


def drag(sp: ShellParam, name: str, ray_o, ray_d, start: dict) -> ShellParam:
    """Новые параметры при перетаскивании узла name лучом (ray_o, ray_d). start — параметры в начале перетаскивания (dict)."""
    from .scene3d import axis_param
    s0 = ShellParam.from_dict(start)
    out = ShellParam.from_dict(start)
    hp = handle_points(s0)[name]
    if name in ("r0", "r1"):
        t = axis_param(hp, (1, 0, 0), ray_o, ray_d)
        v = max(1.0, (s0.r0 if name == "r0" else s0.r1) + t)
        setattr(out, name, v)
    elif name == "h":
        t = axis_param(hp, (0, 0, 1), ray_o, ray_d)
        out.height = max(5.0, s0.height + t)
    else:
        z = s0.z0 + s0.height
        if abs(ray_d[2]) > 1e-9:
            s = (z - ray_o[2]) / ray_d[2]
            p = np.asarray(ray_o) + s * np.asarray(ray_d)
            a = math.degrees(math.atan2(p[1] - s0.cy, p[0] - s0.cx)) % 360.0
            cur = s0.angle
            if a < 1.0 and cur > 180:                                     # переход через 360°
                a = 360.0
            out.angle = max(5.0, min(360.0, a))
    return out


def from_circles(r_bottom: float, r_top: float, height: float, thickness: float, cx: float = 0.0, cy: float = 0.0, angle: float = 360.0) -> ShellParam:
    """Панель по двум торцам (дно и крышка): внутренний радиус панели = радиус торца."""
    return ShellParam(r0=max(r_bottom, 1.0), r1=max(r_top, 1.0), height=height, angle=angle, thickness=thickness, cx=cx, cy=cy)
