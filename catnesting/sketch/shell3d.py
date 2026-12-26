"""Гнутая панель в 3D (без Qt): труба / конус / сектор. Ось Z; внутренний радиус снизу r0 и сверху r1 (со стороны канавок), высота,
угол сектора, толщина, остаток под канавкой. Канавки идут по образующим. Из параметров считаются: число канавок, развёртка
(прямоугольник у трубы, кольцевой сектор у конуса) с канавками, грани для 3D и узлы управления мышью.

Развёртка по нейтральному слою: радиус r_h = r + d + остаток/2 (d — глубина канавки). Конус: длина образующей L = √(H² + Δr_h²),
расстояние от вершины развёртки ρ = k·r_h, k = L/|Δr_h|, угол сектора φ = θ/k (длина дуги сохраняется)."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

import numpy as np

from .model import Entity, tool_layer_name
from .scene3d import COLORS, Face, Op3D, Part3D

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
    margin_a: float = 0.0        # отступ канавок от нижней кромки (0 — канавка выходит за кромку)
    margin_b: float = 0.0        # от верхней
    two_layers: bool = False     # вторая (наружная) деталь: радиусы + толщина
    layer_gap: float = 20.0
    cx: float = 0.0
    cy: float = 0.0
    z0: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "ShellParam":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})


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
    rh0 = sp.r0 + off + d + sp.residual / 2.0
    rh1 = sp.r1 + off + d + sp.residual / 2.0
    rm = (rh0 + rh1) / 2.0
    arc = rm * th
    n = max(1, math.ceil(th / phi_max - 1e-9)) if sp.pitch <= 0 else max(1, round(arc / sp.pitch))
    each = math.degrees(th) / n
    pitch = arc / n
    dr = rh1 - rh0
    L = math.hypot(sp.height, dr)
    if each > math.degrees(phi_max) + 1e-6:
        warn.append(f"канавок мало: на канавку приходится {each:.1f}°, а смыкаются они на {math.degrees(phi_max):.1f}° — уменьшите шаг")
    if pitch < w + 1.0:
        warn.append(f"шаг канавок {pitch:.1f} мм почти равен ширине фрезы {w:g} мм — радиус слишком мал или остаток велик")
    if sp.residual > t * 0.35:
        warn.append("остаток больше трети толщины — гнуться будет плохо")
    info = {"n": n, "pitch": pitch, "depth": d, "each_deg": each, "phi_deg": math.degrees(phi_max), "rh0": rh0, "rh1": rh1, "slant": L,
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
        ya = sp.margin_a if sp.margin_a > 0 else -ext
        yb = H - sp.margin_b if sp.margin_b > 0 else H + ext
        for i in range(n):
            x = (i + 0.5) * W / n
            grooves.append(np.array([(x - w / 2, ya), (x + w / 2, ya), (x + w / 2, yb), (x - w / 2, yb)], float))
    else:
        r_lo, r_hi = sorted((pl["rho0"], pl["rho1"]))
        lo_is_bottom = pl["rho0"] <= pl["rho1"]
        phi = pl["phi"]
        m_lo, m_hi = (sp.margin_a, sp.margin_b) if lo_is_bottom else (sp.margin_b, sp.margin_a)
        steps = max(8, int(math.degrees(phi) / 2.0))
        ang = np.linspace(0, phi, steps + 1)
        outline = np.vstack([np.column_stack([r_hi * np.cos(ang), r_hi * np.sin(ang)]),
                             np.column_stack([r_lo * np.cos(ang[::-1]), r_lo * np.sin(ang[::-1])])])
        ra = r_lo + m_lo if m_lo > 0 else r_lo - ext
        rb = r_hi - m_hi if m_hi > 0 else r_hi + ext
        for i in range(n):
            a = phi * (i + 0.5) / n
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
    offs = [0.0] + ([sp.thickness] if sp.two_layers else [])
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
    """Грани свёрнутой панели: внутренняя и наружная поверхности (с выемками канавок: дно и стенки цветом выборки), торцы и кромки."""
    pl = plan(sp, off)
    th = math.radians(max(min(sp.angle, 360.0), 1.0))
    t, d, H = sp.thickness, pl["depth"], sp.height
    m = (sp.r1 - sp.r0) / max(H, 1e-9)
    nz = 1.0 / math.sqrt(1 + m * m)
    k_out = math.sqrt(1 + m * m)                                          # толщина по нормали → радиальная добавка
    spd = SimpleSpan(sp, th, pl["n"], d, H)
    angs = spd.breaks(th)
    zs = [0.0, H]
    za = sp.margin_a if sp.margin_a > 0 else 0.0
    zb = H - sp.margin_b if sp.margin_b > 0 else H
    zs = sorted({0.0, H, min(max(za, 0.0), H), min(max(zb, 0.0), H)})
    faces = []
    pocket_col = COLORS["pocket"]

    def quad(pts, col, kind, normal):
        n = np.asarray(normal, float)
        ln = float(np.linalg.norm(n)) or 1.0
        faces.append(Face([np.array(pts, float)], col, kind, pi, tuple(n / ln)))

    def r_at(z, extra):
        return _r_in(sp, z, off) + extra

    for (a0, a1) in zip(angs[:-1], angs[1:]):
        am = (a0 + a1) / 2
        in_g = spd.in_groove(am)
        for (z0_, z1_) in zip(zs[:-1], zs[1:]):
            zm = (z0_ + z1_) / 2
            grooved = in_g and (za <= zm <= zb)
            ri0, ri1 = r_at(z0_, 0.0), r_at(z1_, 0.0)
            ro0, ro1 = r_at(z0_, t * k_out), r_at(z1_, t * k_out)
            # наружная поверхность
            quad([_ring_pt(sp, ro0, a0, z0_ + dz), _ring_pt(sp, ro0, a1, z0_ + dz), _ring_pt(sp, ro1, a1, z1_ + dz), _ring_pt(sp, ro1, a0, z1_ + dz)],
                 COLORS["panel"], "wall", (math.cos(am) * nz, math.sin(am) * nz, -m * nz))
            # внутренняя: либо поверхность, либо дно канавки
            if grooved:
                f0, f1 = r_at(z0_, d * k_out), r_at(z1_, d * k_out)
                quad([_ring_pt(sp, f0, a0, z0_ + dz), _ring_pt(sp, f0, a1, z0_ + dz), _ring_pt(sp, f1, a1, z1_ + dz), _ring_pt(sp, f1, a0, z1_ + dz)],
                     pocket_col, "wall", (-math.cos(am) * nz, -math.sin(am) * nz, m * nz))
            else:
                quad([_ring_pt(sp, ri0, a0, z0_ + dz), _ring_pt(sp, ri0, a1, z0_ + dz), _ring_pt(sp, ri1, a1, z1_ + dz), _ring_pt(sp, ri1, a0, z1_ + dz)],
                     COLORS["panel"], "wall", (-math.cos(am) * nz, -math.sin(am) * nz, m * nz))
        # торцы по кольцу: верх и низ
        for z, sg in ((0.0, -1.0), (H, 1.0)):
            quad([_ring_pt(sp, r_at(z, 0.0), a0, z + dz), _ring_pt(sp, r_at(z, 0.0), a1, z + dz),
                  _ring_pt(sp, r_at(z, t * k_out), a1, z + dz), _ring_pt(sp, r_at(z, t * k_out), a0, z + dz)],
                 COLORS["wall"], "top" if sg > 0 else "bottom", (0, 0, sg))
    # боковые торцы сектора и стенки канавок
    if th < 2 * math.pi - 1e-6:
        for a, sg in ((0.0, -1.0), (th, 1.0)):
            nrm = (-math.sin(a) * sg, math.cos(a) * sg, 0.0)
            quad([_ring_pt(sp, r_at(0.0, 0.0), a, dz), _ring_pt(sp, r_at(0.0, t * k_out), a, dz),
                  _ring_pt(sp, r_at(H, t * k_out), a, H + dz), _ring_pt(sp, r_at(H, 0.0), a, H + dz)], COLORS["wall"], "wall", nrm)
    for (g0, g1) in spd.grooves():
        for a, sg in ((g0, 1.0), (g1, -1.0)):
            nrm = (-math.sin(a) * sg, math.cos(a) * sg, 0.0)
            quad([_ring_pt(sp, r_at(za, 0.0), a, za + dz), _ring_pt(sp, r_at(za, d * k_out), a, za + dz),
                  _ring_pt(sp, r_at(zb, d * k_out), a, zb + dz), _ring_pt(sp, r_at(zb, 0.0), a, zb + dz)], COLORS["wall"], "wall", nrm)
    return faces


class SimpleSpan:
    """Угловые интервалы канавок на свёрнутой панели (середина канавки — по образующей, ширина — угловая на нейтральном радиусе)."""

    def __init__(self, sp: ShellParam, th: float, n: int, d: float, H: float):
        rm = (sp.r0 + sp.r1) / 2 + d + sp.residual / 2
        half = (max(sp.tool_d, 0.1) / 2) / max(rm, 1e-6)
        self.iv = [(th * (i + 0.5) / n - half, th * (i + 0.5) / n + half) for i in range(n)]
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
    ro = max(sp.r0, sp.r1) + off + sp.thickness * math.sqrt(1 + ((sp.r1 - sp.r0) / max(sp.height, 1e-9)) ** 2)
    angs = np.linspace(0, th, 73)
    xs, ys = np.cos(angs) * ro, np.sin(angs) * ro
    ri = min(sp.r0, sp.r1) + off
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
