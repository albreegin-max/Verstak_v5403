"""Операции эскиза без Qt: эллипс, обрезка по границе, сопряжение (скругление/фаска).

Всё работает с `Entity` и возвращает новые объекты — вставку в эскиз и отмену делает вызывающий код.
Граница для обрезки — любые полилинии (контуры объектов и вспомогательные линии)."""
from __future__ import annotations

import copy
import math

import numpy as np

from . import path as bzpath
from .model import Entity

KAPPA = 0.5522847498307936
BIG = 1e6
EPS = 1e-7


# ------------------------------------------------------------------ эллипс
def ellipse_entity(p0, p1, layer="0", from_center=False, circle=False) -> Entity | None:
    """Эллипс по габаритной рамке: замкнутая кривая из 4 узлов. from_center — p0 центр; circle — равные оси."""
    x0, y0 = float(p0[0]), float(p0[1])
    dx, dy = float(p1[0]) - x0, float(p1[1]) - y0
    if circle:
        m = max(abs(dx), abs(dy))
        dx, dy = math.copysign(m, dx or 1.0), math.copysign(m, dy or 1.0)
    if from_center:
        cx, cy, rx, ry = x0, y0, abs(dx), abs(dy)
    else:
        cx, cy, rx, ry = x0 + dx / 2, y0 + dy / 2, abs(dx) / 2, abs(dy) / 2
    if rx < 1e-6 or ry < 1e-6:
        return None
    return ellipse_from_center(cx, cy, rx, ry, layer)


def ellipse_from_center(cx, cy, rx, ry, layer="0") -> Entity:
    kx, ky = KAPPA * rx, KAPPA * ry
    nodes = [bzpath.BNode((cx + rx, cy), a=(cx + rx, cy - ky), b=(cx + rx, cy + ky), t=bzpath.SMOOTH),
             bzpath.BNode((cx, cy + ry), a=(cx + kx, cy + ry), b=(cx - kx, cy + ry), t=bzpath.SMOOTH),
             bzpath.BNode((cx - rx, cy), a=(cx - rx, cy + ky), b=(cx - rx, cy - ky), t=bzpath.SMOOTH),
             bzpath.BNode((cx, cy - ry), a=(cx - kx, cy - ry), b=(cx + kx, cy - ry), t=bzpath.SMOOTH)]
    e = Entity("path", layer, [], [], True)
    e.bz = nodes
    return e


# ------------------------------------------------------------------ границы
def guide_polys(guides) -> list:
    """Вспомогательные линии -> длинные отрезки (для обрезки и сопряжения)."""
    out = []
    for g in guides:
        if g[0] == "h":
            out.append((np.array([(-BIG, g[1]), (BIG, g[1])], float), False))
        elif g[0] == "v":
            out.append((np.array([(g[1], -BIG), (g[1], BIG)], float), False))
        else:
            a, b = np.asarray(g[1], float), np.asarray(g[2], float)
            d = b - a
            n = float(np.hypot(*d))
            if n > 1e-9:
                d = d / n * BIG
                out.append((np.array([a - d, a + d], float), False))
    return out


def entity_poly(e: Entity, tol=0.05):
    o = e.outline(tol)
    return (np.asarray(o, float), e.is_closed()) if len(o) >= 2 else None


def boundary_polys(entities, guides=(), skip_id=None) -> list:
    out = []
    for e in entities:
        if e.id == skip_id:
            continue
        p = entity_poly(e)
        if p:
            out.append(p)
    return out + guide_polys(guides)


def _edges(P, closed):
    P = np.asarray(P, float)
    return (P, np.roll(P, -1, axis=0)) if closed else (P[:-1], P[1:])


def seg_cross(A0, A1, B0, B1):
    d1, d2 = A1 - A0, B1 - B0
    den = d1[:, None, 0] * d2[None, :, 1] - d1[:, None, 1] * d2[None, :, 0]
    w = B0[None] - A0[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        ta = (w[..., 0] * d2[None, :, 1] - w[..., 1] * d2[None, :, 0]) / den
        tb = (w[..., 0] * d1[:, None, 1] - w[..., 1] * d1[:, None, 0]) / den
    ok = (np.abs(den) > 1e-12) & (ta >= -1e-9) & (ta <= 1 + 1e-9) & (tb >= -1e-9) & (tb <= 1 + 1e-9)
    return ta, tb, ok


def poly_cross_params(P, closed, bounds) -> list:
    """Позиции s = индекс_звена + t, где полилиния P пересекает любую из границ."""
    A0, A1 = _edges(P, closed)
    res = []
    for Q, qc in bounds:
        if len(Q) < 2:
            continue
        B0, B1 = _edges(Q, qc)
        ta, _, ok = seg_cross(A0, A1, B0, B1)
        for i, j in zip(*np.nonzero(ok)):
            res.append(float(i + min(max(ta[i, j], 0.0), 1.0)))
    return _uniq(sorted(res))


def _uniq(vals, tol=1e-6):
    out = []
    for v in vals:
        if not out or v - out[-1] > tol:
            out.append(v)
    return out


def _nearest_param(P, closed, x, y) -> float:
    A0, A1 = _edges(P, closed)
    ab = A1 - A0
    L2 = np.maximum((ab ** 2).sum(1), 1e-12)
    t = np.clip(((np.array([x, y]) - A0) * ab).sum(1) / L2, 0, 1)
    proj = A0 + t[:, None] * ab
    d = np.hypot(proj[:, 0] - x, proj[:, 1] - y)
    i = int(d.argmin())
    return float(i + t[i])


def _pt_at(P, closed, s):
    n = len(P)
    i = int(math.floor(s + 1e-12))
    f = s - i
    if not closed:
        i = min(max(i, 0), n - 2)
        f = s - i
    a, b = P[i % n], P[(i + 1) % n]
    return a + f * (b - a)


def _sub(P, closed, sa, sb):
    """Участок полилинии между позициями sa < sb (для замкнутой sb может быть > n)."""
    n = len(P)
    pts = [_pt_at(P, closed, sa)]
    k = int(math.floor(sa + 1e-9)) + 1
    while k < sb - 1e-9:
        pts.append(P[k % n])
        k += 1
    pts.append(_pt_at(P, closed, sb))
    out = [pts[0]]
    for p in pts[1:]:
        if float(np.hypot(*(p - out[-1]))) > 1e-6:
            out.append(p)
    return np.array(out)


def _clone(e: Entity) -> Entity:
    c = copy.deepcopy(e)
    c.id = 0
    return c


def _poly_piece(src: Entity, pts) -> Entity | None:
    if len(pts) < 2:
        return None
    c = _clone(src)
    c.bz, c.bulges, c.r, c.closed = [], [], 0.0, False
    if len(pts) == 2:
        c.kind, c.pts = "line", [tuple(map(float, p)) for p in pts]
    else:
        c.kind, c.pts, c.bulges = "poly", [tuple(map(float, p)) for p in pts], [0.0] * len(pts)
    return c


# ------------------------------------------------------------------ обрезка
def _circle_hits(c, R, bounds) -> list:
    """Углы (градусы 0..360), где окружность пересекает границы."""
    res = []
    c = np.asarray(c, float)
    for Q, qc in bounds:
        if len(Q) < 2:
            continue
        B0, B1 = _edges(Q, qc)
        d = B1 - B0
        f = B0 - c
        a = (d ** 2).sum(1)
        b = 2 * (f * d).sum(1)
        cc = (f ** 2).sum(1) - R * R
        disc = b * b - 4 * a * cc
        for i in np.nonzero((disc >= 0) & (a > 1e-12))[0]:
            sq = math.sqrt(disc[i])
            for t in ((-b[i] - sq) / (2 * a[i]), (-b[i] + sq) / (2 * a[i])):
                if -1e-9 <= t <= 1 + 1e-9:
                    p = B0[i] + t * d[i]
                    res.append(math.degrees(math.atan2(p[1] - c[1], p[0] - c[0])) % 360.0)
    return _uniq(sorted(res), 1e-5)


def trim(e: Entity, click, bounds) -> list | None:
    """Убрать кусок объекта `e` под кликом до ближайших пересечений с границами.
    Возвращает список оставшихся новых объектов (может быть пустым) или None, если резать нечего."""
    x, y = float(click[0]), float(click[1])
    if e.kind in ("circle", "arc"):
        return _trim_round(e, x, y, bounds)
    p = entity_poly(e, 0.02) if e.kind in ("path",) else entity_poly(e)
    if not p:
        return None
    P, closed = p
    ss = poly_cross_params(P, closed, bounds)
    n = len(P)
    sc = _nearest_param(P, closed, x, y)
    # пересечения ровно в конце открытой линии ничего не режут
    if not closed:
        ss = [s for s in ss if 1e-6 < s < n - 1 - 1e-6]
        if not ss:
            return None
        lo = max([s for s in ss if s <= sc] or [None], key=lambda v: -1 if v is None else v)
        hi = min([s for s in ss if s > sc] or [None], key=lambda v: 1e18 if v is None else v)
        out = []
        if lo is not None:
            out.append(_poly_piece(e, _sub(P, False, 0.0, lo)))
        if hi is not None:
            out.append(_poly_piece(e, _sub(P, False, hi, float(n - 1))))
        return [o for o in out if o]
    if len(ss) < 2:
        return None
    below = [s for s in ss if s <= sc]
    above = [s for s in ss if s > sc]
    lo = below[-1] if below else ss[-1] - n
    hi = above[0] if above else ss[0] + n
    pts = _sub(P, True, hi, lo + n)
    o = _poly_piece(e, pts)
    return [o] if o else []


def _trim_round(e: Entity, x, y, bounds):
    c = np.asarray(e.pts[0], float)
    R = float(e.r)
    hits = _circle_hits(c, R, bounds)
    ac = math.degrees(math.atan2(y - c[1], x - c[0])) % 360.0

    def arc(a0, a1):
        if (a1 - a0) % 360.0 < 1e-6:
            return None
        k = _clone(e)
        k.kind, k.pts, k.r, k.a0, k.a1, k.closed = "arc", [tuple(c)], R, a0 % 360.0, a1 % 360.0, False
        return k

    if e.kind == "circle":
        if len(hits) < 2:
            return None
        below = [a for a in hits if a <= ac]
        above = [a for a in hits if a > ac]
        lo = below[-1] if below else hits[-1]
        hi = above[0] if above else hits[0]
        k = arc(hi, lo)
        return [k] if k else []
    sweep = (e.a1 - e.a0) % 360.0 or 360.0
    rel = lambda a: (a - e.a0) % 360.0
    hs = [rel(a) for a in hits if 1e-5 < rel(a) < sweep - 1e-5]
    hs = sorted(hs)
    if not hs:
        return None
    rc = rel(ac)
    lo = max([h for h in hs if h <= rc] or [None], key=lambda v: -1 if v is None else v)
    hi = min([h for h in hs if h > rc] or [None], key=lambda v: 1e18 if v is None else v)
    out = []
    if lo is not None:
        out.append(arc(e.a0, e.a0 + lo))
    if hi is not None:
        out.append(arc(e.a0 + hi, e.a0 + sweep))
    return [o for o in out if o]


# ------------------------------------------------------------------ сопряжение двух объектов
def _prim(e: Entity):
    """Линия или дуга -> ('l', p0, p1) | ('c', centre, R, a0, a1)."""
    if e.kind == "line":
        return ("l", np.asarray(e.pts[0], float), np.asarray(e.pts[1], float))
    if e.kind == "arc":
        return ("c", np.asarray(e.pts[0], float), float(e.r), e.a0, e.a1)
    return None


def _offset_curves(pr, r):
    """Параллельные кривые на расстоянии r: список ('l', точка, направление) / ('c', центр, радиус)."""
    if pr[0] == "l":
        d = pr[2] - pr[1]
        d = d / float(np.hypot(*d))
        nrm = np.array([-d[1], d[0]])
        return [("l", pr[1] + nrm * r, d), ("l", pr[1] - nrm * r, d)]
    out = [("c", pr[1], pr[2] + r)]
    if pr[2] - r > 1e-9:
        out.append(("c", pr[1], pr[2] - r))
    return out


def _ix(a, b):
    """Пересечения двух кривых из _offset_curves -> список точек."""
    if a[0] == "l" and b[0] == "l":
        den = a[2][0] * b[2][1] - a[2][1] * b[2][0]
        if abs(den) < 1e-12:
            return []
        w = b[1] - a[1]
        t = (w[0] * b[2][1] - w[1] * b[2][0]) / den
        return [a[1] + t * a[2]]
    if a[0] == "c" and b[0] == "l":
        a, b = b, a
    if a[0] == "l":                                    # прямая и окружность
        d, f = a[2], a[1] - b[1]
        B = 2 * float(f @ d)
        C = float(f @ f) - b[2] ** 2
        disc = B * B - 4 * C
        if disc < 0:
            return []
        sq = math.sqrt(disc)
        return [a[1] + t * d for t in ((-B - sq) / 2, (-B + sq) / 2)]
    d = b[1] - a[1]                                    # две окружности
    L = float(np.hypot(*d))
    if L < 1e-12 or L > a[2] + b[2] + 1e-9 or L < abs(a[2] - b[2]) - 1e-9:
        return []
    x = (L * L + a[2] ** 2 - b[2] ** 2) / (2 * L)
    h = math.sqrt(max(a[2] ** 2 - x * x, 0.0))
    u = d / L
    m = a[1] + u * x
    nv = np.array([-u[1], u[0]])
    return [m + nv * h, m - nv * h]


def _foot(pr, c):
    """Основание перпендикуляра из точки c на линию/окружность."""
    if pr[0] == "l":
        d = pr[2] - pr[1]
        d = d / float(np.hypot(*d))
        return pr[1] + d * float((c - pr[1]) @ d)
    v = c - pr[1]
    n = float(np.hypot(*v))
    return pr[1] + (v / n if n > 1e-12 else np.array([1.0, 0.0])) * pr[2]


def _on_arc_side(pr, T, click):
    """Для линии: параметр вдоль неё; для дуги: угол от центра."""
    if pr[0] == "l":
        d = pr[2] - pr[1]
        d = d / float(np.hypot(*d))
        return float((T - pr[1]) @ d), float((click - pr[1]) @ d)
    ang = lambda p: math.degrees(math.atan2(p[1] - pr[1][1], p[0] - pr[1][0]))
    return ang(T), ang(click)


def _trim_to(e: Entity, pr, T, click) -> Entity:
    """Оставить часть объекта со стороны клика до точки касания T (при необходимости — продлить)."""
    k = _clone(e)
    if pr[0] == "l":
        t_T, t_c = _on_arc_side(pr, T, click)
        d = pr[2] - pr[1]
        # конец, лежащий со стороны клика, остаётся; второй конец заменяется точкой касания
        if t_c < t_T:
            k.pts = [tuple(pr[1]), tuple(T)]
        else:
            k.pts = [tuple(T), tuple(pr[2])]
        return k
    c = pr[1]
    aT = math.degrees(math.atan2(T[1] - c[1], T[0] - c[0]))
    sweep = (pr[4] - pr[3]) % 360.0 or 360.0
    tr = (aT - pr[3]) % 360.0
    if tr > sweep and (360.0 - tr) < (tr - sweep):      # точка касания за началом дуги
        tr -= 360.0
    rc = (math.degrees(math.atan2(click[1] - c[1], click[0] - c[0])) - pr[3]) % 360.0
    if rc < tr:
        k.a0, k.a1 = pr[3], aT % 360.0
    else:
        k.a0, k.a1 = aT % 360.0, pr[4]
    return k


def fillet_pair(e1: Entity, e2: Entity, r: float, c1, c2) -> list | None:
    """Скругление радиусом r между двумя линиями/дугами. Клики c1, c2 показывают оставляемые стороны.
    Возвращает [e1', e2', дуга] (новые объекты) или None."""
    p1, p2 = _prim(e1), _prim(e2)
    if p1 is None or p2 is None or r <= 1e-9:
        return None
    c1, c2 = np.asarray(c1, float), np.asarray(c2, float)
    best, bc = None, 1e18
    for o1 in _offset_curves(p1, r):
        for o2 in _offset_curves(p2, r):
            for C in _ix(o1, o2):
                T1, T2 = _foot(p1, C), _foot(p2, C)
                score = float(np.hypot(*(T1 - c1))) + float(np.hypot(*(T2 - c2)))
                if score < bc:
                    best, bc = (C, T1, T2), score
    if best is None:
        return None
    C, T1, T2 = best
    n1, n2 = _trim_to(e1, p1, T1, c1), _trim_to(e2, p2, T2, c2)
    a1 = math.degrees(math.atan2(T1[1] - C[1], T1[0] - C[0])) % 360.0
    a2 = math.degrees(math.atan2(T2[1] - C[1], T2[0] - C[0])) % 360.0
    if (a2 - a1) % 360.0 > 180.0:
        a1, a2 = a2, a1                                # короткая дуга
    if (a2 - a1) % 360.0 < 1e-6:
        return None
    arc = _clone(e1)
    arc.kind, arc.pts, arc.r, arc.a0, arc.a1, arc.closed, arc.bulges, arc.bz = "arc", [tuple(C)], float(r), a1, a2, False, [], []
    return [n1, n2, arc]


def chamfer_pair(e1: Entity, e2: Entity, d: float, c1, c2) -> list | None:
    """Фаска между двумя прямыми: отступ d от угла по каждой. Результат [e1', e2', отрезок фаски]."""
    if e1.kind != "line" or e2.kind != "line" or d <= 1e-9:
        return None
    a0, a1 = (np.asarray(p, float) for p in e1.pts)
    b0, b1 = (np.asarray(p, float) for p in e2.pts)
    da, db = a1 - a0, b1 - b0
    den = da[0] * db[1] - da[1] * db[0]
    if abs(den) < 1e-12:
        return None
    t = ((b0 - a0)[0] * db[1] - (b0 - a0)[1] * db[0]) / den
    X = a0 + t * da
    ua, ub = da / float(np.hypot(*da)), db / float(np.hypot(*db))
    c1, c2 = np.asarray(c1, float), np.asarray(c2, float)
    sa = 1.0 if float((c1 - X) @ ua) >= 0 else -1.0
    sb = 1.0 if float((c2 - X) @ ub) >= 0 else -1.0
    T1, T2 = X + sa * ua * d, X + sb * ub * d
    n1, n2 = _clone(e1), _clone(e2)
    n1.pts = [tuple(T1), tuple(a1 if sa > 0 else a0)]
    n2.pts = [tuple(T2), tuple(b1 if sb > 0 else b0)]
    ch = _clone(e1)
    ch.pts = [tuple(T1), tuple(T2)]
    return [n1, n2, ch]


# ------------------------------------------------------------------ скруглить все углы контура
def _poly_data(e: Entity):
    """Вершины и выпуклости полилинии либо кривой только из прямых звеньев."""
    if e.kind == "poly":
        pts = [np.asarray(p, float) for p in e.pts]
        bl = list(e.bulges) + [0.0] * (len(pts) - len(e.bulges))
        return pts, bl, bool(e.closed)
    if e.kind == "path" and all(nd.a is None and nd.b is None for nd in e.bz):
        pts = [np.asarray(nd.p, float) for nd in e.bz]
        return pts, [0.0] * len(pts), bool(e.closed)
    return None


def corners(e: Entity) -> list:
    """Индексы углов, которые можно скруглить (оба смежных звена прямые)."""
    d = _poly_data(e)
    if not d:
        return []
    pts, bl, closed = d
    n = len(pts)
    out = []
    for i in range(n):
        if not closed and i in (0, n - 1):
            continue
        if abs(bl[i]) < 1e-9 and abs(bl[(i - 1) % n]) < 1e-9:
            out.append(i)
    return out


def round_corners(e: Entity, r, chamfer=False, only=None) -> Entity | None:
    """Скруглить (или срезать) углы контура. r — число либо словарь {индекс угла: радиус}. only — набор индексов.
    Радиус сам уменьшается, если угол не помещается между соседями. Возвращает новый объект."""
    d = _poly_data(e)
    if not d:
        return None
    pts, bl, closed = d
    n = len(pts)
    cand = [i for i in corners(e) if (only is None or i in only)]
    rad = {i: (r.get(i, 0.0) if isinstance(r, dict) else float(r)) for i in cand}
    rad = {i: v for i, v in rad.items() if v > 1e-9}
    if not rad:
        return None
    info = {}
    for i, v in rad.items():
        a, p, b = pts[(i - 1) % n], pts[i], pts[(i + 1) % n]
        u1, u2 = a - p, b - p
        l1, l2 = float(np.hypot(*u1)), float(np.hypot(*u2))
        if l1 < 1e-9 or l2 < 1e-9:
            continue
        u1, u2 = u1 / l1, u2 / l2
        cs = float(np.clip(u1 @ u2, -1, 1))
        th = math.acos(cs)                              # угол между звеньями
        if th < 1e-6 or th > math.pi - 1e-6:
            continue
        cross = float(u1[0] * u2[1] - u1[1] * u2[0])
        t = v if chamfer else v / math.tan(th / 2)
        # доступная длина: половина звена, если сосед тоже скругляется
        lim1 = l1 / 2 if ((i - 1) % n) in rad else l1
        lim2 = l2 / 2 if ((i + 1) % n) in rad else l2
        t = min(t, lim1, lim2)
        info[i] = (p + u1 * t, p + u2 * t, th, cross, t)
    out_p, out_b = [], []
    for i in range(n):
        if i in info:
            T1, T2, th, cross, t = info[i]
            out_p += [tuple(T1), tuple(T2)]
            if chamfer:
                out_b += [0.0, bl[i]]
            else:
                # входим по звену a→p, выходим по p→b: правый поворот (cross>0 для u1,u2 → поворот влево/вправо)
                bulge = math.tan((math.pi - th) / 4)
                out_b += [bulge if cross < 0 else -bulge, bl[i]]
        else:
            out_p.append(tuple(pts[i]))
            out_b.append(bl[i])
    k = _clone(e)
    k.kind, k.pts, k.bulges, k.closed, k.bz, k.r = "poly", out_p, out_b, closed, [], 0.0
    return k
