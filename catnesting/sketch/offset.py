"""Контур со смещением (Offset, как в CorelDRAW): наружу / внутрь, для замкнутых и разомкнутых линий. Без Qt.

Метод: «сырая» кривая смещения (каждое ребро сдвигается по нормали; на выпуклых к смещению вершинах добавляется угол: острый /
скруглённый / срезанный) → режется во всех самопересечениях → остаются только куски, лежащие от исходной линии не ближе
|d| (петли и «ласточкины хвосты» отбрасываются) → куски собираются в контуры. Для области с дырами внешние контуры смещаются
наружу, дыры — на столько же в сторону материала, затем область собирается булевыми операциями.
Разомкнутая линия: «колбаса» (замкнутый контур вокруг неё, концы круглые или прямые) или параллельная линия с одной стороны."""
from __future__ import annotations

import math

import numpy as np

from .boolean import _chain, ccw, combine, signed_area

ARC_TOL = 0.02          # допуск замены дуг угла ломаной, мм
MITER_LIMIT = 4.0       # острый угол длиннее лимита × смещение срезается


def _normals(P: np.ndarray, closed: bool):
    e = (np.roll(P, -1, axis=0) - P) if closed else (P[1:] - P[:-1])
    ln = np.hypot(e[:, 0], e[:, 1])
    ln = np.where(ln < 1e-12, 1.0, ln)
    t = e / ln[:, None]
    return np.stack([t[:, 1], -t[:, 0]], axis=1), t           # правая нормаль, единичное направление


def _arc(c, a, b, r, ccw_dir: bool):
    """Точки дуги вокруг c от a до b (без концов) радиусом r."""
    a0 = math.atan2(a[1] - c[1], a[0] - c[0])
    a1 = math.atan2(b[1] - c[1], b[0] - c[0])
    da = (a1 - a0) % (2 * math.pi) if ccw_dir else -((a0 - a1) % (2 * math.pi))
    step = 2 * math.acos(max(0.0, min(1.0, 1 - ARC_TOL / max(abs(r), 1e-9))))
    n = max(int(abs(da) / max(step, 1e-3)), 1)
    return [(c[0] + r * math.cos(a0 + da * k / n), c[1] + r * math.sin(a0 + da * k / n)) for k in range(1, n)]


def _vertex_join(p, n0, n1, d, cross, join):
    """Точки между концом смещённого ребра i-1 и началом ребра i, если вершина «раскрывается» (зазор)."""
    a, b = p + d * n0, p + d * n1
    if join == "round":
        return [(a[0], a[1], False)] + [(x, y, False) for x, y in _arc(p, a, b, abs(d), cross > 0)] + [(b[0], b[1], False)]
    if join == "miter":
        k = 1.0 + float(n0 @ n1)
        if k > 1e-9:
            m = p + d * (n0 + n1) / k
            if float(np.hypot(*(m - p))) <= MITER_LIMIT * abs(d):
                return [(m[0], m[1], False)]
    return [(a[0], a[1], True), (b[0], b[1], False)]               # срез: соединительный отрезок ближе |d| к линии — его не отбрасываем


def _raw_closed(P: np.ndarray, d: float, join: str) -> list:
    """Сырое смещение замкнутого контура против часовой на d (d>0 — наружу)."""
    n, t = _normals(P, True)
    out = []
    N = len(P)
    for i in range(N):
        p = P[i]
        n0, n1 = n[i - 1], n[i]
        cross = float(t[i - 1][0] * t[i][1] - t[i - 1][1] * t[i][0])
        if abs(cross) < 1e-12 and float(t[i - 1] @ t[i]) > 0:        # прямой стык
            q = p + d * n1
            out.append((q[0], q[1], False))
        elif cross * d > 0:                                          # раскрывается — нужен угол
            out += _vertex_join(p, n0, n1, d, cross, join)
        else:                                                        # перекрытие: обе точки, лишнее срежется
            a, b = p + d * n0, p + d * n1
            out += [(a[0], a[1], False), (b[0], b[1], False)]
    return out


def _side_open(P: np.ndarray, d: float, join: str) -> list:
    """Смещение разомкнутой ломаной вправо по ходу (d>0) с углами на раскрывающихся вершинах."""
    n, t = _normals(P, False)
    q = P[0] + d * n[0]
    out = [(q[0], q[1], False)]
    for i in range(1, len(P) - 1):
        p = P[i]
        n0, n1 = n[i - 1], n[i]
        cross = float(t[i - 1][0] * t[i][1] - t[i - 1][1] * t[i][0])
        if abs(cross) < 1e-12 and float(t[i - 1] @ t[i]) > 0:
            q = p + d * n1
            out.append((q[0], q[1], False))
        elif cross * d < 0:                                          # перекрытие (внутренняя сторона поворота): лишнее срежется
            a, b = p + d * n0, p + d * n1
            out += [(a[0], a[1], False), (b[0], b[1], False)]
        else:
            out += _vertex_join(p, n0, n1, d, cross, join)
    q = P[-1] + d * n[-1]
    out.append((q[0], q[1], False))
    return out


def _dist_to_poly(pts: np.ndarray, P: np.ndarray, closed: bool) -> np.ndarray:
    a = P
    b = np.roll(P, -1, axis=0) if closed else P[1:]
    a = a if closed else P[:-1]
    ab = b - a
    L2 = np.maximum((ab ** 2).sum(1), 1e-18)
    best = np.full(len(pts), np.inf)
    for s in range(0, len(pts), 512):
        q = pts[s:s + 512]
        t = np.clip(((q[:, None, :] - a[None]) * ab[None]).sum(2) / L2[None], 0, 1)
        proj = a[None] + t[..., None] * ab[None]
        best[s:s + 512] = np.hypot(*(proj - q[:, None, :]).transpose(2, 0, 1)).min(1)
    return best


def _split_self(raw: list, closed: bool):
    """Режет ломаную во всех самопересечениях. raw — список (x, y, защита). -> список подотрезков (a, b, защита) в порядке обхода."""
    R = np.array([(x, y) for x, y, _f in raw], float)
    prot = [f for _x, _y, f in raw]
    M = len(R) if closed else len(R) - 1
    A = R[:M]
    B = np.roll(R, -1, axis=0)[:M] if closed else R[1:]
    cuts: list[list] = [[] for _ in range(M)]
    D = B - A
    for i in range(M):
        j0 = i + 2
        if j0 >= M:
            continue
        js = np.arange(j0, M)
        if closed and i == 0:
            js = js[js != M - 1]
        if not len(js):
            continue
        r, s = D[i], D[js]
        den = r[0] * s[:, 1] - r[1] * s[:, 0]
        w = A[js] - A[i]
        ok = np.abs(den) > 1e-12
        den = np.where(ok, den, 1.0)
        t = (w[:, 0] * s[:, 1] - w[:, 1] * s[:, 0]) / den
        u = (w[:, 0] * r[1] - w[:, 1] * r[0]) / den
        hit = ok & (t > 1e-9) & (t < 1 - 1e-9) & (u > 1e-9) & (u < 1 - 1e-9)
        for k in np.nonzero(hit)[0]:
            pt = A[i] + t[k] * r
            cuts[i].append((float(t[k]), pt))
            cuts[js[k]].append((float(u[k]), pt))
    subs = []
    for i in range(M):
        pts = [(0.0, A[i])] + sorted(cuts[i], key=lambda c: c[0]) + [(1.0, B[i])]
        for k in range(len(pts) - 1):
            p, q = pts[k][1], pts[k + 1][1]
            if float(np.hypot(*(q - p))) > 1e-9:
                subs.append((p, q, prot[i]))
    return subs


def _tol(d: float) -> float:
    return 0.03 + 0.01 * abs(d)


def _clean(raw: list, orig: np.ndarray, d: float, closed_raw: bool, closed_orig: bool):
    """Оставляет подотрезки сырого смещения, удалённые от исходной линии не ближе |d| (срезы углов и прямые концы — всегда)."""
    subs = _split_self(raw, closed_raw)
    if not subs:
        return []
    mid = np.array([(p + q) / 2 for p, q, _f in subs])
    keep = _dist_to_poly(mid, orig, closed_orig) >= abs(d) - _tol(d)
    return [(p, q) for (p, q, f), k in zip(subs, keep) if k or f]


def offset_loop(P, d: float, join: str = "round") -> list:
    """Смещение замкнутого контура как ЗАЛИТОЙ фигуры (d>0 — фигура растёт). -> список контуров против часовой."""
    P = np.asarray(P, float)
    if len(P) > 1 and float(np.hypot(*(P[0] - P[-1]))) < 1e-9:
        P = P[:-1]
    if len(P) < 3 or abs(d) < 1e-9:
        return [ccw(P)] if len(P) >= 3 else []
    P = ccw(P)
    kept = _clean(_raw_closed(P, d, join), P, d, True, True)
    loops = _chain(kept)
    return [lp for lp in loops if signed_area(lp) > max(1e-6, 0.05 * d * d)]            # мельчайшие обрезки-«занозы» не нужны


def offset_region(loops: list, d: float, join: str = "round") -> list:
    """Смещение области (внешние против часовой, дыры по часовой): d>0 — материал растёт (внешний контур наружу, дыры уменьшаются)."""
    if abs(d) < 1e-9:
        return [np.asarray(l, float) for l in loops]
    outers, holes = [], []
    for lp in loops:
        (outers if signed_area(np.asarray(lp, float)) > 0 else holes).append(np.asarray(lp, float))
    A = []
    for lp in outers:
        for r in offset_loop(lp, d, join):
            A = [r] if not A else combine("union", A, [r])
    H = []
    for lp in holes:
        for r in offset_loop(lp[::-1], -d, join):
            H = [r] if not H else combine("union", H, [r])
    if not A:
        return []
    return combine("diff", A, H) if H else A


def offset_open(P, d: float, mode: str = "sausage", join: str = "round", cap: str = "round") -> list:
    """Разомкнутая линия. sausage: -> [замкнутый контур против часовой] шириной |d| в каждую сторону;
    parallel: -> список ломаных, параллельных линии (d>0 — вправо по ходу, d<0 — влево)."""
    P = np.asarray(P, float)
    keep = np.r_[True, np.hypot(*(P[1:] - P[:-1]).T) > 1e-9]
    P = P[keep]
    if len(P) < 2 or abs(d) < 1e-9:
        return []
    w = abs(d)
    if mode == "sausage":
        fw = _side_open(P, w, join)
        bw = _side_open(P[::-1], w, join)
        def capp(c, a, b):
            if cap == "round":
                return [(x, y, False) for x, y in _arc(c, np.array(a[:2]), np.array(b[:2]), w, True)]
            return []
        if cap != "round":
            fw[-1] = (fw[-1][0], fw[-1][1], True)                      # прямой торец — защищённый отрезок
            bw[-1] = (bw[-1][0], bw[-1][1], True)
        raw = fw + capp(P[-1], fw[-1], bw[0]) + bw + capp(P[0], bw[-1], fw[0])
        kept = _clean(raw, P, w, True, False)
        return [lp for lp in _chain(kept) if signed_area(lp) > 1e-6]
    src = P if d > 0 else P[::-1]
    subs = _clean(_side_open(src, w, join), src, w, False, False)       # при d<0 идём по обратному ходу, направление вернём ниже
    pieces, cur = [], []
    for p, q in subs:
        if cur and float(np.hypot(*(cur[-1] - p))) < 1e-6:
            cur.append(q)
        else:
            if len(cur) >= 2:
                pieces.append(np.array(cur))
            cur = [p, q]
    if len(cur) >= 2:
        pieces.append(np.array(cur))
    return [pc if d > 0 else pc[::-1].copy() for pc in pieces]
