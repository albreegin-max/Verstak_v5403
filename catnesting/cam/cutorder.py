"""Порядок реза внешних контуров «к самой тяжёлой»: детали не сползают, пока их удерживает остальной лист. Без Qt.

1. Самая большая по площади деталь (якорь) режется последней; остальные — от самых дальних от неё к ближним.
   Если крупных несколько (≥ половины самой большой) — «гравитация»: мелкие тянутся к той крупной, у которой масса/расстояние² больше,
   режутся в её сторону группами (дальние от неё первыми, она — после своих мелких); группы идут от дальних от самой большой к ближним.
2. Если деталей много и они примерно одинаковые (самая большая < 1,5 × медианной) — якоря нет: всё режется в сторону самой большой
   пустой области листа, дальние от неё — первыми.
3. Точка врезания — середина стороны, обращённой к цели; обход замкнутый, так что последний отрезок идёт вдоль этой же стороны."""
from __future__ import annotations

import numpy as np

RATIO = 1.5            # «заметно больше» медианной детали
ANCHOR_FRAC = 0.5      # деталь с площадью не меньше этой доли от самой большой тоже притягивает мелкие
CLASS_GAP = 1.8        # разрыв площадей (×) между соседними по размеру деталями, с которого начинается новый класс
MAX_CLASSES = 4        # не больше стольких классов: сначала режется весь мелкий класс, потом средний, потом крупный
ELONGATED = 2.5        # деталь вытянута (полоска), если длинная сторона габарита ≥ этого × короткой


def _area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _center(p: np.ndarray):
    return np.array([(p[:, 0].min() + p[:, 0].max()) / 2, (p[:, 1].min() + p[:, 1].max()) / 2])


def size_classes(areas: dict, gap: float = CLASS_GAP, max_classes: int = MAX_CLASSES) -> dict:
    """Класс (0 — самые мелкие) по естественным разрывам площадей: новый класс там, где соседние по размеру детали различаются
    в gap раз и более; если разрывов больше max_classes-1, берутся самые большие."""
    keys = sorted(areas, key=lambda k: areas[k])
    if len(keys) < 2:
        return {k: 0 for k in keys}
    la = np.log(np.maximum([areas[k] for k in keys], 1e-9))
    jumps = np.diff(la)
    cut = [i for i in np.argsort(-jumps)[: max_classes - 1] if jumps[i] >= np.log(gap)]
    cls, c = {}, 0
    for i, k in enumerate(keys):
        cls[k] = c
        if i in cut:
            c += 1
    return cls


def nearest_on_poly(poly: np.ndarray, pt) -> tuple[np.ndarray, float]:
    """Ближайшая к pt точка замкнутой ломаной и расстояние до неё."""
    pt = np.asarray(pt, float)
    a, b = poly, np.roll(poly, -1, axis=0)
    ab = b - a
    L2 = np.maximum((ab ** 2).sum(1), 1e-12)
    t = np.clip(((pt - a) * ab).sum(1) / L2, 0, 1)
    proj = a + t[:, None] * ab
    d = np.hypot(*(proj - pt).T)
    k = int(d.argmin())
    return proj[k], float(d[k])


def largest_empty_point(outers: list, sheet=None, cell: float = 10.0):
    """Центр самой большой пустой области листа (наибольший вписанный круг среди свободных клеток)."""
    from scipy.ndimage import distance_transform_edt
    from .heightmap import region_mask
    pts = np.vstack(outers)
    if sheet:
        x0, y0, x1, y1 = 0.0, 0.0, float(sheet[0]), float(sheet[1])
    else:
        x0, y0, x1, y1 = pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()
    nx, ny = max(int((x1 - x0) / cell) + 1, 2), max(int((y1 - y0) / cell) + 1, 2)
    occ = region_mask(outers, x0, y0, cell, nx, ny)
    free = ~occ
    free = np.pad(free, 1, constant_values=False)            # края листа — «стена»: пустота считается от них
    d = distance_transform_edt(free)[1:-1, 1:-1]
    iy, ix = np.unravel_index(int(d.argmax()), d.shape)
    return np.array([x0 + ix * cell, y0 + iy * cell]), float(d.max() * cell)


def entry_point(poly: np.ndarray, toward) -> np.ndarray:
    """Середина стороны контура, обращённой к точке toward (у кривых — точка контура, ближайшая к направлению)."""
    c = _center(poly)
    u = np.asarray(toward, float) - c
    n = float(np.hypot(*u))
    if n < 1e-9:
        return poly[0].copy()
    u /= n
    a, b = poly, np.roll(poly, -1, axis=0)
    e = b - a
    ln = np.hypot(*e.T)
    ok = ln > 1e-9
    nrm = np.stack([e[:, 1], -e[:, 0]], axis=1) / np.where(ok, ln, 1.0)[:, None]
    if _area(poly) < 0:
        nrm = -nrm
    cos = nrm @ u
    w = np.ptp(poly[:, 0]); h = np.ptp(poly[:, 1])
    if max(w, h) >= ELONGATED * max(min(w, h), 1e-9):          # полоска: врезаемся на ДЛИННОЙ стороне, а не на торце
        long_ = ok & (ln >= 0.6 * ln.max()) & (cos > -0.2)
        if long_.any():
            k = int(np.where(long_, cos + 1e-6 * ln, -9).argmax())
            return (a[k] + b[k]) / 2.0
    score = np.where(ok & (cos > 0.5), cos * cos * ln, -1.0)
    if score.max() <= 0:                                       # нет сторон, смотрящих на цель: точка контура дальше всех в её сторону
        return poly[int(((poly - c) @ u).argmax())].copy()
    k = int(score.argmax())
    return (a[k] + b[k]) / 2.0


def plan_outer(outers: dict, sheet=None, ratio: float = RATIO):
    """outers: {ключ: замкнутый контур (N,2)} — по одному внешнему контуру на деталь.
    -> (порядок ключей, {ключ: точка врезания}, режим 'anchor'|'empty'|'single')."""
    keys = list(outers)
    if not keys:
        return [], {}, "single"
    polys = {k: np.asarray(outers[k], float) for k in keys}
    if len(keys) == 1:
        k = keys[0]
        try:
            t, _ = largest_empty_point(list(polys.values()), sheet)
            return keys, {k: entry_point(polys[k], t)}, "single"
        except Exception:  # noqa: BLE001
            return keys, {}, "single"
    areas = {k: abs(_area(polys[k])) for k in keys}
    med = float(np.median(list(areas.values())))
    big = max(keys, key=lambda k: areas[k])
    cen = {k: _center(polys[k]) for k in keys}
    entries: dict = {}
    if areas[big] >= ratio * med:
        mode = "anchor"
        # «гравитация»: крупные детали (≥ половины самой большой) — центры притяжения; каждая мелкая тянется к той,
        # у которой масса/расстояние² больше, и режется в её сторону
        anchors = [k for k in keys if areas[k] >= ANCHOR_FRAC * areas[big]]
        smalls = [k for k in keys if k not in anchors]
        pull, dist = {}, {}
        for k in smalls:
            best = None
            for a in anchors:
                q, d = nearest_on_poly(polys[a], cen[k])
                sc = areas[a] / (d * d + 1.0)
                if best is None or sc > best[0]:
                    best = (sc, a, q, d)
            pull[k], dist[k] = best[1], best[3]
            entries[k] = entry_point(polys[k], best[2])
        others = [a for a in anchors if a != big]
        adist = {a: nearest_on_poly(polys[big], cen[a])[1] for a in others}
        for a in others:
            entries[a] = entry_point(polys[a], nearest_on_poly(polys[big], cen[a])[0])
        cls = size_classes(areas)
        dbig = {k: nearest_on_poly(polys[big], cen[k])[1] for k in keys if k != big}
        # сначала весь мелкий класс, потом средний, потом крупный; внутри класса — от дальних от самой большой к ближним; она — последняя
        order = sorted([k for k in keys if k != big], key=lambda k: (cls[k], -dbig[k])) + [big]
        try:
            t, _ = largest_empty_point(list(polys.values()), sheet)
            entries[big] = entry_point(polys[big], t)
        except Exception:  # noqa: BLE001
            pass
    else:
        mode = "empty"
        t, _ = largest_empty_point(list(polys.values()), sheet)
        cls = size_classes(areas)
        order = sorted(keys, key=lambda k: (cls[k], -float(np.hypot(*(cen[k] - t)))))
        for k in keys:
            entries[k] = entry_point(polys[k], t)
    return order, entries, mode


def plan_for_loops(loops: list, sheet=None):
    """По списку Loop листа: внешние контуры → (порядок id, {id: (x, y)}, режим)."""
    outers = {l.id: l.pts for l in loops if l.kind == "outer"}
    order, ent, mode = plan_outer(outers, sheet)
    return order, {k: (float(v[0]), float(v[1])) for k, v in ent.items()}, mode
