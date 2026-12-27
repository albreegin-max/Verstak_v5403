"""Фасады: «рецепт» (отступы, окно, фрезеровки), который строит векторы для детали любого размера. Без Qt.

Результат — обычные объекты эскиза: контур детали, сквозные вырезы (CUT_INNER) и обработки фрезой из библиотеки (слои OP_…,
для обратной стороны B_OP_…). Дальше они идут в раскрой и ЧПУ как любые другие векторы."""
from __future__ import annotations

import json
import math
import os
import hashlib
from dataclasses import asdict, dataclass, field, fields

from .model import Entity, slot_entity, tool_layer_name

KINDS = {"panel": "Глухой: рамка и филёнка", "glass": "Рамка под стекло", "louvers": "Жалюзи (сквозные прорези)", "strips": "Полоски (канавки)"}
EDGES = {"none": "без профиля", "chamfer": "фаска (V-фреза)", "fillet": "радиус (галтельная)", "profile": "профиль по сечению"}
ANCHORS = {"bl": "левый нижний угол", "br": "правый нижний", "tl": "левый верхний", "tr": "правый верхний", "c": "центр"}
PROFILES = {"cove": "Выкружка (радиус)", "bevel": "Скос", "ogee": "Волна"}


@dataclass
class FacadeRecipe:
    name: str = "Фасад"
    kind: str = "panel"
    frame: float = 60.0            # ширина рамки по периметру, мм
    frame_left: float = -1.0       # ширина рамки по сторонам (−1 — как общая)
    frame_right: float = -1.0
    frame_top: float = -1.0
    frame_bottom: float = -1.0
    frame_min: float = 25.0        # правила: рамка не уже и не шире этого
    frame_max: float = 120.0
    frame_share: float = 0.3       # и не больше этой доли меньшей стороны фасада (0 — без ограничения)
    corner_r: float = 0.0          # скругление наружных углов
    inner_r: float = 0.0           # скругление углов окна
    rise: float = 0.0              # стрела арки сверху (0 — прямой верх)
    # филёнка / профиль кромки окна
    panel_depth: float = 6.0       # глубина выборки филёнки
    panel_tool: str = ""           # фреза выборки (имя из библиотеки); пусто — слой NZ_ по глубине
    edge: str = "chamfer"          # none | chamfer | fillet — профиль по контуру окна
    edge_size: float = 3.0         # размер фаски по поверхности
    edge_tool: str = ""
    profile: list = field(default_factory=list)   # сечение кромки: [(расстояние от окна наружу, глубина), …]
    profile_tool: str = ""         # фасонная фреза для профиля по сечению
    custom: list = field(default_factory=list)    # свои векторы (см. custom_item)
    # стекло
    rebate: float = 8.0            # ширина четверти под стекло (от окна наружу, с обратной стороны)
    rebate_depth: float = 8.0
    rebate_tool: str = ""
    # жалюзи / полоски
    pitch: float = 24.0            # шаг
    slat: float = 8.0              # ширина прорези / канавки
    margin: float = 15.0           # отступ первой/последней от края окна
    vertical: bool = False         # вдоль высоты (иначе поперёк)
    strip_depth: float = 3.0
    strip_tool: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "FacadeRecipe":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in names})


@dataclass
class Shape:
    """Окно/контур: прямоугольник с радиусом углов внизу и, возможно, аркой сверху. y1 — верх (вершина арки)."""
    x0: float
    y0: float
    x1: float
    y1: float
    r: float = 0.0
    rise: float = 0.0

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    def inset(self, d: float) -> "Shape":
        """Равноудалённый внутрь (d<0 — наружу) контур; арка остаётся концентрической."""
        w2 = self.w - 2 * d
        rise = 0.0
        if self.rise > 1e-6 and w2 > 1e-6:
            c, s = self.w, self.rise
            R = (c * c / 4 + s * s) / (2 * s)
            R2 = R - d
            if R2 > w2 / 2:
                rise = R2 - math.sqrt(R2 * R2 - w2 * w2 / 4)
            else:
                rise = w2 / 2
        return Shape(self.x0 + d, self.y0 + d, self.x1 - d, self.y1 - d, max(self.r - d, 0.0), rise)

    def inset4(self, l: float, b: float, r: float, t: float) -> "Shape":
        """Внутрь на разные расстояния: слева, снизу, справа, сверху. Арка пересчитывается по новой ширине (среднее l, r)."""
        if abs(l - r) < 1e-9 and abs(l - t) < 1e-9 and abs(l - b) < 1e-9:
            return self.inset(l)
        w2 = self.w - l - r
        d = (l + r) / 2.0
        rise = 0.0
        if self.rise > 1e-6 and w2 > 1e-6:
            c, sx = self.w, self.rise
            R = (c * c / 4 + sx * sx) / (2 * sx)
            R2 = R - d
            rise = R2 - math.sqrt(R2 * R2 - w2 * w2 / 4) if R2 > w2 / 2 else w2 / 2
        return Shape(self.x0 + l, self.y0 + b, self.x1 - r, self.y1 - t, max(self.r - min(l, b, r, t), 0.0), rise)

    def valid(self) -> bool:
        return self.w > 0.5 and self.h > 0.5 and self.h > self.rise

    def entity(self, layer: str) -> Entity:
        x0, y0, x1, y1 = self.x0, self.y0, self.x1, self.y1
        r = min(self.r, self.w / 2, (self.h - self.rise) / 2) if self.r > 1e-6 else 0.0
        k = math.tan(math.pi / 8)                       # bulge четверти окружности
        ys = y1 - self.rise                              # линия пяты арки / верх боковых сторон
        ab = 2 * self.rise / self.w if self.rise > 1e-6 else 0.0
        if r > 0 and self.rise > 1e-6:
            seq = [(x0 + r, y0, 0), (x1 - r, y0, k), (x1, y0 + r, 0), (x1, ys, ab), (x0, ys, 0), (x0, y0 + r, k)]
        elif r > 0:
            seq = [(x0 + r, y0, 0), (x1 - r, y0, k), (x1, y0 + r, 0), (x1, ys - r, k), (x1 - r, ys, 0),
                   (x0 + r, ys, k), (x0, ys - r, 0), (x0, y0 + r, k)]
        elif self.rise > 1e-6:
            seq = [(x0, y0, 0), (x1, y0, 0), (x1, ys, ab), (x0, ys, 0)]
        else:
            seq = [(x0, y0, 0), (x1, y0, 0), (x1, ys, 0), (x0, ys, 0)]
        pts = [(a, b_) for a, b_, _ in seq]
        bl = [c for _, _, c in seq]
        e = Entity("poly", layer, pts, bl, True)
        return e


def _g(v: float) -> str:
    return f"{v:g}"


def edge_depth(tool, edge: str, size: float) -> float:
    """Глубина реза для профиля кромки: фаска — по углу V-фрезы, радиус — радиус галтели."""
    if tool is None:
        return max(size, 0.1)
    if edge == "chamfer":
        tn = math.tan(math.radians(min(max(getattr(tool, "angle", 90.0), 1.0), 179.0)) / 2.0)
        return max(0.1, (size - getattr(tool, "tip_w", 0.0) / 2.0) / tn)
    return max(0.1, getattr(tool, "arc_r", size))


def _pocket_layer(tool: str, depth: float, back: bool = False) -> str:
    n = tool_layer_name("pocket", depth, 0.0, tool) if tool else f"NZ_{_g(depth)}"
    return ("B_" + n) if back else n


def frame_widths(rc: FacadeRecipe, W: float, H: float) -> tuple:
    """Ширина рамки (слева, снизу, справа, сверху) по правилам: своя у стороны или общая, не больше доли меньшей стороны,
    в пределах [мин, макс]; окно остаётся не уже 10 мм."""
    cap = rc.frame_share * min(W, H) if rc.frame_share > 0 else 1e18
    out = []
    for v in (rc.frame_left, rc.frame_bottom, rc.frame_right, rc.frame_top):
        w = max(rc.frame if v < 0 else v, 0.0)
        out.append(min(max(min(w, cap), min(rc.frame_min, w)), max(rc.frame_max, rc.frame_min)))
    l, b, r, t = out
    for i, (a, c, dim) in enumerate(((0, 2, W), (1, 3, H))):
        free = dim - 10.0
        tot = out[a] + out[c]
        if tot > free > 0:
            k = free / tot
            out[a] *= k
            out[c] *= k
    return tuple(out)


# ---------------------------------------------------------------- свои векторы как элементы рецепта
def entity_to_dict(e: Entity) -> dict:
    return {"kind": e.kind, "layer": e.layer, "pts": [list(map(float, p)) for p in e.pts], "bulges": list(e.bulges), "closed": bool(e.closed),
            "r": float(e.r), "a0": float(e.a0), "a1": float(e.a1),
            "bz": [{"p": list(n.p), "a": list(n.a) if n.a else None, "b": list(n.b) if n.b else None, "t": n.t} for n in e.bz]}


def entity_from_dict(d: dict) -> Entity:
    from .path import BNode
    e = Entity(d["kind"], d.get("layer", "0"), [tuple(p) for p in d.get("pts", [])], list(d.get("bulges", [])), bool(d.get("closed", False)),
               r=d.get("r", 0.0), a0=d.get("a0", 0.0), a1=d.get("a1", 0.0))
    e.bz = [BNode(tuple(n["p"]), tuple(n["a"]) if n.get("a") else None, tuple(n["b"]) if n.get("b") else None, n.get("t", "cusp")) for n in d.get("bz", [])]
    return e


AX_NAMES = {"l": "слева", "c": "по центру", "r": "справа"}
AY_NAMES = {"b": "снизу", "c": "по центру", "t": "сверху"}
REFS = {"body": "фасада (внешний контур)", "window": "окна (у рамки)"}
_OLD_ANCHOR = {"bl": ("l", "b"), "br": ("r", "b"), "tl": ("l", "t"), "tr": ("r", "t"), "c": ("c", "c")}


def _anchor(a: str, x: float, y: float, W: float, H: float) -> tuple:
    ax, ay = _OLD_ANCHOR.get(a, ("l", "b"))
    return _anchor2(ax, ay, (x, y, x + W, y + H))


def _anchor2(ax: str, ay: str, box: tuple) -> tuple:
    x0, y0, x1, y1 = box
    return ({"l": x0, "c": (x0 + x1) / 2, "r": x1}[ax], {"b": y0, "c": (y0 + y1) / 2, "t": y1}[ay])


def window_rect(rc: FacadeRecipe, W: float, H: float, x: float = 0.0, y: float = 0.0):
    """Габарит окна (внутренний контур у рамки) для фасада W×H с левым нижним углом (x, y) или None, если окна нет."""
    fl, fb, fr, ft = frame_widths(rc, W, H)
    win = Shape(x, y, x + W, y + H, rc.corner_r, rc.rise).inset4(fl, fb, fr, ft)
    return (win.x0, win.y0, win.x1, win.y1) if win.valid() else None


def nearest_anchor(ents: list, box: tuple) -> tuple:
    """Опорная точка по умолчанию: ближайшая к векторам треть опорного прямоугольника по каждой оси (угол, середина стороны, центр)."""
    bs = [e.bbox() for e in ents]
    cx = (min(b[0] for b in bs) + max(b[2] for b in bs)) / 2
    cy = (min(b[1] for b in bs) + max(b[3] for b in bs)) / 2
    fx = (cx - box[0]) / max(box[2] - box[0], 1e-9)
    fy = (cy - box[1]) / max(box[3] - box[1], 1e-9)
    return ("l" if fx < 1 / 3 else "r" if fx > 2 / 3 else "c"), ("b" if fy < 1 / 3 else "t" if fy > 2 / 3 else "c")


def custom_item(ents: list, x: float, y: float, W: float, H: float, anchor: str = "bl", stretch: bool = False, name: str = "Свой вектор",
                ref: str = "body", box: tuple | None = None, ax: str = "", ay: str = "") -> dict:
    """Элемент рецепта (вензель) из векторов эскиза. Координаты запоминаются от опорной точки опорного прямоугольника:
    ref «body» — габарит фасада (x, y, W, H), ref «window» — окно (box). Опора по каждой оси отдельно: ax l/c/r, ay b/c/t
    (если не заданы — по старому anchor). Положение потом правится числами: dx, dy, масштаб, зеркала, повтор, минимальный размер фасада."""
    box = tuple(box) if box else (x, y, x + W, y + H)
    if not ax or not ay:
        ax, ay = _OLD_ANCHOR.get(anchor, ("l", "b"))
    px, py = _anchor2(ax, ay, box)
    out = []
    for e in ents:
        d = entity_to_dict(e)
        d["pts"] = [[p[0] - px, p[1] - py] for p in d["pts"]]
        for n in d["bz"]:
            for k in ("p", "a", "b"):
                if n[k]:
                    n[k] = [n[k][0] - px, n[k][1] - py]
        out.append(d)
    return {"name": name, "ref": ref, "ax": ax, "ay": ay, "stretch": bool(stretch), "w0": float(box[2] - box[0]), "h0": float(box[3] - box[1]),
            "dx": 0.0, "dy": 0.0, "scale": 1.0, "mirror_x": False, "mirror_y": False, "rep_axis": "", "rep_n": 1, "rep_step": 0.0,
            "min_w": 0.0, "min_h": 0.0, "ents": out}


def reanchor(item: dict, ax: str, ay: str):
    """Сменить опорную точку элемента так, чтобы рисунок остался на месте при размерах, с которых он нарисован."""
    w0, h0 = item["w0"], item["h0"]
    ox, oy = _anchor2(item.get("ax", "l"), item.get("ay", "b"), (0, 0, w0, h0))
    nx, ny = _anchor2(ax, ay, (0, 0, w0, h0))
    dx, dy = ox - nx, oy - ny
    for d in item["ents"]:
        d["pts"] = [[p[0] + dx, p[1] + dy] for p in d["pts"]]
        for n in d["bz"]:
            for k in ("p", "a", "b"):
                if n[k]:
                    n[k] = [n[k][0] + dx, n[k][1] + dy]
    item["ax"], item["ay"] = ax, ay


def _stretched(d: dict, sx: float, sy: float) -> Entity:
    e = entity_from_dict(d)
    e.pts = [(p[0] * sx, p[1] * sy) for p in e.pts]
    for n in e.bz:
        n.p = (n.p[0] * sx, n.p[1] * sy)
        n.a = (n.a[0] * sx, n.a[1] * sy) if n.a else None
        n.b = (n.b[0] * sx, n.b[1] * sy) if n.b else None
    if e.kind in ("circle", "arc"):
        e.r *= (sx + sy) / 2
    return e


def _place_custom(item: dict, body: tuple, win: tuple | None) -> list:
    """Копии элемента на фасаде: body и win — прямоугольники (x0, y0, x1, y1) фасада и окна."""
    from ..core.geometry import mat_scale, mat_translate
    import numpy as np
    box = win if item.get("ref") == "window" else body
    if box is None:
        return []
    BW, BH = body[2] - body[0], body[3] - body[1]
    if BW < item.get("min_w", 0.0) or BH < item.get("min_h", 0.0):
        return []
    if "ax" not in item:
        item = dict(item)
        item["ax"], item["ay"] = _OLD_ANCHOR.get(item.get("anchor", "bl"), ("l", "b"))
    rw, rh = box[2] - box[0], box[3] - box[1]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    sx = rw / item["w0"] if item.get("stretch") and item.get("w0") else 1.0
    sy = rh / item["h0"] if item.get("stretch") and item.get("h0") else 1.0
    s = float(item.get("scale", 1.0)) or 1.0
    px, py = _anchor2(item["ax"], item["ay"], box)
    offs = [(0.0, 0.0)]
    n, step, axis = int(item.get("rep_n", 1)), float(item.get("rep_step", 0.0)), item.get("rep_axis", "")
    if axis in ("x", "y") and n > 1:
        span = rw if axis == "x" else rh
        if step > 0:
            offs = [(k * step, 0.0) if axis == "x" else (0.0, k * step) for k in range(n)]
        else:
            st = span / n
            c0 = (cx - px) if axis == "x" else (cy - py)               # равномерно по всей стороне, независимо от опоры по этой оси
            offs = [((c0 + (k - (n - 1) / 2) * st), 0.0) if axis == "x" else (0.0, (c0 + (k - (n - 1) / 2) * st)) for k in range(n)]
    flips = [(1, 1)]
    if item.get("mirror_x"):
        flips.append((-1, 1))
    if item.get("mirror_y"):
        flips.append((1, -1))
    if item.get("mirror_x") and item.get("mirror_y"):
        flips.append((-1, -1))
    out = []
    for ox, oy in offs:
        base = mat_translate(px + ox + item.get("dx", 0.0), py + oy + item.get("dy", 0.0)) @ mat_scale(s)
        for fx, fy in flips:
            F = np.eye(3)
            F[0, 0], F[1, 1] = fx, fy
            F[0, 2], F[1, 2] = cx * (1 - fx), cy * (1 - fy)
            M = F @ base
            for d in item["ents"]:
                e = _stretched(d, sx, sy).transformed(M)
                e.name = item.get("name", "")
                out.append(e)
    return out


# ---------------------------------------------------------------- профиль кромки по сечению
def profile_preset(kind: str, width: float, depth: float) -> list:
    """Сечение «расстояние от окна наружу → глубина»: выкружка (четверть окружности), скос, волна."""
    if kind == "bevel":
        return [(0.0, depth), (width, 0.0)]
    if kind == "ogee":
        n = 25
        return [(width * i / (n - 1), depth * (0.5 + 0.5 * math.cos(math.pi * i / (n - 1)))) for i in range(n)]
    n = 24
    return [(width * math.sin(math.pi / 2 * i / (n - 1)), depth * math.cos(math.pi / 2 * i / (n - 1))) for i in range(n)]


def _profile_entity(rc: FacadeRecipe, win: Shape, limit: float, maps: bool, step: float = 0.5):
    """Кольцо вокруг окна с профилем кромки. maps=True — строит и сохраняет карту высот (слой OP_RELIEF_…@id), иначе — фаска для предпросмотра."""
    import numpy as np
    prof = sorted((float(a), float(b)) for a, b in rc.profile)
    if len(prof) < 2:
        return None
    wmax = min(prof[-1][0], max(limit, 1.0))
    xs = [a for a, _ in prof]
    ds = [b for _, b in prof]
    pts, k = [], 0
    for a in sorted({q for q in xs if q < wmax} | {wmax}):
        pts.append((a, float(np.interp(a, xs, ds))))
    band = win.inset(-wmax)
    zmax = max(b for _, b in pts)
    if not maps:
        return band.entity(tool_layer_name("chamfer", zmax, 0.0, rc.profile_tool or "V-фреза"))
    from ..cam import heightmap as H
    outer, inner = band.entity("0").outline(0.1), win.entity("0").outline(0.1)
    key = hashlib.md5(json.dumps([np.round(outer, 2).tolist(), np.round(inner, 2).tolist(), pts, step]).encode()).hexdigest()[:8]
    path = H.relief_path(key)
    if os.path.exists(path):
        depth = zmax
    else:
        hm = H.from_profile_ring([outer], [inner], pts, step)
        hm.save(path)
        depth = hm.max_depth
    return band.entity(tool_layer_name("relief", depth, 0.0, f"{rc.profile_tool or 'Шаровая'}@{key}"))


def build(rc: FacadeRecipe, W: float, H: float, thickness: float = 16.0, x: float = 0.0, y: float = 0.0,
          tools: dict | None = None, outer: bool = True, maps: bool = False) -> list[Entity]:
    """Векторы фасада W×H с левым нижним углом (x, y). tools — {имя: Tool} для расчёта глубины профиля.
    maps=True — для профиля по сечению строятся и сохраняются карты высот (для предпросмотра не нужно)."""
    tools = tools or {}
    out: list[Entity] = []
    body = Shape(x, y, x + W, y + H, rc.corner_r, rc.rise)
    if outer:
        out.append(body.entity(f"FK_{_g(thickness)}"))
    fl, fb, fr, ft = frame_widths(rc, W, H)
    win = body.inset4(fl, fb, fr, ft)
    if win.valid():
        win.r = max(win.r, rc.inner_r) if rc.inner_r > 0 else win.r
        k = rc.kind
        if k in ("panel", "glass") and rc.edge in ("chamfer", "fillet"):
            et = tools.get(rc.edge_tool)
            d = edge_depth(et, rc.edge, rc.edge_size)
            out.append(win.entity(tool_layer_name(rc.edge, d, 0.0, rc.edge_tool or ("V-фреза" if rc.edge == "chamfer" else "Галтельная"))))
        elif k in ("panel", "glass") and rc.edge == "profile":
            pe = _profile_entity(rc, win, min(fl, fb, fr, ft) - 1.0, maps)
            if pe is not None:
                out.append(pe)
        if k == "panel":
            out.append(win.entity(_pocket_layer(rc.panel_tool, rc.panel_depth)))
        elif k == "glass":
            out.append(win.entity("CUT_INNER"))
            reb = win.inset(-max(rc.rebate, 0.0))
            out.append(reb.entity(_pocket_layer(rc.rebate_tool, rc.rebate_depth, back=True)))
        elif k in ("louvers", "strips"):
            layer = "CUT_INNER" if k == "louvers" else _pocket_layer(rc.strip_tool, rc.strip_depth)
            slat = max(rc.slat, 0.5)
            pitch = max(rc.pitch, slat + 0.5)
            if rc.vertical:
                lo, hi, a0, a1 = win.x0 + rc.margin, win.x1 - rc.margin, win.y0 + rc.margin, win.y1 - rc.margin - win.rise
            else:
                lo, hi, a0, a1 = win.y0 + rc.margin, win.y1 - rc.margin - win.rise, win.x0 + rc.margin, win.x1 - rc.margin
            n = int((hi - lo - slat) // pitch) + 1 if hi - lo >= slat else 0
            if n > 0 and a1 - a0 > slat:
                span = (n - 1) * pitch + slat                  # прорези распределены симметрично
                start = lo + (hi - lo - span) / 2 + slat / 2
                for i in range(n):
                    c = start + i * pitch
                    p0, p1 = ((c, a0 + slat / 2), (c, a1 - slat / 2)) if rc.vertical else ((a0 + slat / 2, c), (a1 - slat / 2, c))
                    out.append(slot_entity(p0, p1, slat, layer))
    wbox = (win.x0, win.y0, win.x1, win.y1) if win.valid() else None
    for item in rc.custom:
        out += _place_custom(item, (x, y, x + W, y + H), wbox)
    return out


# ---------------------------------------------------------------- связь рецепта с деталью эскиза
def _bbox_of(ents: list) -> tuple:
    bs = [e.bbox() for e in ents]
    return min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)


def apply_recipe(sk, rc: FacadeRecipe, x: float, y: float, W: float, H: float, thickness: float = 16.0, tools: dict | None = None,
                 body_id: int = 0, link_id: str = "", maps: bool = True, snap: bool = True, name: str = "") -> str:
    """Построить фасад в эскизе (одна отменяемая операция) и связать его с рецептом. body_id — существующая деталь (контур не создаётся).
    Возвращает id связи; при изменении размера детали refresh_links пересчитает фрезеровку."""
    link_id = link_id or hashlib.md5(f"{len(sk.facade_links)}-{x}-{y}-{W}-{H}-{len(sk.entities)}".encode()).hexdigest()[:6]
    ents = build(rc, W, H, thickness, x, y, tools, outer=not body_id, maps=maps)
    if snap:
        sk.snapshot()
    old = sk.get(body_id).link if body_id and sk.get(body_id) is not None else ""
    if old:                                                      # деталь уже была связана с рецептом — старую фрезеровку убираем
        sk.entities = [e for e in sk.entities if not (e.link == old and e.id != body_id)]
        sk.facade_links.pop(old, None)
    new_ids = []
    for e in ents:
        e.link = link_id
        new_ids.append(sk.add(e, snap=False).id)
    body = body_id or (new_ids[0] if new_ids else 0)
    if name and sk.get(body) is not None:
        sk.get(body).name = name
    if body_id:
        b = sk.get(body_id)
        if b is not None:
            b.link = link_id
    sk.facade_links[link_id] = {"recipe": rc.to_dict(), "body": body, "w": float(W), "h": float(H), "x": float(x), "y": float(y),
                                "thickness": float(thickness), "own_body": not body_id}
    return link_id


def refresh_links(sk, tools: dict | None = None, maps: bool = True) -> list:
    """Пересчитать фасады, у которых изменился размер детали (растянули в 3D / в эскизе). Возвращает id пересчитанных связей."""
    done = []
    for lid, lk in list(sk.facade_links.items()):
        body = sk.get(lk["body"])
        if body is None:
            sk.facade_links.pop(lid, None)
            continue
        x0, y0, x1, y1 = body.bbox()
        W, H = x1 - x0, y1 - y0
        if abs(W - lk["w"]) < 1e-6 and abs(H - lk["h"]) < 1e-6 and abs(x0 - lk["x"]) < 1e-6 and abs(y0 - lk["y"]) < 1e-6:
            continue
        rc = FacadeRecipe.from_dict(lk["recipe"])
        keep = {lk["body"]} if not lk.get("own_body", True) else set()
        sk.snapshot()
        sk.entities = [e for e in sk.entities if not (e.link == lid and e.id not in keep)]
        ents = build(rc, W, H, lk["thickness"], x0, y0, tools, outer=lk.get("own_body", True), maps=maps)
        ids = []
        for e in ents:
            e.link = lid
            ids.append(sk.add(e, snap=False).id)
        if lk.get("own_body", True) and ids:
            lk["body"] = ids[0]
        lk.update(w=W, h=H, x=x0, y=y0)
        done.append(lid)
    return done


def unlink(sk, link_id: str):
    sk.facade_links.pop(link_id, None)
    for e in sk.entities:
        if e.link == link_id:
            e.link = ""


# ---------------------------------------------------------------- список позиций
@dataclass
class Position:
    name: str = "Фасад"
    w: float = 400.0
    h: float = 700.0
    qty: int = 1
    recipe: str = ""
    thickness: float = 16.0


def layout_positions(positions: list, recipes: dict, default_recipe: str = "", x: float = 0.0, y: float = 0.0, gap: float = 40.0,
                     row_w: float = 3000.0) -> list:
    """Раскладка позиций рядами: [(Position, копия №, x, y, рецепт)]; qty копий — отдельные детали. recipes — {имя: FacadeRecipe}."""
    out = []
    cx, cy, row_h = x, y, 0.0
    for p in positions:
        rc = recipes.get(p.recipe) or recipes.get(default_recipe)
        if rc is None or p.w <= 0 or p.h <= 0:
            continue
        for n in range(max(1, int(p.qty))):
            if cx > x and cx + p.w > x + row_w:
                cx, cy, row_h = x, cy + row_h + gap, 0.0
            out.append((p, n + 1, cx, cy, rc))
            cx += p.w + gap
            row_h = max(row_h, p.h)
    return out


_SYN = {"name": ("имя", "название", "наименование", "деталь", "позиция", "name"),
        "w": ("ширина", "width", "w", "шир"),
        "h": ("высота", "длина", "height", "length", "h", "выс", "дл"),
        "qty": ("кол-во", "количество", "кол", "шт", "qty", "count"),
        "recipe": ("рецепт", "фасад", "тип", "recipe"),
        "thickness": ("толщина", "толщ", "thickness")}


def read_positions(path: str) -> list:
    """Позиции из Excel (.xlsx/.xls): первая строка с заголовками (имя, ширина, высота/длина, кол-во, рецепт, толщина) или столбцы по порядку."""
    rows = []
    if path.lower().endswith(".xls"):
        import xlrd
        sh = xlrd.open_workbook(path).sheet_by_index(0)
        rows = [[sh.cell_value(r, c) for c in range(sh.ncols)] for r in range(sh.nrows)]
    else:
        import openpyxl
        ws = openpyxl.load_workbook(path, data_only=True).worksheets[0]
        rows = [list(r) for r in ws.iter_rows(values_only=True)]
    rows = [r for r in rows if any(v not in (None, "") for v in r)]
    if not rows:
        return []
    head = [str(v).strip().lower() if v is not None else "" for v in rows[0]]
    col = {}
    for key, syns in _SYN.items():
        for i, hname in enumerate(head):
            if hname in syns or any(hname.startswith(sn) for sn in syns if len(sn) > 3):
                col.setdefault(key, i)
    has_head = "w" in col and "h" in col
    if not has_head:
        col = {"name": 0, "w": 1, "h": 2, "qty": 3, "recipe": 4}
    num = lambda v, d=0.0: float(str(v).replace(",", ".").replace(" ", "")) if str(v).strip() not in ("", "None") else d
    out = []
    for r in rows[1 if has_head else 0:]:
        def g(k):
            i = col.get(k)
            return r[i] if i is not None and i < len(r) else None
        try:
            w, h = num(g("w")), num(g("h"))
        except ValueError:
            continue
        if w <= 0 or h <= 0:
            continue
        out.append(Position(str(g("name") or f"Фасад {len(out) + 1}").strip(), w, h, max(1, int(num(g("qty"), 1))),
                            str(g("recipe") or "").strip(), num(g("thickness"), 16.0) or 16.0))
    return out


# ---------------------------------------------------------------- пресеты
def presets_path() -> str:
    return os.path.join(os.path.expanduser("~"), "Documents", "CatNesting", "facades.json")


def load_presets(path: str | None = None) -> list[FacadeRecipe]:
    try:
        with open(path or presets_path(), encoding="utf-8") as f:
            return [FacadeRecipe.from_dict(d) for d in json.load(f)]
    except (OSError, ValueError, TypeError):
        return default_presets()


def save_presets(items: list[FacadeRecipe], path: str | None = None):
    path = path or presets_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([r.to_dict() for r in items], f, ensure_ascii=False, indent=2)


def default_presets() -> list[FacadeRecipe]:
    return [FacadeRecipe("Рамка и филёнка"),
            FacadeRecipe("Рамка под стекло", kind="glass", frame=60),
            FacadeRecipe("Жалюзи", kind="louvers", frame=50, edge="none"),
            FacadeRecipe("Полоски", kind="strips", frame=40, edge="none", pitch=30, slat=6)]
