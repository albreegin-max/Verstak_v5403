"""Окно «3D-редактор»: детали эскиза как тела с цветными обработками, оси X Y Z, вращение/панорама/зум, привязки по 3D-точкам,
габаритная рамка с узлами (тянешь — деталь растягивается в эскизе) и разрез с размерами. Рисует QPainter'ом, без OpenGL.
Мышь: правая — вращение, средняя (или Shift+правая) — панорама, колесо — масштаб, левая — выбор детали / узлы рамки."""
from __future__ import annotations

import math
import re

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget)

from ..sketch import scene3d as sc
from ..sketch import shell3d as sh

AX = {"x": QColor(226, 84, 72), "y": QColor(104, 200, 92), "z": QColor(78, 140, 232)}
LIGHT = np.array([-0.45, -0.6, 0.66])
LIGHT /= np.linalg.norm(LIGHT)


def _shade(hexcol: str, normal, k: float = 0.55) -> QColor:
    c = QColor(hexcol)
    n = np.asarray(normal, float)
    ln = float(np.linalg.norm(n))
    f = 1.0 if ln < 1e-9 else k + (1 - k) * max(0.0, float(n @ LIGHT) / ln)
    return QColor(min(255, int(c.red() * f)), min(255, int(c.green() * f)), min(255, int(c.blue() * f)))


class Canvas3DEdit(QWidget):
    changed = Signal(object, object, object)            # деталь, старый габарит, новый габарит (после отпускания узла)
    shell_changed = Signal(int)                         # параметры гнутой панели изменены мышью (индекс)
    status = Signal(str)
    picked = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(520, 380)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.cam = sc.Camera()
        self.parts: list = []
        self.shells: list = []                           # ShellParam — гнутые панели (параметрические)
        self.sel_shell = -1
        self.show_flat = False                           # показывать развёртки вместо свёрнутых панелей
        self.sel = -1
        self.show_edges = True
        self.show_dims = True
        self.sec_axis, self.sec_val, self.sec_on = "y", 0.0, False
        self._faces: list = []
        self._snaps = np.zeros((0, 3))
        self._hover = None
        self._drag = None                                # ("orbit"|"pan"|"handle", ...)
        self._gizmo = None
        self._preview = None                             # (индекс, растянутая деталь)
        self._fitted = False

    # ---------- данные
    def set_parts(self, parts: list, keep_view: bool = True):
        self.parts = parts
        self.sel = min(self.sel, len(parts) - 1)
        self._rebuild()
        if not (keep_view and self._fitted):
            self.fit()

    def _rebuild(self):
        parts = list(self.parts)
        if self._preview is not None and 0 <= self._preview[0] < len(parts):
            parts[self._preview[0]] = self._preview[1]
        self._faces = []
        for i, p in enumerate(parts):
            self._faces += sc.part_faces(p, i)
        self._snaps = sc.snap_points(parts)
        extra = []
        for k, sp in enumerate(self.shells):
            offs = [0.0] + ([sp.thickness] if sp.two_layers else [])
            if self.show_flat:
                x = sp.cx + sh.shell_bbox(sp)[3] - sp.cx + 40.0
                for j, off in enumerate(offs):
                    fp = sh.dev_part3d(sp, off)
                    mn = np.vstack(fp.region).min(axis=0)
                    dxy = np.array([x, sp.cy]) - mn
                    fp = sc.Part3D(fp.name, fp.thickness, sp.z0, [lp + dxy for lp in fp.region],
                                   [sc.Op3D(o.kind, o.depth, o.back, [lp + dxy for lp in o.loops], o.tool) for o in fp.ops])
                    self._faces += sc.part_faces(fp, 1000 + k)
                    extra.append(sc.snap_points([fp]))
                    x = float(np.vstack(fp.region)[:, 0].max()) + sp.layer_gap
            else:
                for off in offs:
                    self._faces += sh.shell_faces(sp, 1000 + k, off)
                extra.append(sh.shell_snaps(sp))
        if extra:
            self._snaps = np.vstack([self._snaps] + extra) if len(self._snaps) else np.vstack(extra)
        self._cur = parts
        self._gizmo = sc.BoxGizmo(parts[self.sel].bbox()) if 0 <= self.sel < len(parts) else None
        self.update()

    def all_points(self) -> np.ndarray:
        pts = []
        for p in self.parts:
            x0, y0, z0, x1, y1, z1 = p.bbox()
            pts += [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
        for sp in self.shells:
            x0, y0, z0, x1, y1, z1 = sh.shell_bbox(sp, sp.thickness if sp.two_layers else 0.0)
            pts += [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]
        return np.array(pts, float)

    def fit(self):
        self.cam.w, self.cam.h = max(self.width(), 50), max(self.height(), 50)
        self.cam.cx = self.cam.cy = 0.0
        pts = self.all_points()
        if len(pts):
            ext = float(np.ptp(pts, axis=0).max())
            extra = np.array([[0, 0, 0], [ext * 0.18, 0, 0], [0, ext * 0.18, 0], [0, 0, ext * 0.18]]) + pts.min(axis=0)
            self.cam.fit(np.vstack([pts, extra]))
        self._fitted = True
        self.update()

    def preset(self, name: str):
        self.cam.preset(name)
        self.fit()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.cam.w, self.cam.h = max(self.width(), 50), max(self.height(), 50)
        if not self._fitted:
            self.fit()

    # ---------- мышь
    def _hit_part(self, pos) -> int:
        P = self._projected()
        for k in P["order"][::-1]:
            f = self._faces[k]
            if P["cull"][k] or (f.kind not in ("top", "bottom", "floor") and f.part < 1000):
                continue
            if self._path(P["loops"][k]).contains(pos):
                return f.part
        return -1

    def mousePressEvent(self, e):
        self.setFocus()
        pos = e.position()
        if e.button() == Qt.RightButton and not (e.modifiers() & Qt.ShiftModifier):
            self._drag = ("orbit", pos)
        elif e.button() == Qt.MiddleButton or (e.button() == Qt.RightButton and e.modifiers() & Qt.ShiftModifier):
            self._drag = ("pan", pos)
        elif e.button() == Qt.LeftButton:
            if 0 <= self.sel_shell < len(self.shells):
                sp = self.shells[self.sel_shell]
                hit = None
                for k, hp in sh.handle_points(sp).items():
                    q = self.cam.project(hp)
                    if math.hypot(q[0] - pos.x(), q[1] - pos.y()) <= 12:
                        hit = k
                        break
                if hit:
                    self._drag = ("shell", hit, sp.to_dict(), self.sel_shell)
                    return
            h = self._gizmo.pick(self.cam, pos.x(), pos.y()) if self._gizmo else None
            if h:
                o, d = self.cam.ray(pos.x(), pos.y())
                start = np.array(self._gizmo.handles()[h])
                self._drag = ("handle", h, start, sc.axis_param(start, sc.BoxGizmo.axis_of(h), o, d), tuple(self._gizmo.b), self.sel)
            else:
                i = self._hit_part(pos)
                if i >= 1000:
                    self.sel, self.sel_shell = -1, i - 1000
                else:
                    self.sel, self.sel_shell = i, -1
                self.picked.emit(i)
                self.shell_changed.emit(self.sel_shell)
                self._rebuild()

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self._drag is None:
            r = sc.pick_snap(self.cam, self._snaps, pos.x(), pos.y())
            self._hover = r[0] if r else None
            if r:
                x, y, z = r[0]
                self.status.emit(f"Точка привязки: X {x:.2f}  Y {y:.2f}  Z {z:.2f}")
            self.update()
            return
        kind = self._drag[0]
        if kind == "orbit":
            d = pos - self._drag[1]
            self.cam.orbit(d.x(), d.y())
            self._drag = ("orbit", pos)
        elif kind == "pan":
            d = pos - self._drag[1]
            self.cam.cx += d.x()
            self.cam.cy += d.y()
            self._drag = ("pan", pos)
        elif kind == "shell":
            _k, name, start, idx = self._drag
            o, dr = self.cam.ray(pos.x(), pos.y())
            new = sh.drag(self.shells[idx], name, o, dr, start)
            self.shells[idx] = new
            self.status.emit(f"Панель: R низ {new.r0:.1f}, R верх {new.r1:.1f}, высота {new.height:.1f}, угол {new.angle:.1f}°")
            self.shell_changed.emit(idx)
            self._rebuild()
        elif kind == "handle":
            _k, name, start, t0, bb0, idx = self._drag
            o, dr = self.cam.ray(pos.x(), pos.y())
            ax = sc.BoxGizmo.axis_of(name)
            t = sc.axis_param(start, ax, o, dr)
            val = float(start[{"x": 0, "y": 1, "z": 2}[name[0]]]) + (t - t0)
            r = sc.pick_snap(self.cam, self._snaps, pos.x(), pos.y())                 # привязка к 3D-точке по этой оси
            if r:
                val = float(r[0][{"x": 0, "y": 1, "z": 2}[name[0]]])
                self._hover = r[0]
            g = sc.BoxGizmo(bb0)
            g.set_face(name, val)
            self._preview = (idx, sc.scaled_part(self.parts[idx], g.b))
            sx, sy, sz = g.size()
            self.status.emit(f"Размеры: {sx:.1f} × {sy:.1f} × {sz:.1f} мм")
            self._rebuild()
        self.update()

    def mouseReleaseEvent(self, e):
        d = self._drag
        self._drag = None
        if d and d[0] == "handle" and self._preview is not None:
            idx, newp = self._preview
            old = self.parts[idx].bbox()
            new = newp.bbox()
            self._preview = None
            if any(abs(a - b) > 1e-6 for a, b in zip(old, new)):
                self.changed.emit(self.parts[idx], old, new)
            self._rebuild()

    def wheelEvent(self, e):
        k = 1.12 ** (e.angleDelta().y() / 120.0)
        self.cam.zoom_at(e.position().x(), e.position().y(), k)
        self.update()

    def mouseDoubleClickEvent(self, e):
        self.preset("iso")

    # ---------- рисование
    @staticmethod
    def _path(loops2d) -> QPainterPath:
        pa = QPainterPath()
        pa.setFillRule(Qt.OddEvenFill)
        for q in loops2d:
            pa.addPolygon(QPolygonF([QPointF(float(x), float(y)) for x, y in q]))
            pa.closeSubpath()
        return pa

    def _projected(self):
        loops, depth, cull = [], [], []
        view = self.cam.unproject(0, 0, -1.0) - self.cam.unproject(0, 0, 0.0)        # к зрителю
        for f in self._faces:
            L2 = []
            dsum, n = 0.0, 0
            for lp in f.loops:
                P = self.cam.project_many(lp)
                L2.append(P[:, :2])
                dsum += float(P[:, 2].sum())
                n += len(P)
            loops.append(L2)
            depth.append(dsum / max(n, 1))
            nn = np.asarray(f.normal, float)
            cull.append(f.kind in ("wall", "top", "bottom", "floor") and float(nn @ view) < -1e-6)
        order = sorted(range(len(self._faces)), key=lambda k: -depth[k])             # от дальних к ближним
        return {"loops": loops, "depth": depth, "cull": cull, "order": order}

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor(27, 30, 38))
        self._grid(p)
        if not self.parts:
            p.setPen(QColor(150, 158, 175))
            p.drawText(self.rect(), Qt.AlignCenter, "В эскизе нет деталей: нарисуйте контур на слое FK_<толщина>")
            return
        P = self._projected()
        many = len(self._faces) > 6000
        for k in P["order"]:
            f = self._faces[k]
            if P["cull"][k]:
                continue
            col = _shade(f.color, f.normal)
            p.setBrush(QBrush(col))
            p.setPen(QPen(QColor(20, 22, 28), 0.6) if (self.show_edges and not many) else Qt.NoPen)
            p.drawPath(self._path(P["loops"][k]))
        self._paint_overlay(p)
        p.end()

    def _grid(self, p: QPainter):
        pts = self.all_points()
        if not len(pts):
            return
        x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
        step = 10 ** math.floor(math.log10(max(x1 - x0, y1 - y0, 1.0) / 6))
        gx0, gy0 = math.floor((x0 - step * 2) / step) * step, math.floor((y0 - step * 2) / step) * step
        gx1, gy1 = x1 + step * 2, y1 + step * 2
        p.setPen(QPen(QColor(48, 54, 68), 1))
        z = min(float(pts[:, 2].min()), 0.0)
        x = gx0
        while x <= gx1:
            a, b = self.cam.project((x, gy0, z)), self.cam.project((x, gy1, z))
            p.drawLine(QPointF(a[0], a[1]), QPointF(b[0], b[1]))
            x += step
        y = gy0
        while y <= gy1:
            a, b = self.cam.project((gx0, y, z)), self.cam.project((gx1, y, z))
            p.drawLine(QPointF(a[0], a[1]), QPointF(b[0], b[1]))
            y += step
        # оси X Y Z из начала координат
        ext = max(x1 - x0, y1 - y0, 1.0) * 0.18
        o = self.cam.project((0, 0, 0))
        for name, v in (("x", (ext, 0, 0)), ("y", (0, ext, 0)), ("z", (0, 0, ext))):
            q = self.cam.project(v)
            p.setPen(QPen(AX[name], 2))
            p.drawLine(QPointF(o[0], o[1]), QPointF(q[0], q[1]))
            p.drawText(QPointF(q[0] + 4, q[1] - 4), name.upper())

    def _paint_overlay(self, p: QPainter):
        cur = getattr(self, "_cur", self.parts)
        if 0 <= self.sel < len(cur):
            part = cur[self.sel]
            g = sc.BoxGizmo(part.bbox())
            C = g.corners()
            idx = [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
            p.setPen(QPen(QColor(255, 122, 26), 1.4, Qt.DashLine))
            for a, b in idx:
                qa, qb = self.cam.project(C[a]), self.cam.project(C[b])
                p.drawLine(QPointF(qa[0], qa[1]), QPointF(qb[0], qb[1]))
            for k, hp in g.handles().items():
                q = self.cam.project(hp)
                p.setPen(QPen(QColor(20, 22, 28), 1))
                p.setBrush(QBrush(AX[k[0]]))
                p.drawRect(QRectF(q[0] - 5, q[1] - 5, 10, 10))
            if self.show_dims:
                self._dims(p, g.b)
        if 0 <= self.sel_shell < len(self.shells):
            sp = self.shells[self.sel_shell]
            cols = {"r0": AX["x"], "r1": AX["x"], "h": AX["z"], "ang": QColor(255, 122, 26)}
            names = {"r0": "R низ", "r1": "R верх", "h": "высота", "ang": "угол"}
            p.setFont(QFont("Segoe UI", 9))
            for k, hp in sh.handle_points(sp).items():
                q = self.cam.project(hp)
                p.setPen(QPen(QColor(20, 22, 28), 1))
                p.setBrush(QBrush(cols[k]))
                p.drawRect(QRectF(q[0] - 6, q[1] - 6, 12, 12))
                p.setPen(QColor(235, 238, 245))
                p.drawText(QPointF(q[0] + 9, q[1] - 7), names[k])
        if self.sec_on and 0 <= self.sel < len(cur):
            x0, y0, z0, x1, y1, z1 = cur[self.sel].bbox()
            v = self.sec_val
            quad = [(v, y0, z0), (v, y1, z0), (v, y1, z1), (v, y0, z1)] if self.sec_axis == "x" else [(x0, v, z0), (x1, v, z0), (x1, v, z1), (x0, v, z1)]
            poly = QPolygonF([QPointF(*self.cam.project(q)[:2]) for q in quad])
            p.setPen(QPen(QColor(255, 80, 80), 1.5))
            p.setBrush(QBrush(QColor(255, 80, 80, 45)))
            p.drawPolygon(poly)
        if self._hover is not None:
            q = self.cam.project(self._hover)
            p.setPen(QPen(QColor(255, 220, 60), 2))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(QPointF(q[0], q[1]), 6, 6)

    def _dims(self, p: QPainter, b):
        x0, y0, z0, x1, y1, z1 = b
        p.setFont(QFont("Segoe UI", 9))
        for a, c, txt, col in (((x0, y0, z0), (x1, y0, z0), f"{x1 - x0:.1f}", AX["x"]), ((x1, y0, z0), (x1, y1, z0), f"{y1 - y0:.1f}", AX["y"]),
                               ((x1, y1, z0), (x1, y1, z1), f"{z1 - z0:.1f}", AX["z"])):
            qa, qc = self.cam.project(a), self.cam.project(c)
            p.setPen(QPen(col, 1.2))
            p.drawLine(QPointF(qa[0], qa[1]), QPointF(qc[0], qc[1]))
            p.setPen(QColor(235, 238, 245))
            p.drawText(QPointF((qa[0] + qc[0]) / 2 + 6, (qa[1] + qc[1]) / 2 - 4), txt)


class SectionPanel(QWidget):
    """Разрез по линии: слои материала с размерами (ширина участков и высота слоя)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(150)
        self.rects: list = []
        self.title = ""

    def set_rects(self, rects: list, title: str = ""):
        self.rects, self.title = rects, title
        self.update()

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor(27, 30, 38))
        p.setPen(QColor(170, 178, 195))
        p.drawText(8, 16, self.title or "Разрез")
        if not self.rects:
            return
        u0 = min(r[0] for r in self.rects)
        u1 = max(r[1] for r in self.rects)
        z0 = min(r[2] for r in self.rects)
        z1 = max(r[3] for r in self.rects)
        W, H = self.width() - 60, self.height() - 60
        k = min(W / max(u1 - u0, 1e-6), H / max(z1 - z0, 1e-6))
        ox, oy = 30, self.height() - 26

        def X(u): return ox + (u - u0) * k
        def Y(z): return oy - (z - z0) * k
        p.setFont(QFont("Segoe UI", 8))
        for a, b, lo, hi, col in self.rects:
            p.setBrush(QBrush(QColor(col)))
            p.setPen(QPen(QColor(20, 22, 28), 1))
            p.drawRect(QRectF(X(a), Y(hi), (b - a) * k, (hi - lo) * k))
            p.setPen(QColor(235, 238, 245))
            if (b - a) * k > 34:
                p.drawText(QPointF(X(a) + 3, oy + 12), f"{b - a:.1f}")
            if (hi - lo) * k > 12 and (b - a) * k > 20:
                p.drawText(QPointF(X(a) + 3, Y(hi) + 11), f"{hi - lo:.1f}")


class ShellPanel(QWidget):
    """Правая панель «Гнутая деталь»: параметры выбранной панели (труба / конус / сектор), материал, фреза, развёртка."""
    edited = Signal()
    new_clicked = Signal()
    delete_clicked = Signal()
    circles_clicked = Signal()
    develop_clicked = Signal()
    flat_toggled = Signal(bool)

    FIELDS = (("r0", "R внутр. снизу", 150, 1, 5000), ("r1", "R внутр. сверху", 150, 1, 5000), ("height", "Высота", 300, 5, 5000),
              ("angle", "Угол, °", 90, 5, 360), ("thickness", "Толщина", 16, 2, 60), ("residual", "Остаток под канавкой", 1.5, 0.3, 20),
              ("pitch", "Шаг канавок (0 — авто)", 0, 0, 500), ("margin_a", "Отступ канавок снизу", 0, 0, 500), ("margin_b", "Отступ канавок сверху", 0, 0, 500))

    def __init__(self, tools, parent=None):
        super().__init__(parent)
        self.setFixedWidth(300)
        self._lock = False
        v = QVBoxLayout(self)
        v.addWidget(QLabel("<b>Гнутая деталь</b>"))
        row = QHBoxLayout()
        for txt, sig in (("Новая", self.new_clicked), ("Удалить", self.delete_clicked)):
            b = QPushButton(txt)
            b.clicked.connect(lambda _=False, sg=sig: sg.emit())
            row.addWidget(b)
        v.addLayout(row)
        bc = QPushButton("По выбранным круглым деталям эскиза")
        bc.setToolTip("Выберите в эскизе одну или две окружности (дно и крышка): радиус торца станет радиусом панели; разные радиусы дают конус")
        bc.clicked.connect(lambda: self.circles_clicked.emit())
        v.addWidget(bc)
        f = QFormLayout()
        v.addLayout(f)
        self.sp = {}
        for key, label, val, lo, hi in self.FIELDS:
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(1)
            s.setSingleStep(1.0)
            s.setValue(val)
            s.valueChanged.connect(self._ch)
            self.sp[key] = s
            f.addRow(label, s)
        self.cb_mat = QComboBox()
        self.cb_mat.addItem("— остаток по материалу —", None)
        for k, r in sh.MATERIAL_HINTS.items():
            self.cb_mat.addItem(f"{k}: ≈ {r:g} мм", r)
        self.cb_mat.currentIndexChanged.connect(self._mat)
        f.addRow("Материал (ориентир)", self.cb_mat)
        self.tools = [t for t in tools if t.kind in ("straight", "spiral_up", "spiral_down", "compression")] or list(tools)
        self.cb_tool = QComboBox()
        for t in self.tools:
            self.cb_tool.addItem(f"{t.name}  Ø{t.diameter:g}", t)
        self.cb_tool.currentIndexChanged.connect(self._ch)
        f.addRow("Фреза канавок", self.cb_tool)
        self.ck2 = QCheckBox("Двойной слой (наружная деталь: радиус + толщина)")
        self.ck2.toggled.connect(self._ch)
        v.addWidget(self.ck2)
        self.ck_flat = QCheckBox("Показать развёртку вместо свёрнутой")
        self.ck_flat.toggled.connect(lambda b: self.flat_toggled.emit(b))
        v.addWidget(self.ck_flat)
        self.lb = QLabel()
        self.lb.setWordWrap(True)
        v.addWidget(self.lb)
        bd = QPushButton("Развернуть на лист (в эскиз)")
        bd.clicked.connect(lambda: self.develop_clicked.emit())
        v.addWidget(bd)
        note = QLabel("Узлы в 3D: R низ / R верх (разные — конус), высота, угол. Канавки идут по образующим, деталь кладётся на станок канавками вверх. "
                      "Остаток по материалам — ориентир из открытых источников (Woodsmith, Fine Woodworking), делайте пробный образец.")
        note.setWordWrap(True)
        note.setStyleSheet("color: #8a90a0;")
        v.addWidget(note)
        v.addStretch(1)
        self.set_enabled(False)

    def set_enabled(self, on: bool):
        for w in list(self.sp.values()) + [self.cb_mat, self.cb_tool, self.ck2]:
            w.setEnabled(on)
        if not on:
            self.lb.setText("Выберите панель в 3D или нажмите «Новая».")

    def set_params(self, sp: "sh.ShellParam"):
        self._lock = True
        for k, w in self.sp.items():
            w.setValue(float(getattr(sp, k)))
        self.ck2.setChecked(sp.two_layers)
        i = next((j for j, t in enumerate(self.tools) if t.name == sp.tool), 0)
        if self.tools:
            self.cb_tool.setCurrentIndex(i)
        self._lock = False
        self.set_enabled(True)
        self.show_info(sp)

    def apply_to(self, sp: "sh.ShellParam") -> "sh.ShellParam":
        for k, w in self.sp.items():
            setattr(sp, k, w.value())
        sp.two_layers = self.ck2.isChecked()
        t = self.cb_tool.currentData()
        if t is not None:
            sp.tool, sp.tool_d = t.name, t.diameter
        return sp

    def show_info(self, sp: "sh.ShellParam"):
        pl = sh.plan(sp)
        txt = f"Канавок: {pl['n']}, шаг {pl['pitch']:.1f} мм, глубина {pl['depth']:.1f} мм, на канавку {pl['each_deg']:.1f}° (смыкание {pl['phi_deg']:.1f}°). "
        if pl["kind"] == "rect":
            txt += f"Развёртка: {pl['width']:.1f} × {sp.height:.1f} мм."
        else:
            txt += f"Конус: развёртка — сектор {math.degrees(pl['phi']):.1f}°, радиусы {pl['rho0']:.1f} / {pl['rho1']:.1f} мм."
        if pl["warn"]:
            txt += "<br><span style='color:#ff8a4a'>⚠ " + "; ".join(pl["warn"]) + "</span>"
        self.lb.setText(txt)

    def _ch(self, *_):
        if not self._lock:
            self.edited.emit()

    def _mat(self, *_):
        r = self.cb_mat.currentData()
        if r is not None and not self._lock:
            self.sp["residual"].setValue(float(r))


class Editor3DWindow(QWidget):
    """Окно 3D-редактора. sketch — модель эскиза; on_changed() вызывается после изменений в эскизе (чтобы вид эскиза обновился)."""

    def __init__(self, sketch, on_changed=None, parent=None, place_fn=None, selection_fn=None, tools=None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("3D-редактор")
        self.resize(1100, 760)
        self.sk = sketch
        self.on_changed = on_changed
        self.place_fn = place_fn                          # (ShellParam) -> (число, сообщение): положить развёртку в эскиз
        self.selection_fn = selection_fn                  # () -> [(радиус, cx, cy)] выбранных окружностей эскиза
        outer = QHBoxLayout(self)
        lay = QVBoxLayout()
        outer.addLayout(lay, 1)
        bar = QHBoxLayout()
        for name, txt in (("iso", "Изо"), ("top", "Сверху"), ("front", "Спереди"), ("right", "Справа"), ("left", "Слева"), ("back", "Сзади")):
            b = QPushButton(txt)
            b.clicked.connect(lambda _=False, n=name: self.cv.preset(n))
            bar.addWidget(b)
        bf = QPushButton("Вписать")
        bf.clicked.connect(lambda: self.cv.fit())
        bar.addWidget(bf)
        self.ck_edges = QCheckBox("Рёбра")
        self.ck_edges.setChecked(True)
        self.ck_dims = QCheckBox("Размеры")
        self.ck_dims.setChecked(True)
        bar.addWidget(self.ck_edges)
        bar.addWidget(self.ck_dims)
        br = QPushButton("Обновить из эскиза")
        br.clicked.connect(self.refresh)
        bar.addWidget(br)
        bar.addStretch(1)
        lay.addLayout(bar)
        self.cv = Canvas3DEdit()
        lay.addWidget(self.cv, 1)
        sec = QHBoxLayout()
        self.ck_sec = QCheckBox("Разрез")
        self.cb_axis = QComboBox()
        self.cb_axis.addItem("плоскостью Y = const (вид по X)", "y")
        self.cb_axis.addItem("плоскостью X = const (вид по Y)", "x")
        self.sp_sec = QDoubleSpinBox()
        self.sp_sec.setRange(-100000, 100000)
        self.sp_sec.setDecimals(1)
        self.sp_sec.setSuffix(" мм")
        self.sl_sec = QSlider(Qt.Horizontal)
        self.sl_sec.setRange(0, 1000)
        sec.addWidget(self.ck_sec)
        sec.addWidget(self.cb_axis)
        sec.addWidget(self.sp_sec)
        sec.addWidget(self.sl_sec, 1)
        lay.addLayout(sec)
        self.secp = SectionPanel()
        lay.addWidget(self.secp)
        self.lb = QLabel()
        self.lb.setWordWrap(True)
        self.lb.setText(self._legend())
        lay.addWidget(self.lb)
        self.panel = ShellPanel(tools or [])
        outer.addWidget(self.panel)
        self.panel.edited.connect(self._shell_edited)
        self.panel.new_clicked.connect(self._shell_new)
        self.panel.delete_clicked.connect(self._shell_delete)
        self.panel.circles_clicked.connect(self._shell_circles)
        self.panel.develop_clicked.connect(self._shell_develop)
        self.panel.flat_toggled.connect(self._shell_flat)
        self.cv.shell_changed.connect(self._shell_selected)
        self.cv.status.connect(lambda s: self.lb.setText(s))
        self.cv.changed.connect(self._apply_box)
        self.cv.picked.connect(lambda _i: self._section())
        self.ck_edges.toggled.connect(lambda v: (setattr(self.cv, "show_edges", v), self.cv.update()))
        self.ck_dims.toggled.connect(lambda v: (setattr(self.cv, "show_dims", v), self.cv.update()))
        self.ck_sec.toggled.connect(self._section)
        self.cb_axis.currentIndexChanged.connect(self._axis_changed)
        self.sp_sec.valueChanged.connect(self._spin_changed)
        self.sl_sec.valueChanged.connect(self._slide_changed)
        self.refresh(first=True)

    @staticmethod
    def _legend() -> str:
        return ("Правая кнопка — вращение, средняя / Shift+правая — панорама, колесо — масштаб, двойной щелчок — изо. Левая — выбрать деталь; "
                "потяните квадратный узел рамки — деталь растянется в эскизе (с привязкой к 3D-точкам). "
                "<span style='color:#d7b27c'>■</span> материал  <span style='color:#ffb030'>■</span> паз/выборка  "
                "<span style='color:#d050d0'>■</span> паз с обратной стороны  <span style='color:#5ade8c'>■</span> фаска  "
                "<span style='color:#5ac8ff'>■</span> радиус  <span style='color:#e060e0'>■</span> отверстие  <span style='color:#ffd24a'>■</span> рельеф")

    def refresh(self, first: bool = False):
        parts = sc.build_scene(self.sk)
        self.cv.set_parts(parts, keep_view=not first)
        if first and parts:
            self.cv.sel = 0
            self.cv._rebuild()
        self._axis_changed()

    # ---------- разрез
    def _sel_part(self):
        i = self.cv.sel
        return self.cv.parts[i] if 0 <= i < len(self.cv.parts) else None

    def _axis_changed(self, *_):
        p = self._sel_part()
        if p is not None:
            x0, y0, _z0, x1, y1, _z1 = p.bbox()
            axis = self.cb_axis.currentData()
            lo, hi = (y0, y1) if axis == "y" else (x0, x1)
            self.sp_sec.blockSignals(True)
            self.sp_sec.setValue((lo + hi) / 2)
            self.sp_sec.blockSignals(False)
            self.sl_sec.blockSignals(True)
            self.sl_sec.setValue(500)
            self.sl_sec.blockSignals(False)
        self._section()

    def _spin_changed(self, v):
        p = self._sel_part()
        if p is not None:
            x0, y0, _z0, x1, y1, _z1 = p.bbox()
            lo, hi = (y0, y1) if self.cb_axis.currentData() == "y" else (x0, x1)
            self.sl_sec.blockSignals(True)
            self.sl_sec.setValue(int(1000 * (v - lo) / max(hi - lo, 1e-9)))
            self.sl_sec.blockSignals(False)
        self._section()

    def _slide_changed(self, v):
        p = self._sel_part()
        if p is not None:
            x0, y0, _z0, x1, y1, _z1 = p.bbox()
            lo, hi = (y0, y1) if self.cb_axis.currentData() == "y" else (x0, x1)
            self.sp_sec.blockSignals(True)
            self.sp_sec.setValue(lo + (hi - lo) * v / 1000.0)
            self.sp_sec.blockSignals(False)
        self._section()

    def _section(self, *_):
        on = self.ck_sec.isChecked()
        p = self._sel_part()
        self.cv.sec_on, self.cv.sec_axis, self.cv.sec_val = on, self.cb_axis.currentData(), self.sp_sec.value()
        self.cv.update()
        if on and p is not None:
            axis = self.cb_axis.currentData()
            rects = sc.section(p, axis, self.sp_sec.value())
            self.secp.set_rects(rects, f"Разрез {'Y' if axis == 'y' else 'X'} = {self.sp_sec.value():.1f} мм, {p.name}, толщина {p.thickness:g}")
        else:
            self.secp.set_rects([], "Разрез выключен")

    # ---------- растяжение рамкой → эскиз
    def _apply_box(self, part, old, new):
        sk = self.sk
        ids = set(part.ids)
        for o in part.ops:
            ids |= set(o.ids)
        sx = (new[3] - new[0]) / max(old[3] - old[0], 1e-9)
        sy = (new[4] - new[1]) / max(old[4] - old[1], 1e-9)
        if abs(sx - 1) > 1e-9 or abs(sy - 1) > 1e-9:
            # неподвижная точка: сторона, которую не тянули (или центр масштаба так, чтобы старые границы перешли в новые)
            def fixed(o0, o1, n0, n1, s):
                return o0 if abs(n0 - o0) < 1e-9 else (o1 if abs(n1 - o1) < 1e-9 else o0)
            cx = fixed(old[0], old[3], new[0], new[3], sx)
            cy = fixed(old[1], old[4], new[1], new[4], sy)
            sk.resize(ids, sx, sy, cx, cy)
        if abs((new[5] - new[2]) - (old[5] - old[2])) > 1e-9:
            t = round(new[5] - new[2], 3)
            lay = re.sub(r"_[0-9.,]+$", f"_{t:g}", part.layer)
            if lay != part.layer:
                sk.move_to_layer(part.ids, lay)
        if self.on_changed:
            self.on_changed()
        self.refresh()

    # ---------- гнутая панель
    def _shell_selected(self, idx: int):
        if 0 <= idx < len(self.cv.shells):
            self.panel.set_params(self.cv.shells[idx])
        else:
            self.panel.set_enabled(False)

    def _shell_new(self, params=None):
        sp = params if isinstance(params, sh.ShellParam) else sh.ShellParam()
        if not isinstance(params, sh.ShellParam):
            pts = self.cv.all_points()
            if len(pts):
                sp.cx = float(pts[:, 0].max()) + sp.r0 + sp.thickness + 60.0
                sp.cy = float(pts[:, 1].min()) + sp.r0
            t = self.panel.cb_tool.currentData()
            if t is not None:
                sp.tool, sp.tool_d = t.name, t.diameter
            sp.thickness = self.panel.sp["thickness"].value()
        self.cv.shells.append(sp)
        self.cv.sel_shell, self.cv.sel = len(self.cv.shells) - 1, -1
        self.cv._rebuild()
        self.cv.fit()
        self.panel.set_params(sp)

    def _shell_delete(self):
        i = self.cv.sel_shell
        if 0 <= i < len(self.cv.shells):
            del self.cv.shells[i]
            self.cv.sel_shell = -1
            self.cv._rebuild()
            self.panel.set_enabled(False)

    def _shell_edited(self):
        i = self.cv.sel_shell
        if 0 <= i < len(self.cv.shells):
            self.panel.apply_to(self.cv.shells[i])
            self.panel.show_info(self.cv.shells[i])
            self.cv._rebuild()

    def _shell_flat(self, on: bool):
        self.cv.show_flat = on
        self.cv._rebuild()

    def _shell_circles(self):
        circles = self.selection_fn() if self.selection_fn else []
        if not circles:
            self.lb.setText("В эскизе выберите одну или две окружности (дно и крышка), затем нажмите кнопку ещё раз.")
            return
        r0, cx, cy = circles[0]
        r1 = circles[1][0] if len(circles) > 1 else r0
        h = self.panel.sp["height"].value()
        th = self.panel.sp["thickness"].value()
        sp = sh.from_circles(r0, r1, h, th, cx, cy, 360.0)
        t = self.panel.cb_tool.currentData()
        if t is not None:
            sp.tool, sp.tool_d = t.name, t.diameter
        sp.residual = self.panel.sp["residual"].value()
        self._shell_new(sp)
        self.lb.setText(f"Панель по торцам: R низ {r0:.1f}, R верх {r1:.1f} — подгоните высоту и угол узлами.")

    def _shell_develop(self):
        i = self.cv.sel_shell
        if not (0 <= i < len(self.cv.shells)):
            return
        if self.place_fn is None:
            self.lb.setText("Развёртка доступна из окна эскиза.")
            return
        n, msg = self.place_fn(self.cv.shells[i])
        self.lb.setText(msg)
        if self.on_changed:
            self.on_changed()
        self.refresh()
