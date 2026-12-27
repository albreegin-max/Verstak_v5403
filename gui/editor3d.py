"""Окно «3D-редактор»: детали эскиза как тела с цветными обработками, оси X Y Z, вращение/панорама/зум, привязки по 3D-точкам,
габаритная рамка с узлами (тянешь — деталь растягивается в эскизе) и разрез с размерами. Рисует QPainter'ом, без OpenGL.
Мышь: правая — вращение, средняя (или Shift+правая) — панорама, колесо — масштаб, левая — выбор детали / узлы рамки."""
from __future__ import annotations

import math
import re

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (QTabWidget, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget)

from ..sketch import facade as fc
from ..sketch import place3d as pl3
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
    shell_drag_started = Signal()                       # перед началом перетаскивания узла панели (для отмены)
    status = Signal(str)
    picked = Signal(int)
    place_changed = Signal()                            # положение (перенос) изменено мышью
    place_drag_started = Signal()
    sel_changed = Signal()
    recipe_dropped = Signal(int, str)                   # рецепт фасада брошен на деталь (индекс, название)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(520, 380)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.cam = sc.Camera()
        self.parts: list = []
        self.shells: list = []                           # ShellParam — гнутые панели (параметрические)
        self.sel_shell = -1
        self.show_flat = False                           # показывать развёртки вместо свёрнутых панелей
        self.frames: list = []                           # Frame3D — габаритные рамки-ориентиры
        self.pplace: dict = {}                           # положение деталей эскиза: ключ -> [tx,ty,tz,rx,ry,rz]
        self.sel_frame = -1
        self.pick_cb = None                              # ожидание клика по точке привязки: callback(точка)
        self._snap_sets: list = []
        self._snap_excl = None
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

    # ---------- элементы сцены и их положение
    @staticmethod
    def part_key(p):
        return min(p.ids) if p.ids else p.name

    def _shell_bb(self, sp):
        bbs = [sh.shell_bbox(sp, o) for o in sh.layer_offsets(sp)]
        return tuple(min(b[i] for b in bbs) if i < 3 else max(b[i] for b in bbs) for i in range(6))

    def item_bbox(self, kind, i):
        """Габарит элемента в его собственных координатах (до положения)."""
        if kind == "p":
            return tuple(self._cur[i].bbox()) if 0 <= i < len(getattr(self, "_cur", [])) else None
        if kind == "s":
            return self._shell_bb(self.shells[i]) if 0 <= i < len(self.shells) else None
        if kind == "f":
            return self.frames[i].bbox() if 0 <= i < len(self.frames) else None
        return None

    def item_place(self, kind, i) -> list:
        if kind == "p":
            return pl3.norm_place(self.pplace.get(self.part_key(self.parts[i]) if 0 <= i < len(self.parts) else None))
        if kind == "s":
            return pl3.norm_place(self.shells[i].place) if 0 <= i < len(self.shells) else [0.0] * 6
        if kind == "f":
            return pl3.norm_place(self.frames[i].place) if 0 <= i < len(self.frames) else [0.0] * 6
        return [0.0] * 6

    def set_item_place(self, kind, i, v):
        v = [float(x) for x in v]
        if kind == "p" and 0 <= i < len(self.parts):
            key = self.part_key(self.parts[i])
            if pl3.is_identity(v):
                self.pplace.pop(key, None)
            else:
                self.pplace[key] = v
        elif kind == "s" and 0 <= i < len(self.shells):
            self.shells[i].place = v
        elif kind == "f" and 0 <= i < len(self.frames):
            self.frames[i].place = v

    def item_matrix(self, kind, i) -> np.ndarray:
        b = self.item_bbox(kind, i)
        return pl3.matrix(self.item_place(kind, i), pl3.bbox_centre(b)) if b else np.eye(4)

    def sel_item(self):
        if 0 <= self.sel < len(self.parts):
            return ("p", self.sel)
        if 0 <= self.sel_shell < len(self.shells):
            return ("s", self.sel_shell)
        if 0 <= self.sel_frame < len(self.frames):
            return ("f", self.sel_frame)
        return None

    def select(self, kind, i):
        self.sel, self.sel_shell, self.sel_frame = (i if kind == "p" else -1), (i if kind == "s" else -1), (i if kind == "f" else -1)

    def world_bbox(self, kind, i):
        b = self.item_bbox(kind, i)
        return pl3.world_bbox(b, self.item_place(kind, i)) if b else None

    def _rebuild(self):
        parts = list(self.parts)
        if self._preview is not None and 0 <= self._preview[0] < len(parts):
            parts[self._preview[0]] = self._preview[1]
        self._faces = []
        self._snap_sets = []
        self._cur = parts
        for i, p in enumerate(parts):
            M = self.item_matrix("p", i)
            fs = sc.part_faces(p, i)
            self._faces += fs if pl3.is_identity(self.item_place("p", i)) else pl3.transform_faces(fs, M)
            self._snap_sets.append((("p", i), pl3.apply_pts(M, sc.snap_points([p]))))
        for k, sp in enumerate(self.shells):
            offs = sh.layer_offsets(sp)
            M = self.item_matrix("s", k)
            ident = pl3.is_identity(sp.place)
            fs, snaps = [], []
            if self.show_flat:
                x = sp.cx + sh.shell_bbox(sp)[3] - sp.cx + 40.0
                for j, off in enumerate(offs):
                    fp = sh.dev_part3d(sp, off)
                    mn = np.vstack(fp.region).min(axis=0)
                    dxy = np.array([x, sp.cy]) - mn
                    fp = sc.Part3D(fp.name, fp.thickness, sp.z0, [lp + dxy for lp in fp.region],
                                   [sc.Op3D(o.kind, o.depth, o.back, [lp + dxy for lp in o.loops], o.tool) for o in fp.ops])
                    self._faces += sc.part_faces(fp, 1000 + k)
                    snaps.append(sc.snap_points([fp]))
                    x = float(np.vstack(fp.region)[:, 0].max()) + sp.layer_gap
                self._snap_sets.append((("s", k), np.vstack(snaps) if snaps else np.zeros((0, 3))))
                continue
            for off in offs:
                fs += sh.shell_faces(sp, 1000 + k, off)
            self._faces += fs if ident else pl3.transform_faces(fs, M)
            self._snap_sets.append((("s", k), pl3.apply_pts(M, sh.shell_snaps(sp))))
        for k, fr in enumerate(self.frames):
            self._snap_sets.append((("f", k), pl3.frame_snaps(fr)))
        self._update_snaps()
        self._gizmo = None
        it = self.sel_item()
        if it and not pl3.has_rotation(self.item_place(*it)) and it[0] in ("p", "f"):
            self._gizmo = sc.BoxGizmo(self.world_bbox(*it))
        self.update()

    def _update_snaps(self):
        pts = [P for owner, P in self._snap_sets if len(P) and owner != self._snap_excl]
        self._snaps = np.vstack(pts) if pts else np.zeros((0, 3))

    def all_points(self) -> np.ndarray:
        pts = []
        for kind, n in (("p", len(self.parts)), ("s", len(self.shells)), ("f", len(self.frames))):
            for i in range(n):
                b = self.world_bbox(kind, i) if kind != "p" or i < len(getattr(self, "_cur", [])) else None
                if b is None:
                    b = self.parts[i].bbox() if kind == "p" else None
                if b:
                    pts += [(x, y, z) for x in (b[0], b[3]) for y in (b[1], b[4]) for z in (b[2], b[5])]
        return np.array(pts, float) if pts else np.zeros((0, 3))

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

    def _hit_frame(self, pos) -> int:
        best = None
        q = np.array([pos.x(), pos.y()])
        for k, fr in enumerate(self.frames):
            C = pl3.world_corners(fr.bbox(), fr.place)
            for a, b in pl3.FRAME_EDGES:
                pa, pb = np.array(self.cam.project(C[a])[:2]), np.array(self.cam.project(C[b])[:2])
                ab = pb - pa
                L2 = float(ab @ ab)
                t = 0.0 if L2 < 1e-9 else min(1.0, max(0.0, float((q - pa) @ ab) / L2))
                d = float(np.hypot(*(pa + t * ab - q)))
                if d < 7 and (best is None or d < best[1]):
                    best = (k, d)
        return best[0] if best else -1

    def dragEnterEvent(self, e):
        if e.mimeData().hasText():
            e.acceptProposedAction()

    def dragMoveEvent(self, e):
        e.acceptProposedAction()

    def dropEvent(self, e):
        i = self._hit_part(e.position())
        if 0 <= i < 1000 and e.mimeData().hasText():
            e.acceptProposedAction()
            self.recipe_dropped.emit(i, e.mimeData().text())
        else:
            self.status.emit("Бросьте рецепт на деталь (плоскую, не на гнутую панель).")

    def _arrow_gizmo(self):
        it = self.sel_item()
        if not it or self.show_flat:
            return None
        b = self.world_bbox(*it)
        c = pl3.bbox_centre(b)
        ext = max(b[3] - b[0], b[4] - b[1], b[5] - b[2], 1.0)
        return pl3.MoveGizmo(c, ext * 0.75 + 20.0 / max(self.cam.zoom, 1e-9) * 3)

    def mousePressEvent(self, e):
        self.setFocus()
        pos = e.position()
        if e.button() == Qt.RightButton and not (e.modifiers() & Qt.ShiftModifier):
            self._drag = ("orbit", pos)
        elif e.button() == Qt.MiddleButton or (e.button() == Qt.RightButton and e.modifiers() & Qt.ShiftModifier):
            self._drag = ("pan", pos)
        elif e.button() == Qt.LeftButton:
            if self.pick_cb is not None:
                r = sc.pick_snap(self.cam, self._snaps, pos.x(), pos.y())
                if r:
                    cb, self.pick_cb = self.pick_cb, None
                    cb(tuple(float(v) for v in r[0]))
                else:
                    self.status.emit("Нет точки привязки под курсором — подведите к углу, середине ребра или центру грани (Esc — отмена).")
                return
            if 0 <= self.sel_shell < len(self.shells):
                sp = self.shells[self.sel_shell]
                M = self.item_matrix("s", self.sel_shell)
                hit = None
                for k, hp in sh.handle_points(sp).items():
                    q = self.cam.project(pl3.apply_pts(M, [hp])[0])
                    if math.hypot(q[0] - pos.x(), q[1] - pos.y()) <= 12:
                        hit = k
                        break
                if hit:
                    self.shell_drag_started.emit()
                    self._drag = ("shell", hit, sp.to_dict(), self.sel_shell, M)
                    return
            it = self.sel_item()
            h = self._gizmo.pick(self.cam, pos.x(), pos.y()) if self._gizmo else None
            if h and it:
                o, d = self.cam.ray(pos.x(), pos.y())
                start = np.array(self._gizmo.handles()[h])
                t = np.array(self.item_place(*it)[:3])
                bb0 = tuple(self._gizmo.b[i] - t[i % 3] for i in range(6))        # габарит в собственных координатах
                if it[0] == "f":
                    self.place_drag_started.emit()
                self._drag = ("handle", h, start, sc.axis_param(start, sc.BoxGizmo.axis_of(h), o, d), bb0, it, t)
                return
            ag = self._arrow_gizmo()
            ax = ag.pick(self.cam, pos.x(), pos.y()) if ag else None
            if ax and it:
                o, d = self.cam.ray(pos.x(), pos.y())
                M = self.item_matrix(*it)
                pts = pl3.apply_pts(M, np.array(sc.bbox_snaps(self.item_bbox(*it)), float))
                P2 = self.cam.project_many(pts)
                ref = pts[int(np.hypot(P2[:, 0] - pos.x(), P2[:, 1] - pos.y()).argmin())]
                self.place_drag_started.emit()
                self._snap_excl = it
                self._update_snaps()
                self._drag = ("move", ax, it, list(self.item_place(*it)), sc.axis_param(ag.o, ag.AX[ax], o, d), ref, ag.o.copy())
                return
            i = self._hit_part(pos)
            f = self._hit_frame(pos) if i < 0 else -1
            if f >= 0:
                self.select("f", f)
            elif i >= 1000:
                self.select("s", i - 1000)
            elif i >= 0:
                self.select("p", i)
            else:
                self.select("p", -1)
            self.picked.emit(i)
            self.shell_changed.emit(self.sel_shell)
            self.sel_changed.emit()
            self._rebuild()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape and self.pick_cb is not None:
            self.pick_cb = None
            self.status.emit("Выбор точки отменён.")
        else:
            super().keyPressEvent(e)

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
            _k, name, start, idx, M = self._drag
            o, dr = self.cam.ray(pos.x(), pos.y())
            if not pl3.is_identity(M - np.eye(4)):
                o, dr = pl3.to_local_ray(M, o, dr)
            new = sh.drag(self.shells[idx], name, o, dr, start)
            new.place = list(self.shells[idx].place)
            self.shells[idx] = new
            self.status.emit(f"Панель: R низ {new.r0:.1f}, R верх {new.r1:.1f}, высота {new.height:.1f}, угол {new.angle:.1f}°")
            self.shell_changed.emit(idx)
            self._rebuild()
        elif kind == "move":
            _k, ax, it, pl0, t0, ref, origin = self._drag
            i = "xyz".index(ax)
            o, dr = self.cam.ray(pos.x(), pos.y())
            delta = sc.axis_param(origin, pl3.MoveGizmo.AX[ax], o, dr) - t0
            r = sc.pick_snap(self.cam, self._snaps, pos.x(), pos.y())
            self._hover = None
            if r:
                delta = float(r[0][i] - ref[i])
                self._hover = r[0]
            v = list(pl0)
            v[i] = pl0[i] + delta
            self.set_item_place(*it, v)
            self.status.emit(f"Перенос по {ax.upper()}: {delta:+.2f} мм  (положение {v[0]:.1f}, {v[1]:.1f}, {v[2]:.1f})")
            self.place_changed.emit()
            self._rebuild()
        elif kind == "handle":
            _k, name, start, t0, bb0, it, tv = self._drag
            o, dr = self.cam.ray(pos.x(), pos.y())
            ax = sc.BoxGizmo.axis_of(name)
            ia = {"x": 0, "y": 1, "z": 2}[name[0]]
            t = sc.axis_param(start, ax, o, dr)
            val = float(start[ia]) + (t - t0)
            r = sc.pick_snap(self.cam, self._snaps, pos.x(), pos.y())                 # привязка к 3D-точке по этой оси
            if r:
                val = float(r[0][ia])
                self._hover = r[0]
            g = sc.BoxGizmo(bb0)
            g.set_face(name, val - tv[ia])
            if it[0] == "p":
                self._preview = (it[1], sc.scaled_part(self.parts[it[1]], g.b))
            else:
                self.frames[it[1]].set_bbox(g.b)
                self.place_changed.emit()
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
        elif d and d[0] == "move":
            self._snap_excl = None
            self._rebuild()
            self.place_changed.emit()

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
        if not self.parts and not self.shells and not self.frames:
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
            p.setPen(QPen(QColor(20, 22, 28), 0.6) if (self.show_edges and not many and f.edge) else (QPen(col, 0.8) if f.kind == 'wall' else Qt.NoPen))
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
        idx = pl3.FRAME_EDGES
        for k, fr in enumerate(self.frames):               # габаритные рамки-ориентиры
            C = pl3.world_corners(fr.bbox(), fr.place)
            on = k == self.sel_frame
            p.setPen(QPen(QColor(255, 122, 26) if on else QColor(90, 200, 210), 1.6 if on else 1.2, Qt.SolidLine if on else Qt.DashLine))
            for a, b in idx:
                qa, qb = self.cam.project(C[a]), self.cam.project(C[b])
                p.drawLine(QPointF(qa[0], qa[1]), QPointF(qb[0], qb[1]))
            q = self.cam.project(C[0])
            p.setPen(QColor(150, 220, 225))
            p.drawText(QPointF(q[0] + 4, q[1] - 6), fr.name)
        it = self.sel_item()
        if it and it[0] in ("p", "f"):
            C = pl3.world_corners(self.item_bbox(*it), self.item_place(*it))
            if it[0] == "p":
                p.setPen(QPen(QColor(255, 122, 26), 1.4, Qt.DashLine))
                for a, b in idx:
                    qa, qb = self.cam.project(C[a]), self.cam.project(C[b])
                    p.drawLine(QPointF(qa[0], qa[1]), QPointF(qb[0], qb[1]))
        if self._gizmo is not None:
            g = self._gizmo
            for k, hp in g.handles().items():
                q = self.cam.project(hp)
                p.setPen(QPen(QColor(20, 22, 28), 1))
                p.setBrush(QBrush(AX[k[0]]))
                p.drawRect(QRectF(q[0] - 5, q[1] - 5, 10, 10))
            if self.show_dims:
                self._dims(p, g.b)
        ag = self._arrow_gizmo()
        if ag is not None:                                 # стрелки переноса
            o = self.cam.project(ag.o)
            for name, tip in ag.tips().items():
                q = self.cam.project(tip)
                p.setPen(QPen(AX[name], 2.4))
                p.drawLine(QPointF(o[0], o[1]), QPointF(q[0], q[1]))
                p.setBrush(QBrush(AX[name]))
                p.drawEllipse(QPointF(q[0], q[1]), 5, 5)
                p.setPen(QColor(235, 238, 245))
                p.drawText(QPointF(q[0] + 7, q[1] - 5), name.upper())
        if 0 <= self.sel_shell < len(self.shells):
            sp = self.shells[self.sel_shell]
            M = self.item_matrix("s", self.sel_shell)
            cols = {"r0": AX["x"], "r1": AX["x"], "h": AX["z"], "ang": QColor(255, 122, 26)}
            names = {"r0": "R низ", "r1": "R верх", "h": "высота", "ang": "угол"}
            p.setFont(QFont("Segoe UI", 9))
            for k, hp in sh.handle_points(sp).items():
                q = self.cam.project(pl3.apply_pts(M, [hp])[0])
                p.setPen(QPen(QColor(20, 22, 28), 1))
                p.setBrush(QBrush(cols[k]))
                p.drawRect(QRectF(q[0] - 6, q[1] - 6, 12, 12))
                p.setPen(QColor(235, 238, 245))
                p.drawText(QPointF(q[0] + 9, q[1] - 7), names[k])
        if self.sec_on and 0 <= self.sel < len(cur):
            x0, y0, z0, x1, y1, z1 = cur[self.sel].bbox()
            v = self.sec_val
            quad = [(v, y0, z0), (v, y1, z0), (v, y1, z1), (v, y0, z1)] if self.sec_axis == "x" else [(x0, v, z0), (x1, v, z0), (x1, v, z1), (x0, v, z1)]
            quad = pl3.apply_pts(self.item_matrix("p", self.sel), np.array(quad, float))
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
              ("pitch", "Шаг канавок (0 — авто)", 0, 0, 500), ("margin_l", "Отступ слева (без канавок)", 0, 0, 2000), ("margin_r", "Отступ справа (без канавок)", 0, 0, 2000))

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
        self.cb_layers = QComboBox()
        for k, txt in (("single", "Одинарная"), ("outer", "Двойной слой: вторая деталь СНАРУЖИ (R + толщина)"), ("inner", "Двойной слой: вторая деталь ВНУТРИ (R − толщина)")):
            self.cb_layers.addItem(txt, k)
        self.cb_layers.currentIndexChanged.connect(self._ch)
        v.addWidget(self.cb_layers)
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
        for w in list(self.sp.values()) + [self.cb_mat, self.cb_tool, self.cb_layers]:
            w.setEnabled(on)
        if not on:
            self.lb.setText("Выберите панель в 3D или нажмите «Новая».")

    def set_params(self, sp: "sh.ShellParam"):
        self._lock = True
        for k, w in self.sp.items():
            w.setValue(float(getattr(sp, k)))
        self.cb_layers.setCurrentIndex(max(0, self.cb_layers.findData(sp.layers)))
        i = next((j for j, t in enumerate(self.tools) if t.name == sp.tool), 0)
        if self.tools:
            self.cb_tool.setCurrentIndex(i)
        self._lock = False
        self.set_enabled(True)
        self.show_info(sp)

    def apply_to(self, sp: "sh.ShellParam") -> "sh.ShellParam":
        for k, w in self.sp.items():
            setattr(sp, k, w.value())
        sp.layers = self.cb_layers.currentData() or "single"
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


class PlacePanel(QWidget):
    """Правая панель «Положение / рамки»: положение выбранного тела (угол габарита и повороты), габаритные рамки-ориентиры."""
    pos_edited = Signal()
    rot_edited = Signal()
    size_edited = Signal()
    reset_clicked = Signal()
    new_frame = Signal()
    frame_from_sel = Signal()
    delete_frame = Signal()
    pick_point = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(300)
        self._lock = False
        v = QVBoxLayout(self)
        self.lb_item = QLabel("<b>Положение</b>")
        self.lb_item.setWordWrap(True)
        v.addWidget(self.lb_item)

        def spin(lo, hi, val=0.0, dec=1, suf=" мм"):
            sb = QDoubleSpinBox()
            sb.setRange(lo, hi)
            sb.setDecimals(dec)
            sb.setValue(val)
            sb.setSuffix(suf)
            return sb

        f = QFormLayout()
        v.addLayout(f)
        self.pos = {k: spin(-1e6, 1e6) for k in "xyz"}
        for k, lab in (("x", "X (угол габарита)"), ("y", "Y"), ("z", "Z")):
            f.addRow(lab, self.pos[k])
            self.pos[k].valueChanged.connect(lambda _=0: None if self._lock else self.pos_edited.emit())
        self.rot = {k: spin(-360, 360, 0, 1, "°") for k in "xyz"}
        for k, lab in (("x", "Поворот вокруг X"), ("y", "вокруг Y"), ("z", "вокруг Z")):
            f.addRow(lab, self.rot[k])
            self.rot[k].valueChanged.connect(lambda _=0: None if self._lock else self.rot_edited.emit())
        br = QPushButton("Сбросить положение")
        br.setToolTip("Вернуть деталь на место, как в эскизе")
        br.clicked.connect(lambda: self.reset_clicked.emit())
        v.addWidget(br)
        note = QLabel("Тяните цветные стрелки X Y Z у выбранного тела — перенос по оси с привязкой к точкам других тел. "
                      "Положение хранится в 3D, эскиз 2D не меняется.")
        note.setWordWrap(True)
        note.setStyleSheet("color: #8a90a0;")
        v.addWidget(note)
        v.addSpacing(8)
        v.addWidget(QLabel("<b>Габаритная рамка</b>"))
        g = QFormLayout()
        v.addLayout(g)
        self.size = {"x": spin(1, 1e5, 600), "y": spin(1, 1e5, 400), "z": spin(1, 1e5, 300)}
        for k, lab in (("x", "Длина (X)"), ("y", "Ширина (Y)"), ("z", "Высота (Z)")):
            g.addRow(lab, self.size[k])
            self.size[k].valueChanged.connect(lambda _=0: None if self._lock else self.size_edited.emit())
        self.ins = {k: spin(-1e6, 1e6) for k in "xyz"}
        for k, lab in (("x", "Точка вставки X"), ("y", "Y"), ("z", "Z")):
            g.addRow(lab, self.ins[k])
        bp = QPushButton("Взять точку вставки привязкой в 3D…")
        bp.setToolTip("Затем кликните в 3D по точке привязки (угол, середина ребра, центр грани). Esc — отмена")
        bp.clicked.connect(lambda: self.pick_point.emit())
        v.addWidget(bp)
        for txt, sig, tip in (("Создать рамку", self.new_frame, "Рамка с этими размерами в точке вставки. Её можно двигать стрелками и растягивать узлами; к ней работают привязки"),
                              ("Рамка по габариту выбранного", self.frame_from_sel, "Рамка-копия габарита выбранного тела"),
                              ("Удалить выбранную рамку", self.delete_frame, "")):
            b = QPushButton(txt)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, sg=sig: sg.emit())
            v.addWidget(b)
        v.addStretch(1)

    def set_state(self, title: str, pos=None, rot=None, size=None):
        self._lock = True
        self.lb_item.setText(f"<b>Положение</b>: {title}")
        for k, w in self.pos.items():
            w.setEnabled(pos is not None)
        for k, w in self.rot.items():
            w.setEnabled(rot is not None)
        if pos is not None:
            for k, val in zip("xyz", pos):
                self.pos[k].setValue(float(val))
        if rot is not None:
            for k, val in zip("xyz", rot):
                self.rot[k].setValue(float(val))
        if size is not None:
            for k, val in zip("xyz", size):
                self.size[k].setValue(float(val))
        self._lock = False


class Editor3DWindow(QWidget):
    """Окно 3D-редактора. sketch — модель эскиза; on_changed() вызывается после изменений в эскизе (чтобы вид эскиза обновился)."""

    def __init__(self, sketch, on_changed=None, parent=None, place_fn=None, selection_fn=None, tools=None, ids_fn=None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("3D-редактор")
        self.resize(1100, 760)
        self.sk = sketch
        self.on_changed = on_changed
        self.place_fn = place_fn                          # (ShellParam) -> (число, сообщение): положить развёртку в эскиз
        self.ids_fn = ids_fn                              # () -> id выбранных в эскизе объектов
        self.selection_fn = selection_fn                  # () -> [(радиус, cx, cy)] выбранных окружностей эскиза
        outer = QHBoxLayout(self)
        lay = QVBoxLayout()
        outer.addLayout(lay, 1)
        bar = QHBoxLayout()
        bu = QPushButton("↶ Отменить")
        bu.setToolTip("Ctrl+Z")
        bu.clicked.connect(self.undo)
        br_ = QPushButton("↷ Вернуть")
        br_.setToolTip("Ctrl+Y / Ctrl+Shift+Z")
        br_.clicked.connect(self.redo)
        bar.addWidget(bu)
        bar.addWidget(br_)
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
        br.clicked.connect(self._refresh_btn)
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
        self.pp = PlacePanel()
        self.tabs = QTabWidget()
        self.tabs.addTab(self.pp, "Положение / рамки")
        self.tabs.addTab(self.panel, "Гнутая деталь")
        from .facade_panel import FacadePanel
        self.fp = FacadePanel(tools or [])
        self.tabs.addTab(self.fp, "Фасады")
        self.tabs.setFixedWidth(360)
        self._tools = {t.name: t for t in (tools or [])}
        self.fp.apply_clicked.connect(self._fp_apply)
        self.fp.new_clicked.connect(self._fp_new)
        self.fp.unlink_clicked.connect(self._fp_unlink)
        self.fp.custom_clicked.connect(self._fp_custom)
        self.fp.create_all.connect(self._fp_create_all)
        outer.addWidget(self.tabs)
        for nm, fn in (("pos_edited", self._pp_pos), ("rot_edited", self._pp_rot), ("size_edited", self._pp_size), ("reset_clicked", self._pp_reset),
                       ("new_frame", self._pp_new_frame), ("frame_from_sel", self._pp_frame_from_sel), ("delete_frame", self._pp_delete_frame),
                       ("pick_point", self._pp_pick)):
            getattr(self.pp, nm).connect(fn)
        self.panel.edited.connect(self._shell_edited)
        self.panel.new_clicked.connect(self._shell_new)
        self.panel.delete_clicked.connect(self._shell_delete)
        self.panel.circles_clicked.connect(self._shell_circles)
        self.panel.develop_clicked.connect(self._shell_develop)
        self.panel.flat_toggled.connect(self._shell_flat)
        for lst, attr in ((self.cv.shells, "shells3d"), (self.cv.frames, "frames3d"), (self.cv.pplace, "place3d")):
            if not hasattr(self.sk, attr):
                setattr(self.sk, attr, lst)
        self.cv.shells, self.cv.frames, self.cv.pplace = self.sk.shells3d, self.sk.frames3d, self.sk.place3d
        self.cv.shell_changed.connect(self._shell_selected)
        self.cv.place_changed.connect(self._pp_refresh)
        self.cv.place_drag_started.connect(lambda: self._push("shell"))
        self.cv.sel_changed.connect(self._on_sel)
        self.cv.recipe_dropped.connect(self._fp_drop)
        self.cv.status.connect(lambda s: self.lb.setText(s))
        self.cv.changed.connect(self._apply_box)
        self.cv.picked.connect(lambda _i: self._section())
        self.ck_edges.toggled.connect(lambda v: (setattr(self.cv, "show_edges", v), self.cv.update()))
        self.ck_dims.toggled.connect(lambda v: (setattr(self.cv, "show_dims", v), self.cv.update()))
        self.ck_sec.toggled.connect(self._section)
        self.cb_axis.currentIndexChanged.connect(self._axis_changed)
        self.sp_sec.valueChanged.connect(self._spin_changed)
        self.sl_sec.valueChanged.connect(self._slide_changed)
        self._undo: list = []
        self._redo: list = []
        self._last_push = (None, 0.0)
        self.cv.shell_drag_started.connect(lambda: self._push("shell"))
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
            self.cv.select("p", 0)
            self.cv._rebuild()
        self._axis_changed()
        self._pp_refresh()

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
        n0 = len(sk._undo)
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
        fc.refresh_links(sk, self._tools)                        # связанные фасады: фрезеровка под новый размер
        for _ in range(len(sk._undo) - n0):                      # сколько записей отмены добавил эскиз — столько и маркеров
            self._undo.append(("sketch", None))
        self._redo.clear()
        if self.on_changed:
            self.on_changed()
        self.refresh()

    # ---------- положение и рамки
    def _on_sel(self):
        it = self.cv.sel_item()
        if it and it[0] == "s":
            self.tabs.setCurrentWidget(self.panel)
        elif it:
            self.tabs.setCurrentWidget(self.pp)
        self._pp_refresh()
        self._fp_sel()

    def _pp_refresh(self):
        cv = self.cv
        it = cv.sel_item()
        if not it:
            self.pp.set_state("ничего не выбрано")
            return
        kind, i = it
        w = cv.world_bbox(kind, i)
        pl = cv.item_place(kind, i)
        name = {"p": lambda: cv.parts[i].name, "s": lambda: cv.shells[i].name, "f": lambda: cv.frames[i].name}[kind]()
        size = (cv.frames[i].sx, cv.frames[i].sy, cv.frames[i].sz) if kind == "f" else None
        self.pp.set_state(name, pos=w[:3], rot=pl[3:], size=size)

    def _pp_pos(self):
        it = self.cv.sel_item()
        if not it:
            return
        self._push("shell", key=("pos", it))
        b, pl = self.cv.item_bbox(*it), self.cv.item_place(*it)
        v = pl3.set_min_corner(b, pl, *(self.pp.pos[k].value() for k in "xyz"))
        self.cv.set_item_place(*it, v)
        self.cv._rebuild()

    def _pp_rot(self):
        it = self.cv.sel_item()
        if not it:
            return
        self._push("shell", key=("rot", it))
        v = list(self.cv.item_place(*it))
        v[3:] = [self.pp.rot[k].value() for k in "xyz"]
        self.cv.set_item_place(*it, v)
        self.cv._rebuild()
        self._pp_refresh()

    def _pp_size(self):
        it = self.cv.sel_item()
        if it and it[0] == "f":
            self._push("shell", key=("size", it))
            fr = self.cv.frames[it[1]]
            fr.sx, fr.sy, fr.sz = (self.pp.size[k].value() for k in "xyz")
            self.cv._rebuild()
            self._pp_refresh()

    def _pp_reset(self):
        it = self.cv.sel_item()
        if it:
            self._push("shell")
            self.cv.set_item_place(*it, [0.0] * 6)
            self.cv._rebuild()
            self._pp_refresh()

    def _add_frame(self, fr):
        self._push("shell")
        self.cv.frames.append(fr)
        self.cv.select("f", len(self.cv.frames) - 1)
        self.cv._rebuild()
        self.cv.fit()
        self.tabs.setCurrentWidget(self.pp)
        self._pp_refresh()

    def _pp_new_frame(self):
        pp = self.pp
        self._add_frame(pl3.Frame3D(f"Рамка {len(self.cv.frames) + 1}", *(pp.ins[k].value() for k in "xyz"), *(pp.size[k].value() for k in "xyz")))

    def _pp_frame_from_sel(self):
        it = self.cv.sel_item()
        if not it:
            self.lb.setText("Сначала выберите тело.")
            return
        w = self.cv.world_bbox(*it)
        fr = pl3.Frame3D(f"Рамка {len(self.cv.frames) + 1}")
        fr.set_bbox(w)
        self._add_frame(fr)

    def _pp_delete_frame(self):
        i = self.cv.sel_frame
        if 0 <= i < len(self.cv.frames):
            self._push("shell")
            del self.cv.frames[i]
            self.cv.select("p", -1)
            self.cv._rebuild()
            self._pp_refresh()

    def _pp_pick(self):
        def got(pt):
            for k, v in zip("xyz", pt):
                self.pp.ins[k].setValue(float(v))
            self.lb.setText(f"Точка вставки: {pt[0]:.2f}, {pt[1]:.2f}, {pt[2]:.2f}")
        self.cv.pick_cb = got
        self.cv.setFocus()
        self.lb.setText("Кликните в 3D по точке привязки (угол, середина ребра, центр грани). Esc — отмена.")

    # ---------- фасады: рецепты, связь с деталью, список позиций
    def _sk_op(self, fn):
        """Выполнить правку эскиза: сколько записей отмены добавил эскиз — столько маркеров в истории окна."""
        n0 = len(self.sk._undo)
        res = fn()
        for _ in range(len(self.sk._undo) - n0):
            self._undo.append(("sketch", None))
        self._redo.clear()
        if self.on_changed:
            self.on_changed()
        self.refresh()
        return res

    def _refresh_btn(self):
        n = self._sk_op(lambda: fc.refresh_links(self.sk, self._tools))
        self.lb.setText(f"Пересчитано связанных фасадов: {len(n)}." if n else "Обновлено из эскиза.")

    def _part_body(self, part):
        ents = [e for e in (self.sk.get(i) for i in part.ids) if e is not None and e.is_closed()]
        if not ents:
            return None

        def area(e):
            b = e.bbox()
            return (b[2] - b[0]) * (b[3] - b[1])
        return max(ents, key=area)

    def _fp_sel(self):
        """Выбрана деталь: показать размеры и рецепт, если она связана."""
        p = self._sel_part()
        if p is None:
            return
        body = self._part_body(p)
        if body is None:
            return
        x0, y0, x1, y1 = body.bbox()
        lk = self.sk.facade_links.get(body.link) if body.link else None
        txt = "Связана с рецептом «%s»: размер изменишь — фрезеровка пересчитается." % lk["recipe"].get("name", "") if lk else "Не связана с рецептом."
        self.fp.set_size(x1 - x0, y1 - y0, p.thickness, txt)

    def _fp_apply(self, rc):
        p = self._sel_part()
        body = self._part_body(p) if p is not None else None
        if body is None:
            self.lb.setText("Сначала выберите плоскую деталь в 3D.")
            return
        x0, y0, x1, y1 = body.bbox()
        lid = self._sk_op(lambda: fc.apply_recipe(self.sk, rc, x0, y0, x1 - x0, y1 - y0, p.thickness, self._tools, body_id=body.id, maps=True))
        self.lb.setText(f"Рецепт «{rc.name}» применён к детали «{p.name}» ({x1 - x0:.0f} × {y1 - y0:.0f}), связь {lid}.")

    def _fp_drop(self, idx: int, name: str):
        rc = self.fp.recipe_by_name(name)
        if rc is None or not (0 <= idx < len(self.cv.parts)):
            return
        self.cv.select("p", idx)
        self.cv._rebuild()
        self.fp.set_recipe(rc)
        self._fp_apply(rc)

    def _free_spot(self):
        if not self.sk.entities:
            return 0.0, 0.0
        bs = [e.bbox() for e in self.sk.entities]
        return max(b[2] for b in bs) + 50.0, min(b[1] for b in bs)

    def _fp_new(self, rc, W, H, th):
        x, y = self._free_spot()
        self._sk_op(lambda: fc.apply_recipe(self.sk, rc, x, y, W, H, th, self._tools, maps=True))
        self.cv.fit()
        self.lb.setText(f"Фасад «{rc.name}» {W:.0f} × {H:.0f} создан в эскизе.")

    def _fp_unlink(self):
        p = self._sel_part()
        body = self._part_body(p) if p is not None else None
        if body is None or not body.link:
            self.lb.setText("У выбранной детали нет связи с рецептом.")
            return
        self._sk_op(lambda: (self.sk.snapshot(), fc.unlink(self.sk, body.link)))
        self.lb.setText("Связь разорвана: фрезеровка осталась обычными векторами.")

    def _fp_custom(self):
        p = self._sel_part()
        body = self._part_body(p) if p is not None else None
        sel_ids = set(self.ids_fn()) if self.ids_fn else set()
        if body is None or not sel_ids:
            self.lb.setText("Выберите деталь в 3D и нужные линии в эскизе (они должны лежать внутри детали), затем нажмите кнопку.")
            return
        ents = [self.sk.get(i) for i in sel_ids if i != body.id]
        ents = [e for e in ents if e is not None]
        if not ents:
            return
        x0, y0, x1, y1 = body.bbox()
        if not self.fp.capture(ents, x0, y0, x1 - x0, y1 - y0):
            self.lb.setText("У этого фасада при текущих рамках нет окна — опора от окна невозможна.")
            return
        self.lb.setText(f"Вензель добавлен ({len(ents)} объектов): опора выбрана по месту рисунка. Правьте опору, сдвиг, зеркала и повтор ниже "
                        "или тяните его мышью в предпросмотре; затем примените рецепт.")

    def _fp_create_all(self, positions, default):
        recipes = {r.name: r for r in self.fp.presets}
        cur = self.fp.recipe()
        cur.name = default or cur.name
        recipes[cur.name] = cur
        lay = fc.layout_positions(positions, recipes, cur.name, *self._free_spot())
        if not lay:
            self.lb.setText("Нечего создавать: проверьте рецепты и размеры.")
            return

        def go():
            self.sk.snapshot()
            for p, n, x, y, rc in lay:
                nm = p.name if p.qty <= 1 else f"{p.name} ({n})"
                fc.apply_recipe(self.sk, rc, x, y, p.w, p.h, p.thickness, self._tools, maps=True, snap=False, name=nm)
        self._sk_op(go)
        self.cv.fit()
        self.lb.setText(f"Создано фасадов: {len(lay)}.")

    # ---------- гнутая панель
    def _shell_selected(self, idx: int):
        if 0 <= idx < len(self.cv.shells):
            self.panel.set_params(self.cv.shells[idx])
        else:
            self.panel.set_enabled(False)

    def _shell_new(self, params=None):
        self._push("shell")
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
        self.cv.select("s", len(self.cv.shells) - 1)
        self.tabs.setCurrentWidget(self.panel)
        self.cv._rebuild()
        self.cv.fit()
        self.panel.set_params(sp)

    def _shell_delete(self):
        i = self.cv.sel_shell
        if 0 <= i < len(self.cv.shells):
            self._push("shell")
            del self.cv.shells[i]
            self.cv.sel_shell = -1
            self.cv._rebuild()
            self.panel.set_enabled(False)

    def _shell_edited(self):
        i = self.cv.sel_shell
        if 0 <= i < len(self.cv.shells):
            self._push("shell", key=("edit", i))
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

    # ---------- отмена / возврат (гнутые панели и растяжение рамкой)
    def _state(self) -> dict:
        return {"shells": [sp.to_dict() for sp in self.cv.shells], "sel": self.cv.sel_shell,
                "frames": [f.to_dict() for f in self.cv.frames], "pplace": {k: list(v) for k, v in self.cv.pplace.items()}}

    def _push(self, kind: str, key=None):
        import time
        now = time.time()
        if key is not None and self._last_push[0] == key and now - self._last_push[1] < 1.0:
            self._last_push = (key, now)                              # серия правок одного поля — одна запись отмены
            return
        self._last_push = (key, now)
        self._undo.append((kind, self._state() if kind == "shell" else None))
        self._redo.clear()
        if len(self._undo) > 100:
            self._undo.pop(0)

    def _restore(self, st: dict):
        self.cv.shells[:] = [sh.ShellParam.from_dict(d) for d in st["shells"]]
        self.cv.frames[:] = [pl3.Frame3D.from_dict(d) for d in st.get("frames", [])]
        self.cv.pplace.clear()
        self.cv.pplace.update({k: list(v) for k, v in st.get("pplace", {}).items()})
        self.cv.sel_shell = st["sel"] if st["sel"] < len(self.cv.shells) else -1
        if self.cv.sel_frame >= len(self.cv.frames):
            self.cv.sel_frame = -1
        self.cv._rebuild()
        self._shell_selected(self.cv.sel_shell)
        self._pp_refresh()

    def undo(self):
        if not self._undo:
            self.lb.setText("Отменять нечего.")
            return
        kind, st = self._undo.pop()
        if kind == "shell":
            self._redo.append(("shell", self._state()))
            self._restore(st)
        elif self.sk.undo():
            self._redo.append(("sketch", None))
            self._after_sketch()
        self.lb.setText("Отменено.")

    def redo(self):
        if not self._redo:
            self.lb.setText("Возвращать нечего.")
            return
        kind, st = self._redo.pop()
        if kind == "shell":
            self._undo.append(("shell", self._state()))
            self._restore(st)
        elif self.sk.redo():
            self._undo.append(("sketch", None))
            self._after_sketch()
        self.lb.setText("Возвращено.")

    def _after_sketch(self):
        if self.on_changed:
            self.on_changed()
        self.refresh()

    def keyPressEvent(self, e):
        ctrl = bool(e.modifiers() & Qt.ControlModifier)
        if ctrl and e.key() == Qt.Key_Z and not (e.modifiers() & Qt.ShiftModifier):
            self.undo()
        elif ctrl and (e.key() == Qt.Key_Y or (e.key() == Qt.Key_Z and e.modifiers() & Qt.ShiftModifier)):
            self.redo()
        else:
            super().keyPressEvent(e)
