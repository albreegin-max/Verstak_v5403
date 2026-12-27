"""Вкладка «Фасады» 3D-редактора: библиотека рецептов (перетаскивается на деталь), форма рецепта с правилами рамки,
профилем кромки по сечению и своими векторами, предпросмотр и список позиций (создать все фасады разом)."""
from __future__ import annotations

import copy

from PySide6.QtCore import QMimeData, Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QHBoxLayout, QInputDialog,
                               QLabel, QLineEdit, QListWidget, QMessageBox, QPushButton, QScrollArea, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from ..sketch import facade as fc
from .facade_dialog import _Preview

NUM = (  # поле рецепта, подпись, мин, макс
    ("frame", "Рамка общая", 0, 1000), ("frame_left", "Рамка слева (−1 общая)", -1, 1000), ("frame_right", "Рамка справа", -1, 1000),
    ("frame_top", "Рамка сверху", -1, 1000), ("frame_bottom", "Рамка снизу", -1, 1000),
    ("frame_min", "Рамка не уже", 0, 500), ("frame_max", "Рамка не шире", 5, 1000),
    ("frame_share", "…и не больше доли меньшей стороны (0 — нет)", 0, 1),
    ("corner_r", "Скругление углов детали", 0, 500), ("inner_r", "Скругление углов окна", 0, 500), ("rise", "Арка сверху (стрела)", 0, 1000),
    ("panel_depth", "Филёнка: глубина", 0.5, 100), ("edge_size", "Фаска/радиус кромки: размер", 0.2, 50),
    ("rebate", "Четверть под стекло: ширина", 1, 100), ("rebate_depth", "Четверть: глубина (с изнанки)", 0.5, 100),
    ("pitch", "Жалюзи/полоски: шаг", 2, 500), ("slat", "Ширина прорези/канавки", 0.5, 200), ("margin", "Отступ от края окна", 0, 500),
    ("strip_depth", "Канавки: глубина", 0.2, 100))
TOOLS_F = (("panel_tool", "Филёнка: фреза"), ("edge_tool", "Фреза кромки (фаска/радиус)"), ("rebate_tool", "Четверть: фреза"),
           ("strip_tool", "Канавки: фреза"))


class LibList(QListWidget):
    """Библиотека рецептов: перетаскивание отдаёт название рецепта текстом — бросить на деталь в 3D."""

    def mimeData(self, items):
        m = QMimeData()
        m.setText(items[0].text() if items else "")
        return m


class FacadePanel(QWidget):
    apply_clicked = Signal(object)                  # рецепт -> выбранной детали
    new_clicked = Signal(object, float, float, float)
    unlink_clicked = Signal()
    custom_clicked = Signal()                       # взять выбранное в эскизе как свой вектор
    create_all = Signal(list, str)                  # позиции, рецепт по умолчанию
    changed = Signal()

    def __init__(self, tools, parent=None):
        super().__init__(parent)
        self.tools = {t.name: t for t in tools}
        self.presets = fc.load_presets()
        self.custom: list = []
        self._busy = False
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        lay0 = QVBoxLayout(self)
        lay0.setContentsMargins(0, 0, 0, 0)
        lay0.addWidget(scroll)
        body = QWidget()
        scroll.setWidget(body)
        v = QVBoxLayout(body)

        v.addWidget(QLabel("<b>Библиотека</b> — потяните рецепт на деталь в 3D"))
        self.lib = LibList()
        self.lib.setDragEnabled(True)
        self.lib.setDragDropMode(QAbstractItemView.DragOnly)
        self.lib.setMaximumHeight(110)
        v.addWidget(self.lib)
        row = QHBoxLayout()
        for txt, fn in (("Сохранить как…", self._save_preset), ("Удалить", self._del_preset)):
            b = QPushButton(txt)
            b.clicked.connect(fn)
            row.addWidget(b)
        v.addLayout(row)
        self.preview = _Preview()
        self.preview.setMinimumSize(260, 220)
        v.addWidget(self.preview)

        f = QFormLayout()
        v.addLayout(f)
        self.cb_kind = QComboBox()
        for k, t in fc.KINDS.items():
            self.cb_kind.addItem(t, k)
        f.addRow("Тип", self.cb_kind)
        self.sp = {}
        for key, label, lo, hi in NUM:
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(2 if key == "frame_share" else 1)
            s.setSingleStep(0.05 if key == "frame_share" else 1.0)
            self.sp[key] = s
            f.addRow(label, s)
            s.valueChanged.connect(self._changed)
        self.cb_tools = {}
        for key, label in TOOLS_F:
            c = QComboBox()
            c.addItem("— по глубине (слой NZ_) —", "")
            for n, t in self.tools.items():
                c.addItem(f"{n}  Ø{t.diameter:g}", n)
            self.cb_tools[key] = c
            f.addRow(label, c)
            c.currentIndexChanged.connect(self._changed)
        self.cb_edge = QComboBox()
        for k, t in fc.EDGES.items():
            self.cb_edge.addItem(t, k)
        f.addRow("Профиль кромки окна", self.cb_edge)
        self.cb_prof = QComboBox()
        for k, t in fc.PROFILES.items():
            self.cb_prof.addItem(t, k)
        self.cb_prof.addItem("Свои точки", "custom")
        self.sp_pw = QDoubleSpinBox()
        self.sp_pw.setRange(1, 200)
        self.sp_pw.setValue(12)
        self.sp_pw.setSuffix(" мм")
        self.sp_pd = QDoubleSpinBox()
        self.sp_pd.setRange(0.2, 60)
        self.sp_pd.setValue(4)
        self.sp_pd.setSuffix(" мм")
        self.ed_prof = QLineEdit()
        self.ed_prof.setPlaceholderText("расстояние:глубина; … например 0:4; 6:2; 12:0")
        self.ed_prof.setToolTip("Сечение кромки: расстояние от края окна наружу (в рамку) и глубина в этой точке, через «;». "
                                "Сечение можно начертить в эскизе и снять по точкам.")
        self.cb_prof_tool = QComboBox()
        for n, t in self.tools.items():
            if t.kind in ("ball", "v_bit", "roundover", "custom"):
                self.cb_prof_tool.addItem(f"{n}  Ø{t.diameter:g}", n)
        if self.cb_prof_tool.count() == 0:
            self.cb_prof_tool.addItem("— нет фасонных фрез —", "")
        f.addRow("Сечение", self.cb_prof)
        f.addRow("Ширина сечения", self.sp_pw)
        f.addRow("Глубина сечения", self.sp_pd)
        f.addRow("Точки сечения", self.ed_prof)
        f.addRow("Фасонная фреза сечения", self.cb_prof_tool)
        self.ck_vert = QCheckBox("жалюзи/полоски вдоль высоты")
        f.addRow("", self.ck_vert)
        for w in (self.cb_kind, self.cb_edge, self.cb_prof, self.cb_prof_tool):
            w.currentIndexChanged.connect(self._changed)
        for w in (self.sp_pw, self.sp_pd):
            w.valueChanged.connect(self._changed)
        self.ed_prof.textEdited.connect(lambda _t: (self._set(self.cb_prof, "custom"), self._changed()))
        self.ck_vert.toggled.connect(self._changed)

        v.addWidget(QLabel("<b>Свои векторы</b> (элементы рецепта)"))
        self.lst_custom = QListWidget()
        self.lst_custom.setMaximumHeight(80)
        v.addWidget(self.lst_custom)
        row = QHBoxLayout()
        bc = QPushButton("Добавить выбранное из эскиза")
        bc.setToolTip("Выделите в эскизе линии/контуры внутри фасада. Они запомнятся от выбранной опорной точки и будут повторяться в любом размере")
        bc.clicked.connect(lambda: self.custom_clicked.emit())
        bd = QPushButton("Убрать")
        bd.clicked.connect(self._del_custom)
        row.addWidget(bc, 1)
        row.addWidget(bd)
        v.addLayout(row)
        row = QHBoxLayout()
        self.cb_ref = QComboBox()
        for k, t in fc.REFS.items():
            self.cb_ref.addItem("Новый вензель — опора от " + t, k)
        self.cb_ref.setToolTip("К чему пришить новый элемент: к габариту фасада или к окну у рамки. Опорная точка (угол, середина стороны, центр) "
                               "выбирается автоматически по месту рисунка и правится ниже")
        row.addWidget(self.cb_ref, 1)
        v.addLayout(row)
        ef = QFormLayout()
        v.addLayout(ef)
        self.cb_ax, self.cb_ay = QComboBox(), QComboBox()
        for k, t in fc.AX_NAMES.items():
            self.cb_ax.addItem(t, k)
        for k, t in fc.AY_NAMES.items():
            self.cb_ay.addItem(t, k)
        ef.addRow("Опора по X", self.cb_ax)
        ef.addRow("Опора по Y", self.cb_ay)

        def esp(lo, hi, val, dec=1, suf=" мм"):
            sb = QDoubleSpinBox()
            sb.setRange(lo, hi)
            sb.setDecimals(dec)
            sb.setValue(val)
            sb.setSuffix(suf)
            return sb
        self.sp_dx, self.sp_dy = esp(-5000, 5000, 0), esp(-5000, 5000, 0)
        self.sp_sc = esp(0.05, 20, 1.0, 2, " ×")
        ef.addRow("Сдвиг X от опоры", self.sp_dx)
        ef.addRow("Сдвиг Y от опоры", self.sp_dy)
        ef.addRow("Масштаб рисунка", self.sp_sc)
        self.ck_mx = QCheckBox("зеркало по горизонтали (слева ↔ справа)")
        self.ck_my = QCheckBox("зеркало по вертикали (сверху ↔ снизу)")
        self.ck_mx.setToolTip("Копия по другую сторону. Обе галочки — во все 4 угла")
        ef.addRow(self.ck_mx)
        ef.addRow(self.ck_my)
        self.cb_rep = QComboBox()
        for k, t in (("", "без повтора"), ("x", "повтор вдоль X"), ("y", "повтор вдоль Y")):
            self.cb_rep.addItem(t, k)
        self.sp_n = QDoubleSpinBox()
        self.sp_n.setRange(1, 200)
        self.sp_n.setDecimals(0)
        self.sp_n.setValue(1)
        self.sp_step = esp(0, 5000, 0)
        self.sp_step.setToolTip("0 — равномерно по всей стороне; иначе шаг от опорной точки")
        ef.addRow("Повтор", self.cb_rep)
        ef.addRow("Штук", self.sp_n)
        ef.addRow("Шаг (0 — равномерно)", self.sp_step)
        self.sp_minw, self.sp_minh = esp(0, 5000, 0), esp(0, 5000, 0)
        ef.addRow("Не ставить, если ширина фасада меньше", self.sp_minw)
        ef.addRow("…или высота меньше", self.sp_minh)
        self.ck_stretch = QCheckBox("растягивать вместе с фасадом")
        ef.addRow(self.ck_stretch)
        self.elem_w = (self.cb_ax, self.cb_ay, self.sp_dx, self.sp_dy, self.sp_sc, self.ck_mx, self.ck_my, self.cb_rep, self.sp_n, self.sp_step,
                       self.sp_minw, self.sp_minh, self.ck_stretch)
        for w in self.elem_w:
            (w.currentIndexChanged if isinstance(w, QComboBox) else w.toggled if isinstance(w, QCheckBox) else w.valueChanged).connect(self._item_opts)
        self.lst_custom.currentRowChanged.connect(self._show_item)
        self.preview.drag_cb = self._drag_item
        self._enable_elem(False)

        v.addWidget(QLabel("<b>Размер и применение</b>"))
        g = QFormLayout()
        v.addLayout(g)
        self.sp_w = self._size(400)
        self.sp_h = self._size(700)
        self.sp_t = self._size(16)
        g.addRow("Ширина", self.sp_w)
        g.addRow("Высота", self.sp_h)
        g.addRow("Толщина", self.sp_t)
        self.lb_link = QLabel("")
        self.lb_link.setWordWrap(True)
        v.addWidget(self.lb_link)
        for txt, fn, tip in (("Применить к выбранной детали", lambda: self.apply_clicked.emit(self.recipe()),
                              "Деталь получает фрезеровку по рецепту и остаётся связанной с ним: изменишь размер — фрезеровка пересчитается"),
                             ("Создать новый фасад (ширина × высота)", lambda: self.new_clicked.emit(self.recipe(), self.sp_w.value(), self.sp_h.value(), self.sp_t.value()), ""),
                             ("Разорвать связь с рецептом", lambda: self.unlink_clicked.emit(), "Фрезеровка остаётся обычными векторами, но больше не пересчитывается")):
            b = QPushButton(txt)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            v.addWidget(b)

        v.addWidget(QLabel("<b>Список позиций</b>"))
        self.tbl = QTableWidget(0, 5)
        self.tbl.setHorizontalHeaderLabels(["Имя", "Ширина", "Высота", "Кол-во", "Рецепт"])
        self.tbl.setMinimumHeight(140)
        v.addWidget(self.tbl)
        row = QHBoxLayout()
        for txt, fn in (("+ строка", lambda: self._add_row()), ("− строка", self._del_row), ("Из Excel…", self._import)):
            b = QPushButton(txt)
            b.clicked.connect(fn)
            row.addWidget(b)
        v.addLayout(row)
        bc = QPushButton("Создать все фасады из списка")
        bc.setToolTip("Каждая позиция (и каждая копия по количеству) — отдельная деталь справа от нарисованного, с рецептом из столбца «Рецепт» "
                      "(пусто — рецепт, выбранный выше)")
        bc.clicked.connect(self._create_all)
        v.addWidget(bc)
        v.addStretch(1)
        self._fill_lib()
        self.lib.currentRowChanged.connect(self._load_preset)
        self._load_preset()

    # ---- виджеты
    @staticmethod
    def _size(val):
        s = QDoubleSpinBox()
        s.setRange(1, 20000)
        s.setDecimals(1)
        s.setValue(val)
        s.setSuffix(" мм")
        return s

    @staticmethod
    def _set(c: QComboBox, data):
        c.setCurrentIndex(max(c.findData(data), 0))

    # ---- рецепт <-> форма
    def _profile_points(self) -> list:
        kind = self.cb_prof.currentData()
        if kind == "custom":
            pts = []
            for part in self.ed_prof.text().split(";"):
                if ":" in part:
                    a, b = part.split(":", 1)
                    try:
                        pts.append((float(a.replace(",", ".")), float(b.replace(",", "."))))
                    except ValueError:
                        pass
            return sorted(pts)
        return fc.profile_preset(kind, self.sp_pw.value(), self.sp_pd.value())

    def recipe(self) -> fc.FacadeRecipe:
        rc = fc.FacadeRecipe(name=self.current_name() or "Фасад", kind=self.cb_kind.currentData(), edge=self.cb_edge.currentData(),
                             vertical=self.ck_vert.isChecked(), profile_tool=self.cb_prof_tool.currentData() or "")
        for k, s in self.sp.items():
            setattr(rc, k, s.value())
        for k, c in self.cb_tools.items():
            setattr(rc, k, c.currentData() or "")
        rc.profile = self._profile_points() if rc.edge == "profile" else []
        rc.custom = copy.deepcopy(self.custom)
        return rc

    def current_name(self) -> str:
        it = self.lib.currentItem()
        return it.text() if it else ""

    def set_recipe(self, r: fc.FacadeRecipe):
        self._busy = True
        try:
            self._set(self.cb_kind, r.kind)
            self._set(self.cb_edge, r.edge)
            for k, s in self.sp.items():
                s.setValue(float(getattr(r, k)))
            for k, c in self.cb_tools.items():
                self._set(c, getattr(r, k))
            self._set(self.cb_prof_tool, r.profile_tool)
            self.ck_vert.setChecked(r.vertical)
            self._set(self.cb_prof, "custom")
            self.ed_prof.setText("; ".join(f"{a:g}:{b:g}" for a, b in r.profile))
            if r.profile:
                self.sp_pw.setValue(max(a for a, _ in r.profile) or 12)
                self.sp_pd.setValue(max(b for _, b in r.profile) or 4)
            self.custom = copy.deepcopy(r.custom)
            self._fill_custom()
        finally:
            self._busy = False
        self._changed()

    def set_size(self, W: float, H: float, th: float, link_text: str = ""):
        self._busy = True
        self.sp_w.setValue(W)
        self.sp_h.setValue(H)
        self.sp_t.setValue(th)
        self._busy = False
        self.lb_link.setText(link_text)
        self._changed()

    def _changed(self, *_):
        if self._busy:
            return
        try:
            tools = self.tools
            ents = fc.build(self.recipe(), self.sp_w.value(), self.sp_h.value(), self.sp_t.value(), 0.0, 0.0, tools, True)
        except Exception:  # noqa: BLE001 — предпросмотр не должен ронять окно
            ents = []
        self.preview.set_entities(ents)
        self.changed.emit()

    # ---- свои векторы
    def add_custom_item(self, item: dict):
        self.custom.append(item)
        self._fill_custom()
        self.lst_custom.setCurrentRow(len(self.custom) - 1)
        self._changed()

    def _fill_custom(self):
        self.lst_custom.blockSignals(True)
        self.lst_custom.clear()
        for it in self.custom:
            self.lst_custom.addItem(f"{it.get('name', 'Вектор')} ({len(it['ents'])} шт.)")
        self.lst_custom.blockSignals(False)

    def capture(self, ents: list, x0: float, y0: float, W: float, H: float):
        """Новый вензель из векторов эскиза; фасад W×H с левым нижним углом (x0, y0)."""
        ref = self.cb_ref.currentData()
        box = fc.window_rect(self.recipe(), W, H, x0, y0) if ref == "window" else (x0, y0, x0 + W, y0 + H)
        if box is None:
            return False
        ax, ay = fc.nearest_anchor(ents, box)
        self.add_custom_item(fc.custom_item(ents, x0, y0, W, H, name=f"Вензель {len(self.custom) + 1}", ref=ref, box=box, ax=ax, ay=ay))
        return True

    def _enable_elem(self, on: bool):
        for w in self.elem_w:
            w.setEnabled(on)

    def _show_item(self, i: int):
        ok = 0 <= i < len(self.custom)
        self._enable_elem(ok)
        self.preview.sel_name = self.custom[i].get("name", "") if ok else ""
        if not ok:
            self.preview.update()
            return
        it = self.custom[i]
        if "ax" not in it:
            it["ax"], it["ay"] = fc._OLD_ANCHOR.get(it.get("anchor", "bl"), ("l", "b"))
        self._busy = True
        self._set(self.cb_ax, it["ax"])
        self._set(self.cb_ay, it["ay"])
        self.sp_dx.setValue(it.get("dx", 0.0))
        self.sp_dy.setValue(it.get("dy", 0.0))
        self.sp_sc.setValue(it.get("scale", 1.0))
        self.ck_mx.setChecked(bool(it.get("mirror_x")))
        self.ck_my.setChecked(bool(it.get("mirror_y")))
        self._set(self.cb_rep, it.get("rep_axis", ""))
        self.sp_n.setValue(it.get("rep_n", 1))
        self.sp_step.setValue(it.get("rep_step", 0.0))
        self.sp_minw.setValue(it.get("min_w", 0.0))
        self.sp_minh.setValue(it.get("min_h", 0.0))
        self.ck_stretch.setChecked(bool(it.get("stretch")))
        self._busy = False
        self.preview.update()

    def _item_opts(self, *_):
        i = self.lst_custom.currentRow()
        if self._busy or not (0 <= i < len(self.custom)):
            return
        it = self.custom[i]
        ax, ay = self.cb_ax.currentData(), self.cb_ay.currentData()
        if (ax, ay) != (it.get("ax"), it.get("ay")):
            fc.reanchor(it, ax, ay)                              # рисунок остаётся на месте, меняется то, к чему он «пришит»
        it.update(dx=self.sp_dx.value(), dy=self.sp_dy.value(), scale=self.sp_sc.value(), mirror_x=self.ck_mx.isChecked(),
                  mirror_y=self.ck_my.isChecked(), rep_axis=self.cb_rep.currentData() or "", rep_n=int(self.sp_n.value()),
                  rep_step=self.sp_step.value(), min_w=self.sp_minw.value(), min_h=self.sp_minh.value(), stretch=self.ck_stretch.isChecked())
        self._changed()

    def _drag_item(self, dx: float, dy: float):
        """Мышью в предпросмотре: двигать выбранный вензель (сдвиг от опоры)."""
        i = self.lst_custom.currentRow()
        if not (0 <= i < len(self.custom)):
            return
        it = self.custom[i]
        it["dx"] = it.get("dx", 0.0) + dx
        it["dy"] = it.get("dy", 0.0) + dy
        self._busy = True
        self.sp_dx.setValue(it["dx"])
        self.sp_dy.setValue(it["dy"])
        self._busy = False
        self._changed()

    def _del_custom(self):
        i = self.lst_custom.currentRow()
        if 0 <= i < len(self.custom):
            del self.custom[i]
            self._fill_custom()
            self._changed()

    # ---- библиотека
    def _fill_lib(self, select: str = ""):
        self.lib.blockSignals(True)
        self.lib.clear()
        for r in self.presets:
            self.lib.addItem(r.name)
        self.lib.blockSignals(False)
        self.lib.setCurrentRow(max(0, next((i for i, r in enumerate(self.presets) if r.name == select), 0)))

    def recipe_by_name(self, name: str):
        return next((r for r in self.presets if r.name == name), None)

    def _load_preset(self, *_):
        i = self.lib.currentRow()
        if 0 <= i < len(self.presets):
            self.set_recipe(self.presets[i])

    def _save_preset(self):
        name, ok = QInputDialog.getText(self, "Рецепт фасада", "Название:", text=self.current_name())
        if not ok or not name.strip():
            return
        r = self.recipe()
        r.name = name.strip()
        for i, q in enumerate(self.presets):
            if q.name == r.name:
                self.presets[i] = r
                break
        else:
            self.presets.append(r)
        try:
            fc.save_presets(self.presets)
        except OSError as ex:
            QMessageBox.warning(self, "Рецепты", f"Не удалось сохранить: {ex}")
        self._fill_lib(r.name)

    def _del_preset(self):
        i = self.lib.currentRow()
        if 0 <= i < len(self.presets) and len(self.presets) > 1:
            del self.presets[i]
            try:
                fc.save_presets(self.presets)
            except OSError:
                pass
            self._fill_lib()

    # ---- список позиций
    def _add_row(self, p: fc.Position | None = None):
        r = self.tbl.rowCount()
        self.tbl.insertRow(r)
        p = p or fc.Position(f"Фасад {r + 1}", self.sp_w.value(), self.sp_h.value(), 1, "", self.sp_t.value())
        for c, val in enumerate((p.name, f"{p.w:g}", f"{p.h:g}", str(p.qty), p.recipe)):
            self.tbl.setItem(r, c, QTableWidgetItem(val))

    def _del_row(self):
        r = self.tbl.currentRow()
        if r >= 0:
            self.tbl.removeRow(r)

    def _import(self):
        path, _ = QFileDialog.getOpenFileName(self, "Список позиций", "", "Excel (*.xlsx *.xls)")
        if not path:
            return
        try:
            items = fc.read_positions(path)
        except Exception as ex:  # noqa: BLE001
            QMessageBox.warning(self, "Список позиций", f"Не удалось прочитать файл: {ex}")
            return
        for p in items:
            self._add_row(p)

    def positions(self) -> list:
        out = []
        for r in range(self.tbl.rowCount()):
            def t(c):
                it = self.tbl.item(r, c)
                return it.text().strip() if it else ""
            try:
                w, h = float(t(1).replace(",", ".")), float(t(2).replace(",", "."))
                q = int(float(t(3).replace(",", ".") or 1))
            except ValueError:
                continue
            out.append(fc.Position(t(0) or f"Фасад {r + 1}", w, h, max(q, 1), t(4), self.sp_t.value()))
        return out

    def _create_all(self):
        pos = self.positions()
        if not pos:
            QMessageBox.information(self, "Список позиций", "Список пуст или размеры не числа.")
            return
        self.create_all.emit(pos, self.current_name())
