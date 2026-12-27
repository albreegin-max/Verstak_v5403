import numpy as np
import pytest

from catnesting.cam import heightmap as H
from catnesting.core.layers import parse_layer
from catnesting.sketch import facade as fc
from catnesting.sketch.model import Entity, Sketch, rect_entity


def test_frame_rules_and_default():
    rc = fc.FacadeRecipe()
    assert rc.frame == 60
    assert fc.frame_widths(rc, 400, 700) == (60, 60, 60, 60)
    l, b, r, t = fc.frame_widths(rc, 150, 700)            # узкий фасад: не больше 30 % меньшей стороны
    assert l == r == 45
    rc2 = fc.FacadeRecipe(frame_top=90, frame_bottom=40)
    assert fc.frame_widths(rc2, 500, 800)[1:4:2] == (40, 90)
    l, b, r, t = fc.frame_widths(fc.FacadeRecipe(frame=200, frame_max=300, frame_share=0), 100, 100)
    assert l + r <= 90 + 1e-9                              # окно не меньше 10 мм


def test_asymmetric_frame_window():
    rc = fc.FacadeRecipe(frame_left=40, frame_right=40, frame_top=90, frame_bottom=40, edge="none")
    ents = fc.build(rc, 400, 700)
    pocket = [e for e in ents if parse_layer(e.layer).kind == "pocket"][0]
    x0, y0, x1, y1 = pocket.bbox()
    assert (round(x0), round(y0), round(x1), round(y1)) == (40, 40, 360, 610)


def test_custom_vector_anchor_and_stretch():
    line = Entity("line", "ENGRAVE", [(10, 10), (60, 10)])
    fixed = fc.custom_item([line], 0, 0, 400, 700, anchor="tr")
    rc = fc.FacadeRecipe(edge="none", custom=[fixed])
    big = [e for e in fc.build(rc, 500, 900) if e.layer == "ENGRAVE"][0]
    assert np.allclose(big.pts[0], (500 + (10 - 400), 900 + (10 - 700)))
    st = fc.custom_item([line], 0, 0, 400, 700, anchor="bl", stretch=True)
    rc2 = fc.FacadeRecipe(edge="none", custom=[st])
    e2 = [e for e in fc.build(rc2, 800, 700) if e.layer == "ENGRAVE"][0]
    assert np.allclose(e2.pts[1], (120, 10))


def test_recipe_roundtrip_with_custom_and_profile():
    rc = fc.FacadeRecipe(edge="profile", profile=fc.profile_preset("cove", 12, 4), custom=[fc.custom_item([rect_entity(0, 0, 5, 5)], 0, 0, 100, 100)])
    d = fc.FacadeRecipe.from_dict(rc.to_dict())
    assert d.profile == rc.profile and len(d.custom) == 1


def test_profile_edge_preview_and_map(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "relief_dir", lambda: str(tmp_path))
    rc = fc.FacadeRecipe(edge="profile", profile=fc.profile_preset("cove", 12, 4), profile_tool="Шаровая 6")
    pv = fc.build(rc, 400, 700)                                       # без карт — фаска для предпросмотра
    assert any(parse_layer(e.layer).sub == "chamfer" for e in pv)
    real = fc.build(rc, 400, 700, maps=True)
    rel = [e for e in real if parse_layer(e.layer).sub == "relief"][0]
    op = parse_layer(rel.layer)
    assert op.relief and abs(op.depth - 4) < 0.2
    hm = H.Heightmap.load(H.relief_path(op.relief)) if hasattr(H.Heightmap, "load") else None
    assert hm is not None and hm.max_depth > 3.5
    # внутри окна рельефа нет, у кромки окна — максимум
    ix = int((60 - hm.x0) / hm.step) - 2
    iy = int((300 - hm.y0) / hm.step)
    assert hm.depth[iy, ix] > 3.0 and hm.depth[iy, int((200 - hm.x0) / hm.step)] == 0


def test_link_refresh_after_resize():
    sk = Sketch("t")
    rc = fc.FacadeRecipe(edge="none")
    lid = fc.apply_recipe(sk, rc, 0, 0, 400, 700, maps=False)
    n0 = len(sk.entities)
    assert all(e.link == lid for e in sk.entities) and sk.facade_links[lid]["w"] == 400
    ids = {e.id for e in sk.entities}
    sk.resize(ids, 1.5, 1.0, 0, 0)                                   # растянули деталь вместе с обработками
    assert fc.refresh_links(sk, maps=False) == [lid]
    assert len(sk.entities) == n0
    pocket = [e for e in sk.entities if parse_layer(e.layer).kind == "pocket"][0]
    x0, y0, x1, y1 = pocket.bbox()
    assert abs(x0 - 60) < 1e-6 and abs(x1 - 540) < 1e-6              # рамка осталась 60, окно выросло
    assert fc.refresh_links(sk, maps=False) == []


def test_link_survives_undo():
    sk = Sketch("t")
    lid = fc.apply_recipe(sk, fc.FacadeRecipe(edge="none"), 0, 0, 400, 700, maps=False)
    sk.undo()
    assert not sk.entities and lid not in sk.facade_links
    sk.redo()
    assert lid in sk.facade_links and sk.entities


def test_link_on_existing_part():
    sk = Sketch("t")
    body = sk.add(rect_entity(0, 0, 300, 500, "FK_16"))
    lid = fc.apply_recipe(sk, fc.FacadeRecipe(edge="none"), 0, 0, 300, 500, body_id=body.id, maps=False)
    assert body.link == lid and sk.facade_links[lid]["body"] == body.id and not sk.facade_links[lid]["own_body"]
    sk.get(body.id).pts = [(0, 0), (400, 0), (400, 500), (0, 500)]
    fc.refresh_links(sk, maps=False)
    assert sk.get(body.id) is not None
    pk = [e for e in sk.entities if parse_layer(e.layer).kind == "pocket"][0]
    assert abs(pk.bbox()[2] - 340) < 1e-6


def test_positions_layout_and_excel(tmp_path):
    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Наименование", "Ширина", "Высота", "Кол-во", "Рецепт"])
    ws.append(["Фасад А", 400, 700, 2, "Рамка и филёнка"])
    ws.append(["Фасад Б", "350,5", 500, 1, ""])
    ws.append(["пусто", None, None, None, None])
    p = tmp_path / "list.xlsx"
    wb.save(p)
    pos = fc.read_positions(str(p))
    assert [(q.name, q.w, q.h, q.qty, q.recipe) for q in pos] == [("Фасад А", 400, 700, 2, "Рамка и филёнка"), ("Фасад Б", 350.5, 500, 1, "")]
    recs = {r.name: r for r in fc.default_presets()}
    lay = fc.layout_positions(pos, recs, "Рамка и филёнка", row_w=1000)
    assert len(lay) == 3
    assert lay[0][2] == 0 and lay[1][2] == 440                        # рядом
    assert lay[2][3] > 0                                              # не влезло — следующий ряд


def test_reapply_replaces_old_milling():
    sk = Sketch("t")
    body = sk.add(rect_entity(0, 0, 300, 500, "FK_16"))
    fc.apply_recipe(sk, fc.FacadeRecipe(edge="none"), 0, 0, 300, 500, body_id=body.id, maps=False)
    n1 = len(sk.entities)
    fc.apply_recipe(sk, fc.FacadeRecipe(kind="glass", edge="none"), 0, 0, 300, 500, body_id=body.id, maps=False, name="Дверь")
    assert len(sk.facade_links) == 1 and sk.get(body.id).name == "Дверь"
    assert not any(parse_layer(e.layer).kind == "pocket" and not e.layer.startswith("B_") for e in sk.entities)
    assert n1 >= 2


def _orn(name="В"):
    return [Entity("line", "ENGRAVE", [(10, 10), (40, 10)]), Entity("circle", "ENGRAVE", [(20, 30)], r=5)]


def _ours(ents, name="В"):
    return [e for e in ents if e.name == name]


def test_ornament_mirror_four_corners_follow_size():
    it = fc.custom_item(_orn(), 0, 0, 400, 700, ax="l", ay="b", name="В")
    it["mirror_x"] = it["mirror_y"] = True
    rc = fc.FacadeRecipe(edge="none", custom=[it])
    for W, H in ((400, 700), (550, 900)):
        es = _ours(fc.build(rc, W, H))
        assert len(es) == 8
        lines = [e for e in es if e.kind == "line"]
        xs = sorted({round(p[0], 6) for e in lines for p in e.pts})
        assert xs == sorted({10.0, 40.0, W - 10.0, W - 40.0})
        ys = sorted({round(p[1], 6) for e in lines for p in e.pts})
        assert ys == [10.0, H - 10.0]


def test_ornament_window_reference_moves_with_frame():
    rc0 = fc.FacadeRecipe(edge="none", frame=60)
    win = fc.window_rect(rc0, 400, 700)
    it = fc.custom_item([Entity("circle", "ENGRAVE", [(win[0] + 15, win[3] - 15)], r=4)], 0, 0, 400, 700, ref="window", box=win, ax="l", ay="t", name="В")
    rc = fc.FacadeRecipe(edge="none", frame=90, custom=[it])
    e = _ours(fc.build(rc, 400, 700))[0]
    assert np.allclose(e.pts[0], (90 + 15, 700 - 90 - 15))


def test_ornament_offset_scale_min_size_and_repeat():
    it = fc.custom_item([Entity("circle", "ENGRAVE", [(5, 5)], r=2)], 0, 0, 400, 700, ax="c", ay="t", name="В")
    it["dx"], it["dy"], it["scale"] = 10, -20, 2
    rc = fc.FacadeRecipe(edge="none", custom=[it])
    e = _ours(fc.build(rc, 400, 700))[0]
    assert np.allclose(e.pts[0], (200 + 10 + 2 * (5 - 200), 700 - 20 + 2 * (5 - 700)))
    assert abs(e.r - 4) < 1e-9
    it["min_w"] = 500
    assert not _ours(fc.build(rc, 400, 700))
    it2 = fc.custom_item([Entity("circle", "ENGRAVE", [(200, 350)], r=3)], 0, 0, 400, 700, ax="c", ay="c", name="В")
    it2["rep_axis"], it2["rep_n"] = "x", 4
    es = _ours(fc.build(fc.FacadeRecipe(edge="none", custom=[it2]), 400, 700))
    assert sorted(round(e.pts[0][0]) for e in es) == [50, 150, 250, 350]
    it2["rep_step"] = 30
    es = _ours(fc.build(fc.FacadeRecipe(edge="none", custom=[it2]), 400, 700))
    assert sorted(round(e.pts[0][0] - 200) for e in es) == [0, 30, 60, 90]


def test_reanchor_keeps_drawing_in_place_and_nearest_anchor():
    ents = [Entity("circle", "ENGRAVE", [(370, 650)], r=5)]
    assert fc.nearest_anchor(ents, (0, 0, 400, 700)) == ("r", "t")
    it = fc.custom_item(ents, 0, 0, 400, 700, ax="l", ay="b", name="В")
    fc.reanchor(it, "r", "t")
    rc = fc.FacadeRecipe(edge="none", custom=[it])
    assert np.allclose(_ours(fc.build(rc, 400, 700))[0].pts[0], (370, 650))
    assert np.allclose(_ours(fc.build(rc, 500, 800))[0].pts[0], (470, 750))


def test_mirror_flips_arc_bulge_orientation():
    e = Entity("poly", "ENGRAVE", [(10, 10), (40, 10), (40, 40)], [0.0, 0.5, 0.0], False)
    it = fc.custom_item([e], 0, 0, 400, 700, ax="l", ay="b", name="В")
    it["mirror_x"] = True
    es = _ours(fc.build(fc.FacadeRecipe(edge="none", custom=[it]), 400, 700))
    assert len(es) == 2 and es[0].bulges[1] == -es[1].bulges[1]
