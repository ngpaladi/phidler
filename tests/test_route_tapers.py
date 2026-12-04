"""Tapers: the ones a route draws where it meets a port of another width, and
the taper component placed on a port in one step."""

import json
import subprocess
import sys

import pytest
from PySide6.QtCore import QPoint

from phidler.canvas.scene import LayoutScene
from phidler.export_script import export_python_script
from phidler.import_script import load_python_script
from phidler.main_window import MainWindow
from phidler.model.commands import AddRouteCommand, DeleteRouteCommand, MoveInstanceCommand
from phidler.model.document import LayoutDocument, Transform, taper_length_um
from phidler.project_io import load_project, save_project


def _wide_and_narrow(doc):
    wide = doc.add_instance("straight", {"length": 10.0, "width": 3.0})
    narrow = doc.add_instance("straight", {"length": 10.0, "width": 0.5}, x=200.0, y=60.0)
    return wide, narrow


def _taper_cells(route):
    return [ref.cell for ref in route.refs if ref.cell.name.startswith("taper")]


def test_taper_length_rule():
    assert taper_length_um(3.0, 0.5) == 25.0
    assert taper_length_um(0.5, 3.0) == 25.0
    assert taper_length_um(0.5, 0.6) == 5.0  # never shorter than 5 µm


@pytest.mark.parametrize("diagonal", [False, True])
def test_a_route_tapers_the_end_that_is_another_width(qapp, diagonal):
    doc = LayoutDocument()
    wide, narrow = _wide_and_narrow(doc)
    plain = doc.add_route(wide.id, "o2", narrow.id, "o1", diagonal=diagonal)
    assert not _taper_cells(plain)
    plain_length = plain.length
    doc.remove_route(plain.id)

    route = doc.add_route(wide.id, "o2", narrow.id, "o1", diagonal=diagonal, tapers=True)
    (taper,) = _taper_cells(route)  # only the wide end needs one
    widths = sorted(port.width for port in taper.ports)
    assert widths == [0.5, 3.0]
    assert taper.info["length"] == 25.0
    # The taper sits on the wide port and is counted in the route's length.
    taper_ref = route.refs[0]
    assert taper_ref.ports["o1"].center == pytest.approx(wide.ref.ports["o2"].center)
    assert route.length != plain_length
    assert doc.route_end_tapers(route) == {"a": {"length": 25.0, "width1": 3.0, "width2": 0.5}}


def test_no_taper_between_ports_of_the_route_width(qapp):
    doc = LayoutDocument()
    a = doc.add_instance("straight", {"length": 10.0})
    b = doc.add_instance("straight", {"length": 10.0}, x=100.0, y=40.0)
    route = doc.add_route(a.id, "o2", b.id, "o1", tapers=True)
    assert not _taper_cells(route)
    assert doc.route_end_tapers(route) == {}


def test_both_ends_taper_and_a_length_goal_counts_them(qapp):
    doc = LayoutDocument()
    a = doc.add_instance("straight", {"length": 10.0, "width": 2.0})
    b = doc.add_instance("straight", {"length": 10.0, "width": 1.5}, x=300.0, y=0.0)
    route = doc.add_route(a.id, "o2", b.id, "o1", tapers=True, goal_length_um=400.0, auto_match=True)
    assert len(_taper_cells(route)) == 2
    assert route.length * doc.top.kcl.dbu == pytest.approx(400.0, abs=1.0)


def test_a_failed_route_leaves_no_taper_behind(qapp, monkeypatch):
    doc = LayoutDocument()
    wide, narrow = _wide_and_narrow(doc)
    before = len(list(doc.top.insts))

    def boom(*args, **kwargs):
        raise RuntimeError("no route")

    monkeypatch.setattr(doc, "_route_refs", boom)
    with pytest.raises(RuntimeError):
        doc.add_route(wide.id, "o2", narrow.id, "o1", tapers=True)
    assert len(list(doc.top.insts)) == before


def test_the_taper_follows_when_its_component_moves(qapp):
    doc = LayoutDocument()
    scene = LayoutScene(doc)
    wide, narrow = _wide_and_narrow(doc)
    scene.add_instance_item(wide.id)
    scene.add_instance_item(narrow.id)
    command = AddRouteCommand(doc, scene, wide.id, "o2", narrow.id, "o1", tapers=True)
    command.redo()
    old = doc.get_transform(wide.id)
    MoveInstanceCommand(doc, scene, wide.id, old, Transform(old.x, old.y - 80.0, 0.0, False)).redo()
    route = doc.routes[command.route_id]
    assert route.tapers
    (taper_ref,) = [ref for ref in route.refs if ref.cell.name.startswith("taper")]
    assert taper_ref.ports["o1"].center == pytest.approx(wide.ref.ports["o2"].center)


def test_undoing_a_delete_brings_the_tapers_back(qapp):
    doc = LayoutDocument()
    scene = LayoutScene(doc)
    wide, narrow = _wide_and_narrow(doc)
    route = doc.add_route(wide.id, "o2", narrow.id, "o1", tapers=True, diagonal=True)
    scene.add_route_item(route.id)
    command = DeleteRouteCommand(doc, scene, route.id)
    command.redo()
    command.undo()
    restored = doc.routes[route.id]
    assert restored.tapers and restored.diagonal
    assert len(_taper_cells(restored)) == 1


def test_project_round_trip_and_old_projects_stay_untapered(qapp, tmp_path):
    doc = LayoutDocument()
    scene = LayoutScene(doc)
    wide, narrow = _wide_and_narrow(doc)
    route = doc.add_route(wide.id, "o2", narrow.id, "o1", tapers=True)
    path = tmp_path / "t.phidler"
    save_project(doc, str(path))

    doc2 = LayoutDocument()
    load_project(str(path), doc2, LayoutScene(doc2))
    assert doc2.routes[route.id].tapers
    assert len(_taper_cells(doc2.routes[route.id])) == 1

    # A project saved before tapers existed has no such key: its routes keep
    # the abrupt step they were drawn with.
    data = json.loads(path.read_text())
    for saved in data["routes"]:
        del saved["tapers"]
    path.write_text(json.dumps(data))
    doc3 = LayoutDocument()
    load_project(str(path), doc3, LayoutScene(doc3))
    assert not doc3.routes[route.id].tapers
    assert not _taper_cells(doc3.routes[route.id])


@pytest.mark.parametrize("diagonal", [False, True])
def test_script_round_trip(qapp, tmp_path, diagonal):
    doc = LayoutDocument()
    wide, narrow = _wide_and_narrow(doc)
    doc.add_route(wide.id, "o2", narrow.id, "o1", tapers=True, diagonal=diagonal)
    script = tmp_path / "t.py"
    text = export_python_script(doc, str(script))
    assert "gf.components.taper(length=25.0, width1=3.0, width2=0.5" in text
    assert f".connect('o1', inst_{wide.id}.ports['o2'])" in text
    # The script runs on its own and draws the taper.
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, cwd=str(tmp_path))
    assert result.returncode == 0, result.stderr

    doc2 = LayoutDocument()
    load_python_script(str(script), doc2, LayoutScene(doc2))
    (route,) = doc2.routes.values()
    assert route.tapers and route.diagonal == diagonal
    assert (route.instance_id_a, route.port_name_a) == (wide.id, "o2")
    assert len(_taper_cells(route)) == 1


def test_taper_placement_lands_on_the_port(qapp):
    doc = LayoutDocument()
    wide = doc.add_instance("straight", {"length": 10.0, "width": 3.0}, x=20.0, y=5.0, rotation=90.0)
    kwargs, transform = doc.taper_placement(wide.id, "o2")
    assert kwargs == {"length": 25.0, "width1": 3.0, "width2": 0.5, "cross_section": "strip"}
    taper = doc.add_instance(
        "taper", kwargs, x=transform.x, y=transform.y, rotation=transform.rotation, mirror=transform.mirror
    )
    assert taper.ref.ports["o1"].center == pytest.approx(wide.ref.ports["o2"].center)
    assert taper.ref.ports["o2"].width == 0.5
    # Pointing away from the component, not back into it.
    assert taper.ref.ports["o2"].center[1] == pytest.approx(wide.ref.ports["o2"].center[1] + 25.0)


def test_taper_placement_widens_a_waveguide_port_and_takes_sizes(qapp):
    doc = LayoutDocument()
    inst = doc.add_instance("straight", {"length": 10.0})
    kwargs, _ = doc.taper_placement(inst.id, "o2")
    assert (kwargs["width1"], kwargs["width2"]) == (0.5, 2.0)
    kwargs, _ = doc.taper_placement(inst.id, "o2", width_um=10.0, length_um=150.0)
    assert (kwargs["width2"], kwargs["length"]) == (10.0, 150.0)
    with pytest.raises(ValueError, match="nothing to taper"):
        doc.taper_placement(inst.id, "o2", width_um=0.5)
    with pytest.raises(ValueError, match="no port"):
        doc.taper_placement(inst.id, "nope")


def test_taper_follows_the_project_waveguide_width(qapp):
    doc = LayoutDocument()
    doc.set_waveguide_width(0.8)
    wide = doc.add_instance("straight", {"length": 10.0, "width": 3.0})
    kwargs, _ = doc.taper_placement(wide.id, "o2")
    assert kwargs["width2"] == 0.8
    narrow = doc.add_instance("straight", {"length": 10.0}, x=200.0, y=60.0)
    route = doc.add_route(wide.id, "o2", narrow.id, "o1", tapers=True)
    (taper,) = _taper_cells(route)
    assert sorted(port.width for port in taper.ports) == [0.8, 3.0]


def test_context_menu_offers_a_taper_on_a_port_and_places_it(qapp):
    win = MainWindow()
    win.resize(900, 700)
    doc = win.document
    wide = doc.add_instance("straight", {"length": 10.0, "width": 3.0})
    win.scene.add_instance_item(wide.id)
    win.view.zoom_to_fit()
    port_scene = win.view._port_scene_pos(wide.id, "o2")
    pos = win.view.mapFromScene(port_scene)
    menu = win._build_canvas_context_menu(pos)
    (action,) = [a for a in menu.actions() if a.objectName() == "add_taper_action"]
    assert "3 → 0.5 µm" in action.text()
    action.trigger()
    (taper,) = [i for i in doc.instances.values() if i.component_spec == "taper"]
    assert taper.ref.ports["o1"].center == pytest.approx(wide.ref.ports["o2"].center)
    win.undo_stack.undo()
    assert not [i for i in doc.instances.values() if i.component_spec == "taper"]

    # Away from any port there is no such entry.
    far = win.view.mapFromScene(port_scene.x() + 5000.0, port_scene.y() + 5000.0)
    menu = win._build_canvas_context_menu(QPoint(far.x(), far.y()))
    assert not [a for a in menu.actions() if a.objectName() == "add_taper_action"]


def test_console_taper_and_route_helpers(qapp):
    win = MainWindow()
    ns = win.console_panel._interpreter.locals
    wide = ns["place"]("straight", length=10.0, width=3.0)
    narrow = ns["place"]("straight", x=200.0, y=60.0, length=10.0)
    taper = ns["taper"](wide.id, "o2", length=40.0)
    assert taper.kwargs["length"] == 40.0
    route = ns["route"](taper.id, "o2", narrow.id, "o1")
    assert route.tapers and not _taper_cells(route)  # the placed taper already matches
    direct = ns["route"](wide.id, "o1", narrow.id, "o2")
    assert len(_taper_cells(direct)) == 1


def test_the_routing_toolbar_tapers_by_default(qapp):
    win = MainWindow()
    assert win.route_taper_check.isChecked()
    doc = win.document
    wide, narrow = _wide_and_narrow(doc)
    win.scene.add_instance_item(wide.id)
    win.scene.add_instance_item(narrow.id)
    win.route_goal_spin.setValue(0.0)
    win._on_port_clicked(wide.id, "o2")
    win._on_port_clicked(narrow.id, "o1")
    (route,) = doc.routes.values()
    assert route.tapers and len(_taper_cells(route)) == 1


def test_the_circuit_accepts_a_tapered_route(qapp):
    from phidler import chip_circuit as cc

    if not cc.AVAILABLE:
        pytest.skip(cc.UNAVAILABLE_REASON)
    doc = LayoutDocument()
    wide, narrow = _wide_and_narrow(doc)
    doc.add_route(wide.id, "o2", narrow.id, "o1", tapers=True)
    circ = cc.build_circuit(doc, cc.CircuitConfig(loss_db_cm=0.0))
    (source,) = [p for p in circ.optical_ports if circ.label(p.split(",")[0]).startswith(f"#{wide.id} ")]
    power = cc.operating_point(circ, {}, {source: 1.0}, 1.55).power
    assert max(v[0] for v in power.values()) == pytest.approx(1e-3, rel=1e-3)
