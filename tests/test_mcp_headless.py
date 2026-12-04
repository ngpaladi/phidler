"""phidler-mcp: the stand-alone MCP server (phidler.ai.headless)."""

import os
import subprocess
import sys

import pytest

from phidler import ai
from phidler.ai.headless import HeadlessSession


@pytest.fixture
def session(qapp):
    return HeadlessSession()


def test_place_route_describe(session):
    out = session.place_component("straight", params={"length": 10.0, "width": 3.0})
    assert out.startswith("Placed #1 straight") and "o2 (10.000, 0.000) 3 wide" in out
    session.place_component("straight", x=200.0, y=60.0)
    routed = session.add_route(1, "o2", 2, "o1")
    assert "#1:o2 -> #2:o1" in routed and "tapers" in routed
    text = session.describe_layout()
    assert "Instances (2):" in text and "Routes (1):" in text
    assert "File: (not saved)" in text


def test_errors_are_plain_messages(session):
    session.place_component("straight")
    with pytest.raises(ValueError, match="no instance #9"):
        session.move_component(9, x=1.0)
    with pytest.raises(ValueError, match="no port 'zz'. Its ports: o1, o2"):
        session.add_route(1, "zz", 1, "o2")
    with pytest.raises(ValueError):
        session.place_component("no_such_component")
    assert len(session.document.instances) == 1  # the failed placement left nothing
    with pytest.raises(ValueError, match="Unknown component"):
        session.component_info("no_such_component")
    with pytest.raises(ValueError, match="no file yet"):
        session.save_project()


def test_move_edit_delete_undo(session):
    session.place_component("straight")
    session.place_component("straight", x=100.0, y=50.0)
    session.add_route(1, "o2", 2, "o1")
    session.move_component(2, y=80.0, rotation=90.0)
    t = session.document.get_transform(2)
    assert (t.x, t.y, t.rotation) == (100.0, 80.0, 90.0)
    assert "'length': 33" in session.set_parameters(1, {"length": 33})
    assert session.delete(instance_ids=[2]) == "Deleted 1 instance(s) and 1 route(s)."
    assert not session.document.routes
    assert session.undo() == "Undid: Delete"
    assert len(session.document.instances) == 2 and len(session.document.routes) == 1
    assert session.redo().startswith("Redid")
    assert session.undo(steps=50).startswith("Undid")
    assert not session.document.instances
    assert session.undo() == "Nothing to undo."


def test_array_and_taper(session):
    out = session.place_component("mmi1x2", rows=3, row_pitch=50.0)
    assert "array 1x3" in out and "o1_0_2" in out
    session.undo()
    assert not session.document.instances  # the array is one undo step
    session.place_component("straight", params={"length": 10.0, "width": 3.0})
    (wide,) = session.document.instances
    out = session.add_taper(wide, "o2", length=40.0)
    assert "route from its o2 port" in out
    (taper,) = [i for i in session.document.instances.values() if i.component_spec == "taper"]
    assert taper.kwargs["length"] == 40.0 and taper.kwargs["width2"] == 0.5


def test_files_round_trip(session, tmp_path, qapp):
    session.place_component("mmi1x2")
    session.place_component("straight", x=100.0, y=30.0)
    session.add_route(1, "o2", 2, "o1")
    saved = session.save_project(str(tmp_path / "chip"))
    assert saved.endswith("chip.phidler")
    assert session.save_project() == saved  # remembers the file
    assert os.path.exists(tmp_path / "chip.phidler")
    session.export_gds(str(tmp_path / "chip.gds"))
    session.export_script(str(tmp_path / "chip.py"))
    assert (tmp_path / "chip.gds").stat().st_size > 0

    other = HeadlessSession()
    assert "2 instance(s), 1 route(s)" in other.open_project(str(tmp_path / "chip.phidler"))
    assert "chip.phidler" in other.describe_layout()
    assert "2 instance(s), 1 route(s)" in other.open_project(str(tmp_path / "chip.py"))
    assert other.new_project() == "Started an empty layout."
    assert not other.document.instances and other.path is None
    with pytest.raises(ValueError, match="No such file"):
        other.open_project(str(tmp_path / "missing.phidler"))


def test_catalog_tools(session):
    names = session.list_components("mmi")
    assert "mmi1x2" in names and "straight" not in names
    info = session.component_info("mmi1x2")
    assert "length_mmi = " in info and "Ports (name, position, direction, width):" in info
    assert "o1 (" in info


def test_screenshot_is_a_png(session):
    with pytest.raises(ValueError, match="empty"):
        session.screenshot_png()
    session.place_component("mmi1x2")
    png = session.screenshot_png(400)
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 500


def test_run_python_keeps_names_and_reports_errors(session):
    assert session.run_python("n = 3\nprint(session.place_component('straight')[:9])") == "Placed #1\n"
    assert session.run_python("print(n, len(doc.instances))") == "3 1\n"
    assert "ZeroDivisionError" in session.run_python("1/0")
    assert session.run_python("x = 1") == "(no output)"


@pytest.mark.skipif(not ai.mcp_available(), reason="mcp extra not installed")
def test_stdio_server_end_to_end(tmp_path):
    """Start the real program and talk to it as a client would. A component
    is placed with a print to stdout along the way, which must not corrupt
    the message stream."""
    import asyncio

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    params = StdioServerParameters(command=sys.executable, args=["-m", "phidler.ai.headless"], env=env)
    gds = tmp_path / "out.gds"

    async def run():
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as client:
                await client.initialize()
                tools = {t.name for t in (await client.list_tools()).tools}

                async def call(name, **arguments):
                    result = await client.call_tool(name, arguments)
                    return result, "".join(c.text for c in result.content if c.type == "text")

                _, placed = await call("place_component", component="mmi1x2")
                _, _ = await call("place_component", component="straight", x=100, y=30, params={"length": 20})
                _, routed = await call("add_route", instance_a=1, port_a="o2", instance_b=2, port_b="o1")
                _, printed = await call("run_python", code="import os\nos.write(1, b'noise\\n')\nprint('hi')")
                bad, bad_text = await call("add_route", instance_a=1, port_a="zz", instance_b=2, port_b="o1")
                shot, _ = await call("screenshot", width=300)
                _, wrote = await call("export_gds", path=str(gds))
                return tools, placed, routed, printed, bad, bad_text, shot, wrote

    tools, placed, routed, printed, bad, bad_text, shot, wrote = asyncio.run(asyncio.wait_for(run(), 120))
    assert {"open_project", "save_project", "describe_layout", "place_component", "add_route",
            "add_taper", "undo", "run_python", "screenshot", "export_gds"} <= tools
    assert placed.startswith("Placed #1 mmi1x2")
    assert "#1:o2 -> #2:o1" in routed
    assert printed == "hi\n"
    assert bad.isError and "no port 'zz'" in bad_text
    assert any(c.type == "image" and c.mimeType == "image/png" for c in shot.content)
    assert gds.exists() and str(gds) in wrote


def test_missing_project_argument_exits_with_a_message(tmp_path):
    if not ai.mcp_available():
        pytest.skip("mcp extra not installed")
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    result = subprocess.run(
        [sys.executable, "-m", "phidler.ai.headless", str(tmp_path / "nope.phidler")],
        capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=120,
    )
    assert result.returncode == 2
    assert "No such file" in result.stderr and result.stdout == ""
