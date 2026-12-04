"""Tests for the optional AI assistant (MCP server + Claude console mode) and
the photonfdtd 0.4 backend-flag plumbing.

The MCP end-to-end test is skipped when the ``ai`` extra isn't installed, so the
suite still passes in a minimal environment — mirroring how the app itself
degrades to a plain Python console when the assistant is unavailable.
"""

from __future__ import annotations

import dataclasses
import json
import threading
import time

import pytest

from phidler import ai
from phidler.fdtd_sim import (
    FdtdParams,
    SimulationConfig,
    known_fields,
)
from phidler.panels.console_panel import ConsolePanel


# -- availability gating -------------------------------------------------------


def test_availability_helpers_return_bools():
    assert isinstance(ai.mcp_available(), bool)
    assert isinstance(ai.claude_cli_available(), bool)
    assert isinstance(ai.ai_available(), bool)
    reason = ai.unavailable_reason()
    assert reason is None or isinstance(reason, str)
    # ai_available() is exactly "both halves present".
    assert ai.ai_available() == (ai.mcp_available() and ai.claude_cli_available())
    # The reason is present iff the assistant is unavailable.
    assert (reason is None) == ai.ai_available()


# -- console agent execution (feeds through the existing Python terminal) ------


def test_run_python_from_agent_executes_and_echoes(qapp):
    console = ConsolePanel({"state": []})
    out = console.run_python_from_agent("state.append(7)\nprint('sum', sum(state))")
    # Ran against the live namespace...
    assert console._interpreter.locals["state"] == [7]
    # ...returned its printed output to the caller (the MCP tool result)...
    assert "sum 7" in out
    # ...and echoed both the code and the output into the shared transcript,
    # prefixed so the user sees the assistant working through this terminal.
    text = console.output.toPlainText()
    assert "claude ▸ state.append(7)" in text
    assert "sum 7" in text


def test_run_python_from_agent_reports_errors_without_raising(qapp):
    console = ConsolePanel({})
    out = console.run_python_from_agent("1 / 0")  # must not raise
    assert "ZeroDivisionError" in out
    assert "ZeroDivisionError" in console.output.toPlainText()


def test_agent_execution_does_not_disturb_pending_user_buffer(qapp):
    console = ConsolePanel({})
    # User starts a multi-line block but hasn't finished it.
    console.input.setText("for i in range(2):")
    console._on_return()
    assert console._buffer  # accumulating
    # An assistant execution lands in between — it's self-contained and must
    # leave the half-typed user block untouched.
    console.run_python_from_agent("x = 99")
    assert console._buffer  # user's block still pending
    assert console._interpreter.locals["x"] == 99


def test_attach_claude_reveals_mode_selector(qapp):
    console = ConsolePanel({})
    assert console._ai_enabled is False  # no assistant offered without a session

    class _FakeSession:
        busy = False

        def __init__(self):
            from PySide6.QtCore import QObject, Signal

            # Minimal signal-bearing stand-in.
            class S(QObject):
                started = Signal()
                assistant_text = Signal(str)
                tool_activity = Signal(str)
                finished = Signal()
                failed = Signal(str)

            self._s = S()
            for name in ("started", "assistant_text", "tool_activity", "finished", "failed"):
                setattr(self, name, getattr(self._s, name))

    console.attach_claude(_FakeSession())
    assert console.mode_combo.count() == 2
    assert console._ai_enabled is True
    # Mode switching updates the prompt hint and enters AI mode.
    console.mode_combo.setCurrentIndex(1)
    assert console._in_ai_mode is True


def test_claude_provider_is_lazy(qapp):
    """The provider (which would start the MCP server) is only called when the
    user switches to "Ask Claude", not when it's registered."""
    calls = {"n": 0}

    def provider():
        calls["n"] += 1
        return None  # simulate an assistant that can't start

    console = ConsolePanel({})
    console.set_claude_provider(provider)
    assert console._ai_enabled is True
    assert calls["n"] == 0  # not started just by registering

    console.mode_combo.setCurrentIndex(1)  # user opts in
    assert calls["n"] == 1  # provider invoked lazily
    # Provider returned None, so the console falls back to Python mode.
    assert console.mode_combo.currentIndex() == 0


# -- ClaudeSession stream parsing (without spawning the real CLI) --------------


def test_claude_session_parses_stream_json_events(qapp):
    from phidler.ai.claude_session import ClaudeSession

    session = ClaudeSession('{"mcpServers":{}}', ["mcp__phidler__run_python"])
    texts: list[str] = []
    tools: list[str] = []
    session.assistant_text.connect(texts.append)
    session.tool_activity.connect(tools.append)

    # A text block, then a tool_use block, as claude -p --output-format
    # stream-json emits them (one JSON object per line).
    session._handle_event(
        json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "Adding an MMI."}]}})
    )
    session._handle_event(
        json.dumps(
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {
                            "type": "tool_use",
                            "name": "mcp__phidler__run_python",
                            "input": {"code": "place('mmi2x2')\nprint('ok')"},
                        }
                    ]
                },
            }
        )
    )
    assert texts == ["Adding an MMI."]
    assert len(tools) == 1
    assert "run_python" in tools[0]
    assert "place('mmi2x2')" in tools[0]
    assert "2 lines" in tools[0]


def test_claude_session_ignores_malformed_lines(qapp):
    from phidler.ai.claude_session import ClaudeSession

    session = ClaudeSession('{"mcpServers":{}}', [])
    # A partial/garbage line must not raise.
    session._handle_event("{not json")
    assert session.busy is False


# -- MCP server config surface -------------------------------------------------


@pytest.mark.skipif(not ai.mcp_available(), reason="mcp extra not installed")
def test_mcp_server_config_surface():
    from phidler.ai.mcp_server import PhidlerMcpServer, SERVER_NAME

    tools = PhidlerMcpServer.allowed_tool_names()
    assert tools == [
        f"mcp__{SERVER_NAME}__run_python",
        f"mcp__{SERVER_NAME}__describe_session",
        f"mcp__{SERVER_NAME}__list_components",
        f"mcp__{SERVER_NAME}__get_selection",
    ]


@pytest.mark.skipif(not ai.mcp_available(), reason="mcp extra not installed")
def test_mcp_server_url_and_config_json(qapp):
    import json

    from phidler.ai.mcp_server import SERVER_NAME, GuiInvoker, PhidlerMcpServer

    server = PhidlerMcpServer(
        GuiInvoker(),
        run_python=lambda c: c,
        describe_session=lambda: "",
        list_components=lambda f: [],
        get_selection=lambda: "",
    )
    assert server.url.startswith("http://127.0.0.1:")
    assert server.url.endswith("/mcp")
    cfg = json.loads(server.mcp_config_json())
    entry = cfg["mcpServers"][SERVER_NAME]
    assert entry["type"] == "http"
    assert entry["url"] == server.url


@pytest.mark.skipif(not ai.mcp_available(), reason="mcp extra not installed")
def test_mcp_run_python_tool_executes_through_console(qapp):
    """The core integration: an MCP client calling run_python runs code in the
    live console namespace, on the GUI thread, and gets the output back."""
    from phidler.ai.mcp_server import GuiInvoker, PhidlerMcpServer

    placed: list[str] = []
    namespace = {"place": lambda spec: placed.append(spec) or f"inst<{spec}>", "placed": placed}
    console = ConsolePanel(namespace)

    server = PhidlerMcpServer(
        GuiInvoker(),
        run_python=console.run_python_from_agent,
        describe_session=lambda: f"placed={placed}",
        list_components=lambda f: [n for n in ("mmi1x2", "mmi2x2", "straight") if f in n],
        get_selection=lambda: "nothing",
    )
    server.start()

    results: dict = {}

    def client_thread():
        import asyncio

        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client

        async def run():
            await asyncio.sleep(0.5)  # let uvicorn bind
            async with streamablehttp_client(server.url) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    names = [t.name for t in (await session.list_tools()).tools]
                    results["tools"] = names
                    r = await session.call_tool(
                        "run_python", {"code": "place('mmi2x2')\nprint('n', len(placed))"}
                    )
                    results["output"] = "".join(
                        c.text for c in r.content if getattr(c, "type", "") == "text"
                    )

        try:
            asyncio.run(run())
        except Exception as exc:  # noqa: BLE001
            results["error"] = repr(exc)
        finally:
            results["done"] = True

    threading.Thread(target=client_thread, daemon=True).start()

    deadline = time.time() + 30
    while not results.get("done") and time.time() < deadline:
        qapp.processEvents()
        time.sleep(0.02)
    server.stop()

    assert results.get("error") is None, results.get("error")
    assert set(results.get("tools", [])) == {
        "run_python",
        "describe_session",
        "list_components",
        "get_selection",
    }
    assert "n 1" in results.get("output", "")
    # The mutation actually happened in the live namespace...
    assert placed == ["mmi2x2"]
    # ...and flowed through the console transcript.
    assert "claude ▸ place('mmi2x2')" in console.output.toPlainText()


# -- outside clients: fixed port, token, File > MCP Server… ---------------------


def _server(**kwargs):
    from phidler.ai.mcp_server import GuiInvoker, PhidlerMcpServer

    return PhidlerMcpServer(
        GuiInvoker(), run_python=lambda c: c, describe_session=lambda: "ok",
        list_components=lambda f: [], get_selection=lambda: "", **kwargs,
    )


def test_server_takes_the_asked_port_or_a_free_one(qapp):
    import socket

    from phidler.ai.mcp_server import _free_tcp_port

    wanted = _free_tcp_port()
    assert _server(port=wanted).port == wanted
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.bind(("127.0.0.1", wanted))
        assert _server(port=wanted).port != wanted


def test_client_config_carries_the_token(qapp):
    import json

    from phidler.ai.mcp_server import EXTERNAL_NAME, SERVER_NAME

    server = _server(port=None, token="s3cret-token")
    header = {"Authorization": "Bearer s3cret-token"}
    assert json.loads(server.mcp_config_json())["mcpServers"][SERVER_NAME]["headers"] == header
    external = json.loads(server.external_config_json())["mcpServers"][EXTERNAL_NAME]
    assert external == {"type": "http", "url": server.url, "headers": header}
    assert server.claude_command() == (
        f"claude mcp add --transport http {EXTERNAL_NAME} {server.url} "
        "--header 'Authorization: Bearer s3cret-token'"
    )
    assert "headers" not in json.loads(_server().mcp_config_json())["mcpServers"][SERVER_NAME]
    assert not server.running


def test_token_is_made_once_and_can_be_replaced(tmp_path):
    from PySide6.QtCore import QSettings

    from phidler.ai import mcp_server as ms

    settings = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    token = ms.server_token(settings)
    assert len(token) >= 32 and ms.server_token(settings) == token
    assert ms.new_server_token(settings) != token
    assert ms.server_token(settings) != token
    assert not ms.autostart_enabled(settings)
    ms.set_autostart(True, settings)
    assert ms.autostart_enabled(settings)


@pytest.mark.skipif(not ai.mcp_available(), reason="mcp extra not installed")
def test_server_refuses_requests_without_the_token(qapp):
    """Over real HTTP: no token and a wrong token get 401; the right one
    reaches the MCP endpoint and a tool call works."""
    import urllib.error
    import urllib.request

    server = _server(token="right-token")
    server.start()
    results: dict = {}

    def status(headers):
        request = urllib.request.Request(
            server.url, data=b"{}", method="POST",
            headers={"Content-Type": "application/json", **headers},
        )
        try:
            return urllib.request.urlopen(request, timeout=10).status
        except urllib.error.HTTPError as exc:
            return exc.code

    def client_thread():
        import asyncio

        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client

        async def run():
            await asyncio.sleep(0.5)  # let uvicorn bind
            results["none"] = status({})
            results["wrong"] = status({"Authorization": "Bearer wrong-token"})
            headers = {"Authorization": "Bearer right-token"}
            async with streamablehttp_client(server.url, headers=headers) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    r = await session.call_tool("describe_session", {})
                    results["text"] = "".join(c.text for c in r.content if c.type == "text")

        try:
            asyncio.run(run())
        except Exception as exc:  # noqa: BLE001
            results["error"] = repr(exc)
        finally:
            results["done"] = True

    threading.Thread(target=client_thread, daemon=True).start()
    deadline = time.time() + 30
    while not results.get("done") and time.time() < deadline:
        qapp.processEvents()
        time.sleep(0.02)
    assert server.running
    server.stop()
    assert not server.running  # stop() waits for the thread, freeing the port

    assert results.get("error") is None, results.get("error")
    assert (results["none"], results["wrong"]) == (401, 401)
    assert results["text"] == "ok"


@pytest.mark.skipif(not ai.mcp_available(), reason="mcp extra not installed")
def test_mcp_server_dialog_starts_stops_and_replaces_the_token(qapp, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings

    from phidler.ai import mcp_server as ms
    from phidler.main_window import MainWindow

    store = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    monkeypatch.setattr(ms, "_settings", lambda settings=None: settings if settings is not None else store)
    monkeypatch.setattr(ms, "DEFAULT_PORT", ms._free_tcp_port())

    win = MainWindow()
    assert win.mcp_server_action.text() == "MCP Server…"
    assert win._mcp_server is None  # nothing listens until asked
    dialog = win._build_mcp_server_dialog()
    assert "Stopped" in dialog.status_label.text() and dialog.toggle_button.text() == "Start Server"
    assert not dialog.copy_command_button.isEnabled()

    dialog.toggle_button.click()
    server = win._mcp_server
    try:
        assert server is not None and server.port == ms.DEFAULT_PORT
        token = ms.server_token()
        assert server.token == token
        assert f"Running</b> at {server.url}" in dialog.status_label.text()
        assert dialog.command_edit.toPlainText() == server.claude_command()
        assert token in dialog.config_edit.toPlainText()
        assert dialog.toggle_button.text() == "Stop Server"

        dialog.token_button.click()
        replaced = win._mcp_server
        assert replaced is not server and replaced.token != token
        assert replaced.port == server.port  # same address, so only the token changes for clients
        assert replaced.token in dialog.command_edit.toPlainText()

        dialog.autostart_check.setChecked(True)
        assert ms.autostart_enabled()
    finally:
        dialog.toggle_button.click()
    assert win._mcp_server is None and "Stopped" in dialog.status_label.text()


def test_mcp_server_dialog_says_what_is_missing(qapp):
    from phidler.panels.mcp_dialog import McpServerDialog

    dialog = McpServerDialog(
        unavailable_reason="needs the MCP SDK", get_server=lambda: None, start=lambda: None,
        stop=lambda: None, new_token=lambda: None, autostart=False, set_autostart=lambda on: None,
    )
    assert dialog.status_label.text() == "needs the MCP SDK"
    assert not dialog.toggle_button.isEnabled() and not dialog.token_button.isEnabled()


def test_mcp_server_dialog_reports_a_failed_start(qapp):
    from phidler.panels.mcp_dialog import McpServerDialog

    def boom():
        raise RuntimeError("port trouble")

    dialog = McpServerDialog(
        unavailable_reason=None, get_server=lambda: None, start=boom, stop=lambda: None,
        new_token=lambda: None, autostart=False, set_autostart=lambda on: None,
    )
    dialog.toggle_button.click()
    assert "Could not start:</b> port trouble" in dialog.status_label.text()


# -- canvas selection is visible to the assistant ------------------------------


def test_ai_sees_canvas_selection(qapp):
    """describe_session marks the selected instance and get_selection reports it,
    so the assistant can act on "the selected component"."""
    from phidler.main_window import MainWindow

    win = MainWindow()
    console = win.console_panel
    # Place two instances via the console (the same path the AI's run_python uses).
    console.input.setText("a = place('straight', length=10.0)")
    console._on_return()
    console.input.setText("b = place('mmi2x2', x=30.0)")
    console._on_return()

    ids = list(win.document.instances)
    assert len(ids) == 2

    # Nothing selected yet.
    assert "Nothing is selected" in win._ai_get_selection()
    assert "nothing selected" in win._ai_describe_session().lower()

    # Select the second instance on the canvas.
    win.scene.items_by_inst[ids[1]].setSelected(True)

    sel = win._ai_get_selection()
    assert f"#{ids[1]}" in sel
    assert "mmi2x2" in sel
    assert f"#{ids[0]}" not in sel  # the unselected one isn't reported

    # describe_session flags it inline and in the selection summary.
    desc = win._ai_describe_session()
    assert "Canvas selection:" in desc
    assert "← selected" in desc

    # And run_python can act on the selection live.
    out = console.run_python_from_agent("print('sel', selected_instance_ids())")
    assert f"sel [{ids[1]}]" in out


# -- photonfdtd 0.4 backend flags ---------------------------------------------


def test_new_backend_params_default_off():
    p = FdtdParams()
    assert p.subpixel is False
    assert p.subpixel_factor == 3
    assert p.out_of_core is False
    # SimulationConfig too, so older projects (which never wrote these) load.
    c = SimulationConfig()
    assert c.subpixel is False and c.eim is False


def test_removed_backend_switches_are_gone():
    """photonfdtd 0.13 is JAX-only: the per-run GPU/Numba/JAX/Rust switches no
    longer exist on either params dataclass."""
    for cls in (FdtdParams, SimulationConfig):
        names = {f.name for f in dataclasses.fields(cls)}
        for old in ("use_gpu", "use_numba", "use_jax", "use_rust", "use_rust_cuda"):
            assert old not in names, (cls.__name__, old)


def test_known_fields_drops_keys_a_dataclass_lacks():
    old = {"wavelength_um": 1.31, "subpixel": True, "use_numba": True, "use_gpu": True,
           "use_jax": False, "use_rust": True, "use_rust_cuda": False}
    kept = known_fields(SimulationConfig, old)
    assert kept == {"wavelength_um": 1.31, "subpixel": True}
    assert SimulationConfig(**kept).wavelength_um == 1.31
    # Works for FdtdParams too, and leaves the input untouched.
    assert known_fields(FdtdParams, {"cell_size_um": 0.1, "use_numba": True}) == {"cell_size_um": 0.1}
    assert "use_numba" in old


def test_simulation_config_survives_missing_new_fields(qapp):
    """A SimulationConfig built without the 0.4 fields (as an old saved project
    would deserialize) still exposes them via the getattr-guarded defaults the
    FDTD window reads."""
    c = SimulationConfig(wavelength_um=1.55)
    assert getattr(c, "subpixel", False) is False
