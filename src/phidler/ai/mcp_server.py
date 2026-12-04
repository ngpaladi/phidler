"""In-process MCP server exposing phidler's live scripting session.

The server runs in a background thread (its own asyncio loop + uvicorn), but
every document/scene mutation must happen on the Qt GUI thread. ``GuiInvoker``
bridges the two: a tool handler hands a callable to the invoker, a queued Qt
signal runs it on the GUI thread, and a Future carries the result back. So an
assistant calling the ``run_python`` tool ends up executing code in the same
interpreter — and echoing into the same Console panel — that the user types
into, with the results rendered live on the canvas.

Everything here is imported lazily/optionally: ``phidler.ai.mcp_available()``
gates construction, so a build without the ``mcp`` extra never imports this at
a point that would fail.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import secrets
import shlex
import socket
import threading
from concurrent.futures import Future
from typing import Callable

from PySide6.QtCore import QObject, Signal

# The stable server name. Claude Code namespaces MCP tools as
# ``mcp__<server>__<tool>``; allowed_tool_names() below builds those.
SERVER_NAME = "phidler"
_TOOL_NAMES = ("run_python", "describe_session", "list_components", "get_selection")
#: The name suggested to outside clients for the running app's server, so it
#: does not collide with the stand-alone ``phidler-mcp`` (registered as "phidler").
EXTERNAL_NAME = "phidler-app"
#: The port the app's server asks for, so a client configured once keeps
#: working across restarts. A free port is used instead when it is taken.
DEFAULT_PORT = 47800

_SETTINGS = ("phidler", "phidler")
_TOKEN_KEY = "mcp/token"
_AUTOSTART_KEY = "mcp/autostart"


def _settings(settings=None):
    from PySide6.QtCore import QSettings

    return settings if settings is not None else QSettings(*_SETTINGS)


def server_token(settings=None) -> str:
    """The token outside clients present to the app's server: made once and
    kept in the user's settings, so a client's configuration stays valid."""
    store = _settings(settings)
    token = store.value(_TOKEN_KEY, "")
    if not isinstance(token, str) or len(token) < 20:
        token = new_server_token(store)
    return token


def new_server_token(settings=None) -> str:
    """Replace the stored token (clients holding the old one are shut out)."""
    token = secrets.token_urlsafe(32)
    _settings(settings).setValue(_TOKEN_KEY, token)
    return token


def autostart_enabled(settings=None) -> bool:
    return str(_settings(settings).value(_AUTOSTART_KEY, "false")).lower() == "true"


def set_autostart(enabled: bool, settings=None) -> None:
    _settings(settings).setValue(_AUTOSTART_KEY, "true" if enabled else "false")


class _RequireToken:
    """ASGI wrapper that answers 401 to any HTTP request without the token.

    The server runs code in the app, so being reachable only from this
    computer is not enough on its own: another local user, or a web page
    making requests to localhost, must not be able to drive it."""

    def __init__(self, app, token: str) -> None:
        self._app = app
        self._expected = f"Bearer {token}".encode("latin-1")

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http":
            given = dict(scope.get("headers") or []).get(b"authorization", b"")
            if not hmac.compare_digest(given, self._expected):
                await send({
                    "type": "http.response.start", "status": 401,
                    "headers": [(b"content-type", b"text/plain"), (b"www-authenticate", b"Bearer")],
                })
                await send({"type": "http.response.body", "body": b"phidler: missing or wrong token\n"})
                return
        await self._app(scope, receive, send)


class GuiInvoker(QObject):
    """Runs callables on the GUI (Qt main) thread on behalf of other threads.

    Construct it on the GUI thread. ``call(fn)`` may be invoked from any thread;
    it blocks until ``fn`` has run on the GUI thread and returns its result (or
    re-raises its exception)."""

    _submit = Signal(object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        # Emitted from the server thread, this object lives in the GUI thread, so
        # Qt delivers it as a queued connection and _run executes on the GUI
        # thread — exactly where document mutations are safe.
        self._submit.connect(self._run)

    def _run(self, item) -> None:
        fn, future = item
        try:
            future.set_result(fn())
        except Exception as exc:  # noqa: BLE001 - forwarded to the calling thread
            future.set_exception(exc)

    def call(self, fn: Callable, timeout: float = 120.0):
        future: "Future" = Future()
        self._submit.emit((fn, future))
        return future.result(timeout)


def _free_tcp_port(host: str = "127.0.0.1") -> int:
    """An OS-assigned free port on ``host`` — bound-then-released, so there's a
    tiny race, but the server binds it again immediately on start()."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _port_or_free(port: int | None, host: str = "127.0.0.1") -> int:
    """``port`` if it can be bound on ``host`` right now, else a free one."""
    if port:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind((host, int(port)))
                return int(port)
        except OSError:
            pass
    return _free_tcp_port(host)


class PhidlerMcpServer:
    """Serves phidler's live session over MCP (streamable HTTP) on localhost.

    Callbacks (all invoked on the GUI thread via ``invoker``):
      * ``run_python(code) -> str`` — execute code in the Console namespace and
        return its captured output.
      * ``describe_session() -> str`` — a summary of the current layout.
      * ``list_components(filter) -> list[str]`` — placeable component names.
    """

    def __init__(
        self,
        invoker: GuiInvoker,
        *,
        run_python: Callable[[str], str],
        describe_session: Callable[[], str],
        list_components: Callable[[str], list],
        get_selection: Callable[[], str],
        host: str = "127.0.0.1",
        port: int | None = None,
        token: str | None = None,
    ) -> None:
        self._invoker = invoker
        self._run_python = run_python
        self._describe_session = describe_session
        self._list_components = list_components
        self._get_selection = get_selection
        self.host = host
        # ``port``: the one to ask for (a free one when taken, or when None).
        # ``token``: when given, every request must carry it as a bearer token.
        self.port = _port_or_free(port, host)
        self.token = token
        self._thread: threading.Thread | None = None
        self._server = None  # uvicorn.Server

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/mcp"

    def mcp_config_json(self) -> str:
        """The ``--mcp-config`` payload pointing an MCP client at this server."""
        return json.dumps({"mcpServers": {SERVER_NAME: self._client_entry()}})

    def _client_entry(self) -> dict:
        entry: dict = {"type": "http", "url": self.url}
        if self.token:
            entry["headers"] = {"Authorization": f"Bearer {self.token}"}
        return entry

    def external_config_json(self) -> str:
        """The configuration an outside MCP client needs, pretty-printed."""
        return json.dumps({"mcpServers": {EXTERNAL_NAME: self._client_entry()}}, indent=2)

    def claude_command(self) -> str:
        """The Claude Code command that registers this server."""
        command = ["claude", "mcp", "add", "--transport", "http", EXTERNAL_NAME, self.url]
        if self.token:
            command += ["--header", f"Authorization: Bearer {self.token}"]
        return " ".join(shlex.quote(part) for part in command)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @staticmethod
    def allowed_tool_names() -> list[str]:
        """Fully-qualified tool names to pass to ``claude --allowedTools`` so the
        assistant can call them without an (unanswerable, in headless mode)
        permission prompt."""
        return [f"mcp__{SERVER_NAME}__{name}" for name in _TOOL_NAMES]

    # -- server plumbing -------------------------------------------------------

    def _build_app(self):
        from mcp.server.fastmcp import FastMCP

        inv = self._invoker
        mcp = FastMCP(SERVER_NAME, host=self.host, port=self.port)

        @mcp.tool()
        async def run_python(code: str) -> str:
            """Execute Python in phidler's live scripting console and return its
            printed output. This is the primary way to change the layout.

            The code runs in the same namespace as the Console panel, with these
            names available: doc (LayoutDocument), scene, view, win (MainWindow),
            gf (gdsfactory), place(spec, x=0, y=0, rotation=0, mirror=False,
            **kwargs) -> instance, route(inst_a_id, port_a, inst_b_id,
            port_b, cross_section='strip', tapers=True) -> route (an end whose
            port is another width is tapered), and taper(inst_id, port,
            width=None, length=None) -> a taper instance placed on that port
            (route from its 'o2'). Changes render on the canvas
            immediately. Use print(...) to inspect state — the printed text is
            returned to you. Call describe_session first if unsure of the layout.
            """
            # to_thread keeps the server's event loop free while the (blocking)
            # GUI-thread hop runs; on a single-user local box the serialization
            # this implies is fine.
            return await asyncio.to_thread(inv.call, lambda: self._run_python(code))

        @mcp.tool()
        async def describe_session() -> str:
            """Summarise the live phidler project: platform/settings, every
            placed instance (id, component, position, ports) and route, plus the
            scripting names available to run_python. Read this before editing."""
            return await asyncio.to_thread(inv.call, self._describe_session)

        @mcp.tool()
        async def list_components(filter: str = "") -> list[str]:
            """List placeable gdsfactory component names (optionally filtered by a
            case-insensitive substring) that can be passed to place()."""
            return await asyncio.to_thread(inv.call, lambda: self._list_components(filter))

        @mcp.tool()
        async def get_selection() -> str:
            """What the user currently has selected on the canvas — instance ids,
            component specs, positions and ports (and any selected routes/notes).
            Call this to resolve requests like "route these two" or "delete the
            selected component". In run_python, selected_instance_ids() and
            selected_route_ids() return the same ids live."""
            return await asyncio.to_thread(inv.call, self._get_selection)

        app = mcp.streamable_http_app()
        return _RequireToken(app, self.token) if self.token else app

    def start(self) -> None:
        import uvicorn

        app = self._build_app()
        config = uvicorn.Config(
            app, host=self.host, port=self.port, log_level="warning", access_log=False
        )
        self._server = uvicorn.Server(config)

        def _serve() -> None:
            # A dedicated event loop for this thread (uvicorn.run() would make one
            # too, but set it explicitly so nothing inherits the GUI's loop).
            asyncio.set_event_loop(asyncio.new_event_loop())
            self._server.run()

        self._thread = threading.Thread(target=_serve, name="phidler-mcp", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        # Cooperative shutdown; the thread is a daemon so it also dies with the
        # process if this never gets called.
        if self._server is not None:
            self._server.should_exit = True
        # Wait briefly for the port to be released, so a server started right
        # after this one (a new token) can take the same address.
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=3.0)
