"""``phidler-mcp``: phidler as a stand-alone MCP server, with no window.

An MCP client (Claude Code, Claude Desktop, any other) starts this program and
talks to it over stdin/stdout. It holds one layout in memory — a new one, or a
project file it was asked to open — and offers tools to inspect it, place and
route components, and save or export the result. Nothing is shown on screen;
the ``screenshot`` tool renders the layout to an image for the client to look
at.

The layout is the same ``LayoutDocument`` the app edits, driven through the
same undoable commands, so a project saved here opens in the app unchanged.
Qt runs on its ``offscreen`` platform: the document's scene is a Qt object,
and rendering needs it.

The other MCP server, ``mcp_server.PhidlerMcpServer``, is the one inside the
running app, which edits the layout the user has open.
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import io
import os
import sys
import traceback
from typing import Any

SERVER_NAME = "phidler"

INSTRUCTIONS = (
    "phidler lays out photonic integrated circuits on gdsfactory. This server "
    "holds one layout in memory. Typical use: open_project (or start from the "
    "empty layout), list_components and component_info to find parts, "
    "place_component, connect ports with add_route (ports are named on each "
    "instance in describe_layout), then save_project and export_gds. "
    "Coordinates and lengths are in micrometres, angles in degrees. Every edit "
    "can be reverted with undo. screenshot shows the layout as an image."
)


class HeadlessSession:
    """One in-memory layout and the operations the MCP tools expose on it.

    Construct it after a QApplication exists (see :func:`_qt_app`). Every
    method returns plain data or a short message, and raises ``ValueError``
    with a message meant for the client when a request cannot be done."""

    def __init__(self) -> None:
        from PySide6.QtGui import QUndoStack

        from phidler.canvas.scene import LayoutScene
        from phidler.model.document import LayoutDocument

        self.document = LayoutDocument()
        self.scene = LayoutScene(self.document)
        self.undo_stack = QUndoStack()
        self.path: str | None = None
        self._namespace: dict[str, Any] | None = None

    # -- helpers ---------------------------------------------------------------

    def _push(self, command) -> None:
        """Run an undoable command; a command that failed is taken back off
        the stack and its error raised."""
        self.undo_stack.push(command)
        error = getattr(command, "error", None)
        if error is not None:
            self.undo_stack.undo()
            raise ValueError(str(error))

    def _instance(self, inst_id: int):
        inst = self.document.instances.get(inst_id)
        if inst is None:
            raise ValueError(f"There is no instance #{inst_id}. describe_layout lists the instances.")
        return inst

    def _instance_line(self, inst) -> str:
        doc = self.document
        t = doc.get_transform(inst.id)
        ports = ", ".join(
            f"{name} ({x:.3f}, {y:.3f}) {width:g} wide"
            for (name, x, y), (_n, _lx, _ly, _o, width) in zip(
                doc.get_absolute_ports_for_instance(inst.id), doc.get_ports_for_instance(inst.id)
            )
        )
        params = f" {inst.kwargs}" if inst.kwargs else ""
        array = (
            f" array {inst.array.columns}x{inst.array.rows} "
            f"(pitch {inst.array.column_pitch:g}, {inst.array.row_pitch:g})"
            if inst.array.is_array else ""
        )
        mirror = " mirrored" if t.mirror else ""
        return (
            f"#{inst.id} {inst.component_spec}{params}{array} at ({t.x:.3f}, {t.y:.3f}) "
            f"rotation {t.rotation:g}{mirror}; ports: {ports or '(none)'}"
        )

    def _route_line(self, route) -> str:
        length = route.length * self.document.top.kcl.dbu
        extras = [name for name in ("diagonal", "tapers") if getattr(route, name)]
        if route.goal_length_um:
            extras.append(f"goal {route.goal_length_um:g}")
        tail = f" [{', '.join(extras)}]" if extras else ""
        return (
            f"#{route.id} {route.cross_section}: #{route.instance_id_a}:{route.port_name_a} -> "
            f"#{route.instance_id_b}:{route.port_name_b}, {length:.3f} long{tail}"
        )

    # -- project files ---------------------------------------------------------

    def new_project(self) -> str:
        from phidler.model.document import ProjectSettings

        instance_ids, route_ids = self.document.clear_all()
        for inst_id in instance_ids:
            self.scene.remove_instance_item(inst_id)
        for route_id in route_ids:
            self.scene.remove_route_item(route_id)
        self.scene.clear_annotation_items()
        self.scene.clear_reference_item()
        self.document.project_settings = ProjectSettings()
        self.undo_stack.clear()
        self.path = None
        return "Started an empty layout."

    def open_project(self, path: str) -> str:
        path = os.path.abspath(os.path.expanduser(path))
        if not os.path.isfile(path):
            raise ValueError(f"No such file: {path}")
        if path.endswith(".py"):
            from phidler.import_script import load_python_script as load
        else:
            from phidler.project_io import load_project as load
        try:
            load(path, self.document, self.scene)
        except Exception as exc:  # noqa: BLE001 - reported to the client
            raise ValueError(f"Could not open {path}: {exc}") from exc
        self.undo_stack.clear()
        self.path = None if path.endswith(".py") else path
        doc = self.document
        return f"Opened {path}: {len(doc.instances)} instance(s), {len(doc.routes)} route(s)."

    def save_project(self, path: str = "") -> str:
        from phidler.project_io import save_project

        target = os.path.abspath(os.path.expanduser(path)) if path else self.path
        if not target:
            raise ValueError("This layout has no file yet: give a path ending in .phidler.")
        if not target.endswith(".phidler"):
            target += ".phidler"
        save_project(self.document, target)
        self.path = target
        return f"Saved {target}"

    def export_gds(self, path: str) -> str:
        target = os.path.abspath(os.path.expanduser(path))
        return f"Wrote {self.document.export_gds(target)}"

    def export_script(self, path: str) -> str:
        from phidler.export_script import export_python_script

        target = os.path.abspath(os.path.expanduser(path))
        export_python_script(self.document, target)
        return f"Wrote {target} (a gdsfactory script that rebuilds this layout)"

    # -- looking ---------------------------------------------------------------

    def describe_layout(self) -> str:
        doc = self.document
        ps = doc.project_settings
        lines = [
            f"File: {self.path or '(not saved)'}",
            f"Platform: {ps.platform_name}; cross-section {ps.cross_section}, "
            f"waveguide width {doc.waveguide_width_um():g}.",
            "",
            f"Instances ({len(doc.instances)}):",
        ]
        lines += [f"  {self._instance_line(inst)}" for inst in doc.instances.values()] or ["  (none)"]
        lines += ["", f"Routes ({len(doc.routes)}):"]
        lines += [f"  {self._route_line(route)}" for route in doc.routes.values()] or ["  (none)"]
        return "\n".join(lines)

    def list_components(self, filter: str = "") -> list[str]:
        from phidler.pdk_catalog import build_catalog

        needle = filter.strip().lower()
        return sorted({
            spec.name
            for specs in build_catalog().values()
            for spec in specs
            if not needle or needle in spec.name.lower() or needle in spec.category.lower()
        })

    def component_info(self, component: str) -> str:
        """Parameters (with defaults) and ports of a component as it is drawn
        by default."""
        import gdsfactory as gf

        factory = gf.get_active_pdk().cells.get(component)
        if factory is None:
            raise ValueError(f"Unknown component {component!r}. list_components lists the names.")
        lines = [f"{component}:"]
        doc = (inspect.getdoc(factory) or "").strip().splitlines()
        if doc:
            lines.append(f"  {doc[0]}")
        lines.append("  Parameters:")
        try:
            parameters = inspect.signature(factory).parameters.values()
        except (TypeError, ValueError):
            parameters = []
        for p in parameters:
            if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                continue
            default = "(required)" if p.default is p.empty else repr(p.default)
            if len(default) > 60:
                default = default[:57] + "..."
            lines.append(f"    {p.name} = {default}")
        try:
            cell = self.document._component_with_project_width(component, {})
        except Exception as exc:  # noqa: BLE001
            lines.append(f"  (could not be built with its defaults: {exc})")
            return "\n".join(lines)
        bbox = cell.dbbox()
        lines.append(f"  Size: {bbox.width():.3f} x {bbox.height():.3f}")
        lines.append("  Ports (name, position, direction, width):")
        for port in cell.ports:
            lines.append(
                f"    {port.name} ({port.center[0]:.3f}, {port.center[1]:.3f}) "
                f"{port.orientation:g} deg, {port.width:g} wide, {port.port_type}"
            )
        return "\n".join(lines)

    def screenshot_png(self, width: int = 1200) -> bytes:
        """The layout drawn on a white page, as PNG bytes."""
        from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QRectF, Qt
        from PySide6.QtGui import QColor, QImage, QPainter

        rect = self.scene.itemsBoundingRect()
        if rect.isEmpty():
            raise ValueError("The layout is empty: there is nothing to draw.")
        margin = 0.05 * max(rect.width(), rect.height())
        rect = rect.adjusted(-margin, -margin, margin, margin)
        width = max(200, min(int(width), 4000))
        height = max(100, min(int(width * rect.height() / rect.width()), 4000))
        image = QImage(width, height, QImage.Format_ARGB32)
        image.fill(QColor("white"))
        painter = QPainter(image)
        painter.setRenderHint(QPainter.Antialiasing)
        self.scene.render(painter, QRectF(0, 0, width, height), rect)
        painter.end()
        # The scene's y axis points up (the view flips it); a plain render has
        # it pointing down.
        image = image.flipped(Qt.Vertical) if hasattr(image, "flipped") else image.mirrored(False, True)
        data = QByteArray()
        buffer = QBuffer(data)
        buffer.open(QIODevice.WriteOnly)
        image.save(buffer, "PNG")
        return bytes(data.data())

    # -- editing ---------------------------------------------------------------

    def place_component(
        self, component: str, x: float = 0.0, y: float = 0.0, rotation: float = 0.0,
        mirror: bool = False, params: dict | None = None, columns: int = 1, rows: int = 1,
        column_pitch: float = 0.0, row_pitch: float = 0.0,
    ) -> str:
        from phidler.model.commands import AddInstanceCommand, SetArrayCommand
        from phidler.model.placed_instance import ArraySpec

        command = AddInstanceCommand(
            self.document, self.scene, component, dict(params or {}),
            x=x, y=y, rotation=rotation, mirror=mirror,
        )
        array = ArraySpec(int(columns), int(rows), float(column_pitch), float(row_pitch))
        if not array.is_array:
            self._push(command)
        else:
            self.undo_stack.beginMacro(f"Place {component} array")
            try:
                self._push(command)
                self._push(SetArrayCommand(self.document, self.scene, command.inst_id, ArraySpec(), array))
            finally:
                self.undo_stack.endMacro()
        return "Placed " + self._instance_line(self.document.instances[command.inst_id])

    def move_component(
        self, instance_id: int, x: float | None = None, y: float | None = None,
        rotation: float | None = None, mirror: bool | None = None,
    ) -> str:
        from phidler.model.commands import MoveInstanceCommand
        from phidler.model.document import Transform

        inst = self._instance(instance_id)
        old = self.document.get_transform(instance_id)
        new = Transform(
            old.x if x is None else float(x), old.y if y is None else float(y),
            old.rotation if rotation is None else float(rotation),
            old.mirror if mirror is None else bool(mirror), old.mag,
        )
        self._push(MoveInstanceCommand(self.document, self.scene, instance_id, old, new))
        return "Moved " + self._instance_line(inst) + " (its routes were redrawn)"

    def set_parameters(self, instance_id: int, params: dict) -> str:
        from phidler.model.commands import EditParamsCommand

        inst = self._instance(instance_id)
        old = dict(inst.kwargs)
        self._push(EditParamsCommand(self.document, self.scene, instance_id, old, {**old, **params}))
        return "Now " + self._instance_line(self.document.instances[instance_id])

    def delete(self, instance_ids: list[int] | None = None, route_ids: list[int] | None = None) -> str:
        """Delete instances and routes. A route on a deleted instance goes
        with it."""
        from phidler.model.commands import DeleteInstanceCommand, DeleteRouteCommand

        doc = self.document
        instance_ids = list(dict.fromkeys(instance_ids or []))
        for inst_id in instance_ids:
            self._instance(inst_id)
        routes = list(dict.fromkeys(route_ids or []))
        for route_id in routes:
            if route_id not in doc.routes:
                raise ValueError(f"There is no route #{route_id}.")
        for inst_id in instance_ids:
            routes += [r for r in doc.routes_for_instance(inst_id) if r not in routes]
        if not instance_ids and not routes:
            raise ValueError("Nothing to delete: give instance_ids and/or route_ids.")
        self.undo_stack.beginMacro("Delete")
        try:
            for route_id in routes:  # routes first: they need their endpoints to be undone
                self.undo_stack.push(DeleteRouteCommand(doc, self.scene, route_id))
            for inst_id in instance_ids:
                self.undo_stack.push(DeleteInstanceCommand(doc, self.scene, inst_id))
        finally:
            self.undo_stack.endMacro()
        return f"Deleted {len(instance_ids)} instance(s) and {len(routes)} route(s)."

    def add_route(
        self, instance_a: int, port_a: str, instance_b: int, port_b: str,
        cross_section: str = "", tapers: bool = True, diagonal: bool = False,
        goal_length: float = 0.0,
    ) -> str:
        from phidler.model.commands import AddRouteCommand

        for inst_id, port in ((instance_a, port_a), (instance_b, port_b)):
            names = [p[0] for p in self.document.get_ports_for_instance(self._instance(inst_id).id)]
            if port not in names:
                raise ValueError(f"Instance #{inst_id} has no port {port!r}. Its ports: {', '.join(names)}")
        command = AddRouteCommand(
            self.document, self.scene, instance_a, port_a, instance_b, port_b,
            cross_section=cross_section or self.document.project_settings.cross_section,
            goal_length_um=float(goal_length) or None, auto_match=bool(goal_length),
            diagonal=diagonal, tapers=tapers,
        )
        self._push(command)
        return "Routed " + self._route_line(self.document.routes[command.route_id])

    def add_taper(self, instance_id: int, port: str, width: float = 0.0, length: float = 0.0) -> str:
        from phidler.model.commands import AddInstanceCommand

        self._instance(instance_id)
        kwargs, transform = self.document.taper_placement(
            instance_id, port, self.document.project_settings.cross_section,
            width_um=float(width) or None, length_um=float(length) or None,
        )
        command = AddInstanceCommand(
            self.document, self.scene, "taper", kwargs, x=transform.x, y=transform.y,
            rotation=transform.rotation, mirror=transform.mirror,
        )
        self._push(command)
        return (
            f"Placed a taper on #{instance_id}:{port}; route from its o2 port. "
            + self._instance_line(self.document.instances[command.inst_id])
        )

    def undo(self, steps: int = 1) -> str:
        done = []
        for _ in range(max(1, int(steps))):
            if not self.undo_stack.canUndo():
                break
            done.append(self.undo_stack.undoText())
            self.undo_stack.undo()
        return ("Undid: " + "; ".join(done)) if done else "Nothing to undo."

    def redo(self, steps: int = 1) -> str:
        done = []
        for _ in range(max(1, int(steps))):
            if not self.undo_stack.canRedo():
                break
            done.append(self.undo_stack.redoText())
            self.undo_stack.redo()
        return ("Redid: " + "; ".join(done)) if done else "Nothing to redo."

    def run_python(self, code: str) -> str:
        """Run Python against the layout and return what it printed. Names:
        ``gf``, ``doc`` (the LayoutDocument), ``scene`` and ``session`` (this
        object, whose methods are the other tools). Names assigned in one
        call are there in the next."""
        import gdsfactory as gf

        if self._namespace is None:
            self._namespace = {"gf": gf, "doc": self.document, "scene": self.scene, "session": self}
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                exec(compile(code, "<run_python>", "exec"), self._namespace)  # noqa: S102 - the tool's purpose
            except Exception:  # noqa: BLE001 - the traceback is the result
                traceback.print_exc()
        return out.getvalue() or "(no output)"


def build_server(session: HeadlessSession):
    """A FastMCP server whose tools act on ``session``."""
    from mcp.server.fastmcp import FastMCP, Image

    server = FastMCP(SERVER_NAME, instructions=INSTRUCTIONS)

    @server.tool()
    def new_project() -> str:
        """Discard the layout in memory and start an empty one."""
        return session.new_project()

    @server.tool()
    def open_project(path: str) -> str:
        """Open a phidler project (.phidler), or a Python script phidler
        exported (.py), replacing the layout in memory."""
        return session.open_project(path)

    @server.tool()
    def save_project(path: str = "") -> str:
        """Save the layout as a .phidler project, which the phidler app opens.
        With no path, saves to the file it was opened from or last saved to."""
        return session.save_project(path)

    @server.tool()
    def export_gds(path: str) -> str:
        """Write the layout to a GDS file."""
        return session.export_gds(path)

    @server.tool()
    def export_script(path: str) -> str:
        """Write a stand-alone gdsfactory Python script that rebuilds the layout."""
        return session.export_script(path)

    @server.tool()
    def describe_layout() -> str:
        """Everything in the layout: each instance (id, component, parameters,
        position, and each port's name, position and width) and each route.
        Read this before editing; instance ids and port names come from here."""
        return session.describe_layout()

    @server.tool()
    def list_components(filter: str = "") -> list[str]:
        """Names of the components that can be placed, optionally only those
        whose name or category contains ``filter`` (for example "mmi",
        "bend", "grating", "lnoi")."""
        return session.list_components(filter)

    @server.tool()
    def component_info(component: str) -> str:
        """A component's parameters with their defaults, its size, and its
        ports as drawn by default. Check this before placing a component you
        have not used."""
        return session.component_info(component)

    @server.tool()
    def screenshot(width: int = 1200):  # returns an Image; unannotated so its type need not resolve at import
        """A picture of the whole layout, ``width`` pixels wide."""
        return Image(data=session.screenshot_png(width), format="png")

    @server.tool()
    def place_component(
        component: str, x: float = 0.0, y: float = 0.0, rotation: float = 0.0, mirror: bool = False,
        params: dict[str, Any] | None = None, columns: int = 1, rows: int = 1,
        column_pitch: float = 0.0, row_pitch: float = 0.0,
    ) -> str:
        """Place a component with its origin at (x, y) µm, rotated by
        ``rotation`` degrees. ``params`` overrides the component's parameters
        (see component_info). ``columns``/``rows`` above 1 place an array with
        the given pitches; the first copy's ports keep their names and the
        others are named ``<port>_<column>_<row>`` from 0. Returns the new
        instance's id and ports."""
        return session.place_component(
            component, x, y, rotation, mirror, params, columns, rows, column_pitch, row_pitch
        )

    @server.tool()
    def move_component(
        instance_id: int, x: float | None = None, y: float | None = None,
        rotation: float | None = None, mirror: bool | None = None,
    ) -> str:
        """Move or turn an instance. Values left out are kept. Routes joined
        to it are redrawn."""
        return session.move_component(instance_id, x, y, rotation, mirror)

    @server.tool()
    def set_parameters(instance_id: int, params: dict[str, Any]) -> str:
        """Change some of an instance's parameters (for example
        ``{"length": 50}``), keeping the rest."""
        return session.set_parameters(instance_id, params)

    @server.tool()
    def delete(instance_ids: list[int] | None = None, route_ids: list[int] | None = None) -> str:
        """Delete instances and/or routes by id. Routes joined to a deleted
        instance are deleted with it."""
        return session.delete(instance_ids, route_ids)

    @server.tool()
    def add_route(
        instance_a: int, port_a: str, instance_b: int, port_b: str, cross_section: str = "",
        tapers: bool = True, diagonal: bool = False, goal_length: float = 0.0,
    ) -> str:
        """Draw a waveguide route between two ports. ``cross_section``
        defaults to the project's. With ``tapers`` an end whose port is another
        width is tapered to the route's. ``diagonal`` takes the short
        all-angle path instead of horizontal and vertical runs.
        ``goal_length`` (µm) adds a meander so the route has that length."""
        return session.add_route(
            instance_a, port_a, instance_b, port_b, cross_section, tapers, diagonal, goal_length
        )

    @server.tool()
    def add_taper(instance_id: int, port: str, width: float = 0.0, length: float = 0.0) -> str:
        """Place a taper component on a port, as an instance with its own
        parameters. Its far end (port o2) is ``width`` µm wide: by default the
        waveguide width, or four times that on a port that is already the
        waveguide width. ``length`` defaults to 10 µm per µm of width change.
        A route with tapers=True already tapers where needed; use this when
        the taper's size matters."""
        return session.add_taper(instance_id, port, width, length)

    @server.tool()
    def undo(steps: int = 1) -> str:
        """Take back the last edit(s)."""
        return session.undo(steps)

    @server.tool()
    def redo(steps: int = 1) -> str:
        """Reapply edit(s) that were undone."""
        return session.redo(steps)

    @server.tool()
    def run_python(code: str) -> str:
        """Run Python against the layout, for what the other tools do not
        cover, and return what it printed. Names available: gf (gdsfactory),
        doc (the LayoutDocument: doc.instances, doc.routes,
        doc.project_settings, doc.set_waveguide_width(um), ...), scene, and
        session (session.place_component(...), session.add_route(...) and the
        other tools as methods, which are undoable). Edits made straight on
        doc are not undoable and need the scene told about them; prefer the
        session methods."""
        return session.run_python(code)

    return server


def _qt_app():
    """The QApplication the session's Qt objects need, on the offscreen
    platform (no display required)."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication(["phidler-mcp"])


def _take_stdout():
    """Keep the real stdout for the protocol and point file descriptor 1 at
    stderr, so that nothing else — a print in a library, a native log line —
    can write into the message stream. Returns a text file on the real
    stdout."""
    sys.stdout.flush()
    protocol_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return os.fdopen(protocol_fd, "w", encoding="utf-8", newline="\n")


async def _serve_stdio(server, protocol_out) -> None:
    import anyio
    from mcp.server.stdio import stdio_server

    async with stdio_server(stdout=anyio.wrap_file(protocol_out)) as (read, write):
        low_level = server._mcp_server
        await low_level.run(read, write, low_level.create_initialization_options())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="phidler-mcp",
        description="Run phidler as an MCP server over stdin/stdout, with no window. "
        "Register it with an MCP client, for example: claude mcp add phidler -- phidler-mcp",
    )
    parser.add_argument("project", nargs="?", help="a .phidler project (or exported .py) to open at start")
    args = parser.parse_args(argv)

    try:
        import mcp  # noqa: F401
    except ImportError:
        print('phidler-mcp needs the MCP SDK: pip install "phidler[ai]"', file=sys.stderr)
        return 1

    protocol_out = _take_stdout()
    app = _qt_app()  # kept alive for the life of the server

    from phidler.app import activate_pdk

    activate_pdk()
    session = HeadlessSession()
    if args.project:
        try:
            print(session.open_project(args.project), file=sys.stderr)
        except ValueError as exc:
            print(f"phidler-mcp: {exc}", file=sys.stderr)
            return 2

    import anyio

    anyio.run(_serve_stdio, build_server(session), protocol_out)
    del app
    return 0


if __name__ == "__main__":
    sys.exit(main())
