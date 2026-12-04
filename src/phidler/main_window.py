from __future__ import annotations

import dataclasses
import os
from contextlib import contextmanager

import gdsfactory as gf
from PySide6.QtCore import QPoint, QPointF, QRectF, QTimer, Qt
from PySide6.QtGui import QAction, QKeySequence, QShortcut, QUndoStack
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QStatusBar,
    QToolBar,
)

from phidler.canvas.scene import LayoutScene
from phidler.canvas.transform_handles import TransformHandleSet
from phidler.canvas.view import C0_UM_PER_FS, UNIT_MODES, LayoutView
from phidler.custom_components import load_custom_components
from phidler.drc import run_drc
from phidler.export_script import export_python_script
from phidler.import_script import load_python_script
from phidler.model.annotation import CalloutShape
from phidler.model.commands import (
    AddAnnotationCommand,
    AddCalloutCommand,
    AddInstanceCommand,
    AddRouteCommand,
    DeleteAnnotationCommand,
    DeleteInstanceCommand,
    DeleteRouteCommand,
    EditAnnotationTextCommand,
    EditParamsCommand,
    MoveInstanceCommand,
    SetArrayCommand,
    SetRouteLengthCommand,
)
from phidler.model.document import LayoutDocument, Transform, flip_transform
from phidler.model.placed_instance import ArraySpec
from phidler.panels.component_palette import ComponentPalette
from phidler.panels.console_panel import ConsolePanel
from phidler.panels.drc_panel import DrcPanel
from phidler.panels.layers_panel import LayersPanel
from phidler.panels.project_settings_dialog import ProjectSettingsDialog
from phidler.panels.properties_panel import PropertiesPanel
from phidler.pdk_catalog import build_catalog, list_cross_section_names
from phidler.project_io import load_project, save_project
from phidler.recent_projects import add_recent


def _without_array_variants(catalog):
    """Drop components whose name carries 'array' (straight_array,
    grating_coupler_array, pad_array, fiber_array, …). Arraying is now a
    per-component property, so these standalone variants are hidden from the
    palette."""
    filtered = {}
    for category, specs in catalog.items():
        kept = [s for s in specs if "array" not in s.name.lower()]
        if kept:
            filtered[category] = kept
    return filtered


class _UndoGrouper:
    """Collects the undo commands pushed while running one console entry or Claude
    action into a single QUndoStack macro, so a single Ctrl+Z reverts the whole
    thing.

    The macro is opened lazily, on the first push inside a group — so a block that
    pushes nothing (a read-only query, a bare print) leaves no empty, do-nothing
    entry on the undo stack. Outside any group, push() is a plain push (no macro).
    """

    def __init__(self, undo_stack: QUndoStack) -> None:
        self._stack = undo_stack
        self._label: str | None = None
        self._open = False  # whether beginMacro has fired for the current group

    @contextmanager
    def group(self, label: str):
        # Save/restore so a nested group (shouldn't normally happen, but be safe)
        # doesn't corrupt the outer one.
        prev = (self._label, self._open)
        self._label, self._open = label, False
        try:
            yield
        finally:
            if self._open:
                self._stack.endMacro()
            self._label, self._open = prev

    def push(self, command) -> None:
        if self._label is not None and not self._open:
            self._stack.beginMacro(self._label)
            self._open = True
        self._stack.push(command)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Phidler — PIC Layout CAD")
        self.resize(1200, 800)

        self.document = LayoutDocument()
        self.scene = LayoutScene(self.document, parent=self)
        self.undo_stack = QUndoStack(self)
        self.view = LayoutView(self.scene, undo_stack=self.undo_stack)
        self.view.set_n_eff(self.document.project_settings.core_index)
        self.setCentralWidget(self.view)

        self._clipboard: dict | None = None  # see _selection_snapshot
        self._paste_count = 0
        self.catalog = build_catalog()
        self.catalog_by_name = {spec.name: spec for specs in self.catalog.values() for spec in specs}
        self._pending_route_port: tuple[int, str] | None = None
        self.route_cross_section = "strip"
        self.project_path: str | None = None
        # Unsaved-changes tracking. The undo stack's clean state covers every
        # undoable edit; _extra_dirty catches the document changes that don't go
        # through it (project settings, reference/custom-component imports). The
        # title bar shows a modified marker and closeEvent prompts to save.
        self._extra_dirty = False
        # A bound method (not a lambda) so Qt tracks this window as the receiver
        # and auto-disconnects when it's destroyed — a lambda capturing self would
        # keep firing on the half-deleted window during teardown.
        self.undo_stack.cleanChanged.connect(self._on_clean_changed)
        self._refresh_title()

        self.setStatusBar(QStatusBar())
        self.cursor_pos_label = QLabel("")
        self.statusBar().addPermanentWidget(self.cursor_pos_label)
        self._last_canvas_pos_um: tuple[float, float] | None = None  # last cursor pos over the canvas
        self.view.instances_moved.connect(self._on_instances_moved)
        self.view.placement_requested.connect(self._on_placement_requested)
        self.view.routing_mode_changed.connect(self._on_routing_mode_changed)
        self.view.measure_mode_changed.connect(self._on_measure_mode_changed)
        self.view.measurement_taken.connect(self._on_measurement_taken)
        self.view.cursor_position_changed.connect(self._on_cursor_position_changed)
        self.view.placement_armed_changed.connect(self._on_placement_armed_changed)
        self.view.route_pick_cancelled.connect(self._on_route_pick_cancelled)
        self.view.annotate_mode_changed.connect(self._on_annotate_mode_changed)
        self.view.note_requested.connect(self._on_note_requested)
        self.view.callout_requested.connect(self._on_callout_requested)
        self.view.annotation_edit_requested.connect(self._on_annotation_edit_requested)
        self.scene.selectionChanged.connect(self._on_selection_changed)
        self.scene.port_clicked.connect(self._on_port_clicked)

        # Esc cancels whatever interactive action is in progress, from anywhere
        # in the window — not only when the canvas has keyboard focus (e.g. just
        # after clicking a palette component to arm a placement, the palette
        # still holds focus). The canvas's own keyPressEvent calls the same
        # method when it is the focused widget.
        self._cancel_shortcut = QShortcut(QKeySequence(Qt.Key_Escape), self)
        self._cancel_shortcut.activated.connect(self.view.cancel_current_action)

        self._build_palette_panel()
        self._build_properties_panel()
        self._build_layers_panel()
        self._build_drc_panel()
        self._build_fdtd_panel()
        self._build_console_panel()
        self._build_transform_overlay()
        self._build_toolbar()
        self._build_menus()
        self._load_component_libraries()
        self.undo_stack.indexChanged.connect(self._on_undo_index_changed)

    # -- panels -------------------------------------------------------------

    def _build_palette_panel(self) -> None:
        # The standalone *_array components are hidden: arraying is now a
        # property of any base component (Properties > Array), so the dedicated
        # array variants are redundant. They stay in self.catalog/catalog_by_name
        # (not just the palette) so an older project that placed one still loads
        # and shows its parameter form.
        self.palette = ComponentPalette(_without_array_variants(self.catalog))
        self.palette.place_requested.connect(self.view.arm_placement)

        self.palette_dock = QDockWidget("Components", self)
        self.palette_dock.setWidget(self.palette)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.palette_dock)

    def _build_properties_panel(self) -> None:
        self.properties_panel = PropertiesPanel()
        self.properties_panel.params_applied.connect(self._on_params_applied)
        self.properties_panel.transform_applied.connect(self._on_properties_transform_applied)
        self.properties_panel.array_applied.connect(self._on_array_applied)
        self.properties_panel.route_length_applied.connect(self._on_route_length_applied)

        self.properties_dock = QDockWidget("Properties", self)
        self.properties_dock.setWidget(self.properties_panel)
        self.addDockWidget(Qt.RightDockWidgetArea, self.properties_dock)

    def _build_layers_panel(self) -> None:
        self.layers_panel = LayersPanel()
        self.layers_panel.refresh(self.document.layers)
        self.layers_panel.visibility_changed.connect(self._on_layer_visibility_changed)
        self.layers_panel.color_changed.connect(self._on_layer_color_changed)

        self.layers_dock = QDockWidget("Layers", self)
        self.layers_dock.setWidget(self.layers_panel)
        self.addDockWidget(Qt.RightDockWidgetArea, self.layers_dock)

    def _on_layer_visibility_changed(self, key: tuple, visible: bool) -> None:
        if key in self.document.layers:
            self.document.layers[key].visible = visible
        self.scene.set_layer_visible(key, visible)

    def _on_layer_color_changed(self, key: tuple, color: str) -> None:
        if key in self.document.layers:
            self.document.layers[key].color = color
        self.scene.set_layer_color(key, color)

    def _build_drc_panel(self) -> None:
        self.drc_panel = DrcPanel()
        self.drc_panel.set_layers(self.document.layers)
        self.drc_panel.run_requested.connect(self._on_run_drc)
        self.drc_panel.violation_selected.connect(self._on_violation_selected)

        self.drc_dock = QDockWidget("DRC", self)
        self.drc_dock.setWidget(self.drc_panel)
        self.addDockWidget(Qt.RightDockWidgetArea, self.drc_dock)

    def _build_fdtd_panel(self) -> None:
        """Despite the name (kept so the existing early call site in
        __init__ doesn't need to move), this no longer builds a dock or a
        menu — FDTD simulation is a separate top-level window, opened on
        demand from the 'Simulate' toolbar button (wired in _build_toolbar)."""
        self._fdtd_window = None
        self._photonfdtd_proc = None

    def _open_fdtd_window(self) -> None:
        if self._fdtd_window is not None:
            self._fdtd_window.show()
            self._fdtd_window.raise_()
            self._fdtd_window.activateWindow()
            return

        # photonfdtd (the solver) isn't on PyPI and is imported lazily, so a
        # missing install wouldn't surface until a run is kicked off. Catch it
        # here, at the Simulate click, and offer to fetch it rather than opening
        # a window that can't actually run.
        from phidler.fdtd_sim import photonfdtd_available

        if not photonfdtd_available():
            self._offer_photonfdtd_install()
            return

        self._launch_fdtd_window()

    def _launch_fdtd_window(self) -> None:
        try:
            from phidler.panels.fdtd_window import FdtdWindow
        except ImportError as exc:
            # Any remaining optional `fdtd` pieces (e.g. matplotlib) are not a
            # core dependency — a user without them still gets a working app,
            # just this explanatory message instead of a crash.
            QMessageBox.warning(
                self,
                "FDTD Simulation unavailable",
                "FDTD simulation requires the optional 'fdtd' extras, which "
                f"aren't installed:\n{exc}\n\n"
                'Install with: pip install -e ".[fdtd]"\n'
                "(photonfdtd isn't on PyPI yet — see pyproject.toml)",
            )
            return

        self._fdtd_window = FdtdWindow(self.document, self.view, parent=self)
        self._fdtd_window.show()

    def _offer_photonfdtd_install(self) -> None:
        """Ask before fetching photonfdtd, then install it on approval. It's not
        on PyPI, so this pulls it from its GitHub checkout into the running
        environment; on success the FDTD window opens."""
        from phidler.fdtd_sim import PHOTONFDTD_GIT_URL

        resp = QMessageBox.question(
            self,
            "Install photonfdtd?",
            "FDTD simulation needs the photonfdtd solver, which isn't installed "
            "in this environment.\n\n"
            "It isn't published on PyPI, so it's fetched from GitHub:\n"
            f"    {PHOTONFDTD_GIT_URL}\n\n"
            "Download and install it now?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if resp == QMessageBox.Yes:
            self._run_photonfdtd_install()

    def _run_photonfdtd_install(self) -> None:
        import sys

        from PySide6.QtCore import QProcess

        from phidler.fdtd_sim import PHOTONFDTD_GIT_URL

        # Run pip in a child process wired into the Qt event loop (QProcess), so
        # the multi-minute download/build doesn't freeze the UI. A busy dialog
        # shows progress and can cancel it.
        proc = QProcess(self)
        proc.setProcessChannelMode(QProcess.MergedChannels)
        proc.setProgram(sys.executable)
        proc.setArguments(["-m", "pip", "install", PHOTONFDTD_GIT_URL])

        dialog = QProgressDialog(
            "Downloading and installing photonfdtd…", "Cancel", 0, 0, self
        )
        dialog.setWindowTitle("Installing photonfdtd")
        dialog.setWindowModality(Qt.WindowModal)
        dialog.setMinimumDuration(0)

        state = {"canceled": False, "output": []}
        proc.readyReadStandardOutput.connect(
            lambda: state["output"].append(
                bytes(proc.readAllStandardOutput()).decode(errors="replace")
            )
        )

        def _cancel() -> None:
            state["canceled"] = True
            proc.kill()

        dialog.canceled.connect(_cancel)

        def _finished(exit_code: int, _status) -> None:
            dialog.close()
            self._photonfdtd_proc = None
            if state["canceled"]:
                self.statusBar().showMessage("photonfdtd install canceled", 3000)
                return
            # pip dropped new files into site-packages under this same running
            # interpreter — clear the import caches so the fresh install is
            # visible without a restart.
            import importlib

            importlib.invalidate_caches()
            from phidler.fdtd_sim import photonfdtd_available

            if exit_code == 0 and photonfdtd_available():
                self.statusBar().showMessage("photonfdtd installed", 3000)
                self._launch_fdtd_window()
            else:
                tail = "".join(state["output"])[-1500:]
                QMessageBox.critical(
                    self,
                    "photonfdtd install failed",
                    "Could not install photonfdtd. Install it manually — see "
                    "pyproject.toml's fdtd extras.\n\n"
                    f"{tail}",
                )

        proc.finished.connect(_finished)
        # Hold a reference so the QProcess isn't garbage-collected mid-run.
        self._photonfdtd_proc = proc
        proc.start()
        dialog.show()

    def _build_console_panel(self) -> None:
        # Groups the commands a console entry / Claude action pushes into one undo
        # macro, opened lazily so a read-only run leaves no empty step.
        self._undo_grouper = _UndoGrouper(self.undo_stack)

        def place(
            component_spec: str,
            x: float = 0.0,
            y: float = 0.0,
            rotation: float = 0.0,
            mirror: bool = False,
            **kwargs,
        ):
            """Places a component immediately, rendered right away, as an undoable
            command (Ctrl+Z reverts it; grouped with the rest of the console/Claude
            entry it ran in)."""
            command = AddInstanceCommand(
                self.document, self.scene, component_spec, kwargs, x=x, y=y, rotation=rotation, mirror=mirror
            )
            self._undo_grouper.push(command)
            if command.error is not None:  # re-surface so the console prints it (command is a no-op)
                raise command.error
            return self.document.instances[command.inst_id]

        def route(inst_a_id: int, port_a: str, inst_b_id: int, port_b: str, cross_section: str = "strip",
                  tapers: bool = True):
            """Routes between two ports immediately, rendered right away, as an
            undoable command (grouped with its console/Claude entry). With
            ``tapers`` (the default) an end whose port is not the route's width
            is tapered to it."""
            command = AddRouteCommand(
                self.document, self.scene, inst_a_id, port_a, inst_b_id, port_b, cross_section=cross_section,
                tapers=tapers,
            )
            self._undo_grouper.push(command)
            if command.error is not None:
                raise command.error
            return self.document.routes[command.route_id]

        def taper(inst_id: int, port: str, width: float | None = None, length: float | None = None):
            """Places a taper component on a port and returns it. Its far end
            (port 'o2') is ``width`` µm wide: by default the waveguide width, or
            four times that when the port already is the waveguide width."""
            return self.add_taper_at_port(inst_id, port, width_um=width, length_um=length, push=self._undo_grouper.push)

        namespace = {
            "gf": gf,
            "taper": taper,
            "doc": self.document,
            "scene": self.scene,
            "view": self.view,
            "win": self,
            "place": place,
            "route": route,
            # What's selected on the canvas right now — so console/AI code can act
            # on "the selected component(s)" the way the toolbar actions do.
            "selected_instance_ids": self._selected_instance_ids,
            "selected_route_ids": self._selected_route_ids,
        }
        self.console_panel = ConsolePanel(namespace, command_group=self._undo_grouper.group)
        self._build_ai_assistant()

        dock = QDockWidget("Console", self)
        dock.setWidget(self.console_panel)
        self.addDockWidget(Qt.BottomDockWidgetArea, dock)
        self.console_toggle_action = dock.toggleViewAction()

    def _build_ai_assistant(self) -> None:
        """Optionally offer the AI assistant in the Console: an in-process MCP
        server exposing this live session, plus a ClaudeSession the Console's
        "Ask Claude" mode drives against it. Entirely best-effort — any missing
        dependency (the ``mcp`` extra or the ``claude`` binary) just leaves the
        Console as a plain Python console.

        The server/session are built *lazily* (see _activate_ai): constructing a
        MainWindow doesn't start a network server or a subprocess — that only
        happens the first time a user switches the Console to "Ask Claude".
        """
        self._mcp_server = None
        self._claude_session = None
        self._gui_invoker = None

        from phidler import ai

        # After the event loop starts, so constructing a window never opens a
        # network port by itself (tests build many windows).
        QTimer.singleShot(0, self._autostart_mcp_server)

        if not ai.ai_available():
            reason = ai.unavailable_reason()
            if reason:
                self.statusBar().showMessage(reason, 8000)
            return

        self.console_panel.set_claude_provider(self._activate_ai)

    def _activate_ai(self):
        """Build (once) and return the ClaudeSession, starting the in-process MCP
        server on first call. Returns None if it can't start. Invoked lazily by
        the Console when the user first selects "Ask Claude"."""
        if self._claude_session is not None:
            return self._claude_session
        try:
            from phidler.ai.claude_session import ClaudeSession

            server = self._ensure_mcp_server()
            self._claude_session = ClaudeSession(
                server.mcp_config_json(),
                server.allowed_tool_names(),
                parent=self,
            )
            self.statusBar().showMessage("AI assistant ready", 4000)
            return self._claude_session
        except Exception as exc:  # noqa: BLE001 - never let it break the console
            self._claude_session = None
            self.statusBar().showMessage(f"AI assistant unavailable: {exc}", 8000)
            return None

    def _ensure_mcp_server(self):
        """The app's MCP server, started if it is not running. One server
        serves both "Ask Claude" and outside clients (File → MCP Server…): it
        asks for a fixed port and requires the stored token. Raises if it
        cannot start."""
        if self._mcp_server is not None:
            return self._mcp_server
        from phidler.ai import mcp_server as ms

        if self._gui_invoker is None:
            self._gui_invoker = ms.GuiInvoker(self)
        server = ms.PhidlerMcpServer(
            self._gui_invoker,
            run_python=self.console_panel.run_python_from_agent,
            describe_session=self._ai_describe_session,
            list_components=self._ai_list_components,
            get_selection=self._ai_get_selection,
            port=ms.DEFAULT_PORT,
            token=ms.server_token(),
        )
        server.start()
        self._mcp_server = server
        return server

    def _stop_mcp_server(self) -> None:
        if self._mcp_server is not None:
            self._mcp_server.stop()
            self._mcp_server = None

    def _replace_mcp_token(self) -> None:
        """Make a new token; a running server restarts with it, and "Ask
        Claude" is pointed at the restarted server."""
        from phidler.ai import mcp_server as ms

        ms.new_server_token()
        if self._mcp_server is None:
            return
        self._stop_mcp_server()
        server = self._ensure_mcp_server()
        if self._claude_session is not None:
            self._claude_session._mcp_config_json = server.mcp_config_json()

    def _show_mcp_server_dialog(self) -> None:
        dialog = self._build_mcp_server_dialog()
        dialog.exec()

    def _build_mcp_server_dialog(self):
        from phidler import ai
        from phidler.ai import mcp_server as ms
        from phidler.panels.mcp_dialog import McpServerDialog

        reason = None
        if not ai.mcp_available():
            reason = (
                "The MCP server needs the MCP SDK, which is not installed here: "
                'pip install "phidler[ai]", then restart Phidler.'
            )
        return McpServerDialog(
            unavailable_reason=reason,
            get_server=lambda: self._mcp_server,
            start=self._ensure_mcp_server,
            stop=self._stop_mcp_server,
            new_token=self._replace_mcp_token,
            autostart=ms.autostart_enabled(),
            set_autostart=ms.set_autostart,
            parent=self,
        )

    def _autostart_mcp_server(self) -> None:
        """Start the server at launch when the user asked for that."""
        from phidler import ai
        from phidler.ai import mcp_server as ms

        if not (ai.mcp_available() and ms.autostart_enabled()):
            return
        try:
            server = self._ensure_mcp_server()
        except Exception as exc:  # noqa: BLE001 - never block start-up on this
            self.statusBar().showMessage(f"MCP server could not start: {exc}", 8000)
            return
        self.statusBar().showMessage(f"MCP server running at {server.url}", 5000)

    def _ai_describe_session(self) -> str:
        """Human-readable summary of the live project for the MCP describe_session
        tool. Runs on the GUI thread (via the server's invoker)."""
        doc = self.document
        ps = doc.project_settings
        sel_insts = set(self._selected_instance_ids())
        sel_routes = set(self._selected_route_ids())

        def sel_mark(is_selected: bool) -> str:
            return "  ← selected" if is_selected else ""

        lines = [
            f"Platform: {ps.platform_name} (core n={ps.core_index}, "
            f"cladding n={ps.clad_index}, core thickness {ps.thickness_um} µm).",
            "",
            self._ai_selection_summary(sel_insts, sel_routes),
            "",
            f"Instances ({len(doc.instances)}):",
        ]
        for inst in doc.instances.values():
            t = doc.get_transform(inst.id)
            ports = [p[0] for p in doc.get_ports_for_instance(inst.id)]
            kw = f" {inst.kwargs}" if inst.kwargs else ""
            lines.append(
                f"  #{inst.id} {inst.component_spec}{kw} at ({t.x:.3f}, {t.y:.3f}) "
                f"rot={t.rotation}° mirror={t.mirror}; ports: {', '.join(ports) or '(none)'}"
                f"{sel_mark(inst.id in sel_insts)}"
            )
        if not doc.instances:
            lines.append("  (none yet)")
        lines.append("")
        lines.append(f"Routes ({len(doc.routes)}):")
        for r in doc.routes.values():
            lines.append(
                f"  #{r.id} {r.cross_section}: #{r.instance_id_a}:{r.port_name_a} → "
                f"#{r.instance_id_b}:{r.port_name_b} (len {self.route_length_um(r):.2f} µm)"
                f"{sel_mark(r.id in sel_routes)}"
            )
        if not doc.routes:
            lines.append("  (none yet)")
        lines.append("")
        lines.append(
            "Edit via run_python using: place(spec, x=, y=, rotation=, mirror=, "
            "**kwargs) -> instance, route(inst_a_id, port_a, inst_b_id, port_b, "
            "cross_section='strip', tapers=True), taper(inst_id, port, width=None, "
            "length=None) -> a taper placed on that port, doc (the LayoutDocument), and "
            "selected_instance_ids() / selected_route_ids() for the current canvas "
            "selection. Call list_components to discover placeable component names, "
            "or get_selection for just what's selected right now."
        )
        return "\n".join(lines)

    def _ai_selection_summary(self, sel_insts: set[int], sel_routes: set[int]) -> str:
        """One-line canvas-selection summary shared by describe_session and the
        get_selection tool."""
        doc = self.document
        if not sel_insts and not sel_routes:
            return "Canvas selection: nothing selected."
        parts = []
        for inst_id in self._selected_instance_ids():  # preserve selection order
            inst = doc.instances.get(inst_id)
            if inst is not None:
                parts.append(f"instance #{inst_id} ({inst.component_spec})")
        for route_id in self._selected_route_ids():
            parts.append(f"route #{route_id}")
        return "Canvas selection: " + "; ".join(parts) + "."

    def _ai_get_selection(self) -> str:
        """What the user currently has selected on the canvas, with enough detail
        (ids, component specs, positions, ports) to act on it. Runs on the GUI
        thread via the server's invoker."""
        doc = self.document
        sel_insts = self._selected_instance_ids()
        sel_routes = self._selected_route_ids()
        sel_anns = self._selected_annotation_ids()
        if not (sel_insts or sel_routes or sel_anns):
            return "Nothing is selected on the canvas."
        lines = []
        if sel_insts:
            lines.append(f"Selected instances ({len(sel_insts)}):")
            for inst_id in sel_insts:
                inst = doc.instances.get(inst_id)
                if inst is None:
                    continue
                t = doc.get_transform(inst_id)
                ports = [p[0] for p in doc.get_ports_for_instance(inst_id)]
                kw = f" {inst.kwargs}" if inst.kwargs else ""
                lines.append(
                    f"  #{inst_id} {inst.component_spec}{kw} at ({t.x:.3f}, {t.y:.3f}) "
                    f"rot={t.rotation}° mirror={t.mirror}; ports: {', '.join(ports) or '(none)'}"
                )
        if sel_routes:
            lines.append(f"Selected routes ({len(sel_routes)}):")
            for route_id in sel_routes:
                r = doc.routes.get(route_id)
                if r is not None:
                    lines.append(
                        f"  #{route_id} {r.cross_section}: #{r.instance_id_a}:{r.port_name_a} → "
                        f"#{r.instance_id_b}:{r.port_name_b}"
                    )
        if sel_anns:
            lines.append(f"Selected notes ({len(sel_anns)}): {', '.join(f'#{a}' for a in sel_anns)}")
        lines.append(
            "\nIn run_python, selected_instance_ids() and selected_route_ids() "
            "return these ids live."
        )
        return "\n".join(lines)

    def _ai_list_components(self, filter: str = "") -> list[str]:
        """Placeable component names (optionally substring-filtered) for the MCP
        list_components tool."""
        from phidler.pdk_catalog import build_catalog

        needle = filter.strip().lower()
        names: list[str] = []
        for specs in build_catalog().values():
            for spec in specs:
                if not needle or needle in spec.name.lower():
                    names.append(spec.name)
        return sorted(set(names))

    # -- unsaved-changes tracking ---------------------------------------------

    def _on_clean_changed(self, _clean: bool) -> None:
        self._refresh_title()

    def _is_modified(self) -> bool:
        """Whether the project has unsaved changes: any undoable edit off the last
        saved point, or a non-undoable document change (settings, imports)."""
        return self._extra_dirty or not self.undo_stack.isClean()

    def _mark_dirty(self) -> None:
        """Flag a change that doesn't go through the undo stack (so the title and
        the on-exit prompt still notice it)."""
        if not self._extra_dirty:
            self._extra_dirty = True
            self._refresh_title()

    def _mark_saved(self) -> None:
        """Reset to a clean baseline after a save/open/new."""
        self.undo_stack.setClean()
        self._extra_dirty = False
        self._refresh_title()

    def _refresh_title(self) -> None:
        """Window title: 'name[*] — Phidler'. Qt renders the [*] as a modified
        marker (a leading '*' on Windows/Linux, the standard document-edited dot
        on macOS) whenever setWindowModified is True."""
        name = os.path.basename(self.project_path) if self.project_path else "Untitled"
        self.setWindowTitle(f"{name}[*] — Phidler")
        self.setWindowModified(self._is_modified())

    def _maybe_save_before_discarding(self) -> bool:
        """Offer to save if there are unsaved changes, before an action that would
        discard them (close, New, Open). Returns False if the user cancels (the
        caller must then abort); True to proceed."""
        if not self._is_modified():
            return True
        name = os.path.basename(self.project_path) if self.project_path else "this project"
        reply = QMessageBox.question(
            self,
            "Unsaved changes",
            f"Save changes to {name} before closing?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            QMessageBox.Save,
        )
        if reply == QMessageBox.Cancel:
            return False
        if reply == QMessageBox.Save:
            return self._save_project()  # False if the user cancels the Save-As dialog
        return True  # Discard

    def closeEvent(self, event) -> None:
        # Prompt to save unsaved work before anything is torn down; a Cancel here
        # aborts the close entirely.
        if not self._maybe_save_before_discarding():
            event.ignore()
            return
        # Best-effort teardown of the optional AI assistant. The MCP server
        # thread is a daemon and the claude process is parented to this window,
        # so both would die with the app anyway; this just shuts them down
        # promptly and cleanly.
        if getattr(self, "_claude_session", None) is not None:
            self._claude_session.cancel()
        if getattr(self, "_mcp_server", None) is not None:
            self._mcp_server.stop()
        super().closeEvent(event)

    def _build_transform_overlay(self) -> None:
        self.transform_handles = TransformHandleSet(
            self.scene, self.document, self.undo_stack,
            # A drag-resize changes a parameter: show the new value in the panel.
            on_resized=lambda _inst_id: self._on_selection_changed(),
        )

        # A periodic refresh, not signal-driven hooks into every possible
        # view-mutating interaction (pan/zoom/resize/drag-in-progress):
        # simpler and more robust than trying to enumerate every path that
        # could move the selected item on screen. Skipped while a handle
        # is mid-drag, or the live drag position would be clobbered by a
        # stale re-read of the document's not-yet-committed transform.
        self._overlay_timer = QTimer(self)
        self._overlay_timer.setInterval(120)
        self._overlay_timer.timeout.connect(self._update_transform_overlay)
        self._overlay_timer.start()

    def _selected_single_instance_id(self) -> int | None:
        ids = self._selected_instance_ids()
        return ids[0] if len(ids) == 1 else None

    def _update_transform_overlay(self) -> None:
        inst_id = self._selected_single_instance_id()
        if inst_id is None or inst_id not in self.scene.items_by_inst:
            self.transform_handles.hide()
            return
        # The properties panel reads the document's committed transform,
        # not the handle's live in-progress drag position — so during an
        # active handle drag this still shows the pre-drag value until the
        # drag commits on release, rather than tracking the live preview.
        # A reasonable v1 simplification: update_transform() already
        # has its own guard against clobbering the user's own typing
        # (_is_editing_transform), so this is safe to call unconditionally.
        t = self.document.get_transform(inst_id)
        self.properties_panel.update_transform(t.x, t.y, t.rotation, t.mirror, t.mag)

        if self.transform_handles.is_interacting():
            return
        self.transform_handles.show_for(inst_id)

    def _on_undo_index_changed(self, _index: int) -> None:
        self.layers_panel.refresh(self.document.layers)
        self.drc_panel.set_layers(self.document.layers)

    def _on_run_drc(self, layer_key: tuple, min_width: float, min_spacing: float) -> None:
        violations = run_drc(self.document, layer_key, min_width, min_spacing)
        self.drc_panel.show_results(violations)
        self.scene.show_drc_violations(violations)
        self.statusBar().showMessage(f"DRC: {len(violations)} violation(s) against entered thresholds", 5000)

    def _on_violation_selected(self, left: float, bottom: float, right: float, top: float) -> None:
        self.view.centerOn(QPointF((left + right) / 2, (bottom + top) / 2))

    # -- toolbar / menus ------------------------------------------------------

    def _build_toolbar(self) -> None:
        # The controls are split across several named toolbars rather than one
        # long bar. A single bar wider than the window collapses its overflow
        # into Qt's ">>" extension popup, and that popup auto-closes the moment
        # an embedded combo/spinbox opens its own dropdown — so those controls
        # become unusable at any normal window width. Multiple shorter toolbars
        # wrap onto toolbar rows instead (the break below starts the second
        # row), keeping every control directly clickable.
        toolbar = QToolBar("Tools")
        self.addToolBar(toolbar)

        place_action = toolbar.addAction("Place Straight Waveguide")
        place_action.setToolTip(
            "Drop a default straight waveguide at the origin — a quick way to get a "
            "first element down. The component palette on the left has the full set."
        )
        place_action.triggered.connect(self._place_straight_waveguide)

        self.route_action = toolbar.addAction("Route")
        self.route_action.setCheckable(True)
        self.route_action.setToolTip(
            "Click a port, then click another port to route between them. "
            "Esc cancels a half-finished route; Esc again exits routing."
        )
        self.route_action.toggled.connect(self.view.set_routing_mode)

        self.measure_action = toolbar.addAction("Measure")
        self.measure_action.setCheckable(True)
        self.measure_action.setToolTip(
            "Click two points (snaps to a nearby port) to show the distance between them (Esc to exit)"
        )
        self.measure_action.toggled.connect(self.view.set_measure_mode)

        # Annotation tools: a pinned text note, and two callout drawings that
        # point out what a note is about. Each is a checkable mode; toggling one
        # sets the view's annotate mode, and _on_annotate_mode_changed keeps the
        # three buttons mutually exclusive and in sync with Esc/other tools.
        toolbar = QToolBar("Annotate")
        self.addToolBar(toolbar)

        self.note_action = toolbar.addAction("Add Note")
        self.note_action.setCheckable(True)
        self.note_action.setToolTip("Click on the canvas to drop a text note. Double-click a note to edit it. (Esc to exit)")
        self.note_action.toggled.connect(lambda on: self.view.set_annotate_mode("note" if on else ""))

        self.callout_box_action = toolbar.addAction("Draw Box")
        self.callout_box_action.setCheckable(True)
        self.callout_box_action.setToolTip(
            "Select a note, then drag a rectangle to mark the region it's about. (Esc to exit)"
        )
        self.callout_box_action.toggled.connect(lambda on: self.view.set_annotate_mode("box" if on else ""))

        self.callout_arrow_action = toolbar.addAction("Draw Arrow")
        self.callout_arrow_action.setCheckable(True)
        self.callout_arrow_action.setToolTip(
            "Select a note, then drag an arrow from it to the thing it points at. (Esc to exit)"
        )
        self.callout_arrow_action.toggled.connect(lambda on: self.view.set_annotate_mode("arrow" if on else ""))

        toolbar = QToolBar("Routing")
        self.addToolBar(toolbar)

        toolbar.addWidget(QLabel(" Cross-section: "))
        self.cross_section_combo = QComboBox()
        self.cross_section_combo.addItems(list_cross_section_names())
        self.cross_section_combo.setCurrentText(self.route_cross_section)
        self.cross_section_combo.setToolTip(
            "The gdsfactory cross-section new routes are drawn with — it sets the "
            "route's waveguide width and layers (strip, rib, nitride, …)."
        )
        self.cross_section_combo.currentTextChanged.connect(self._on_route_cross_section_changed)
        toolbar.addWidget(self.cross_section_combo)

        toolbar.addWidget(QLabel(" Width: "))
        self.waveguide_width_spin = QDoubleSpinBox()
        self.waveguide_width_spin.setDecimals(3)
        self.waveguide_width_spin.setRange(0.0, 100.0)
        self.waveguide_width_spin.setSingleStep(0.05)
        self.waveguide_width_spin.setSuffix(" µm")
        self.waveguide_width_spin.setSpecialValueText("PDK")  # shown at 0
        self.waveguide_width_spin.setKeyboardTracking(False)
        self.waveguide_width_spin.setValue(self.document.project_settings.waveguide_width_um or 0.0)
        self.waveguide_width_spin.setToolTip(
            "The project waveguide width (also in File > Project Settings). Changing it "
            "redraws every route in the project cross-section and every component built "
            "in it, placed or new, at this width. 0 uses the PDK's width."
        )
        # valueChanged with keyboard tracking off: fires on the arrows and on
        # Enter / focus-out, not on every typed digit.
        self.waveguide_width_spin.valueChanged.connect(lambda _v: self._on_waveguide_width_edited())
        toolbar.addWidget(self.waveguide_width_spin)

        toolbar.addWidget(QLabel(" Goal: "))
        self.route_goal_spin = QDoubleSpinBox()
        self.route_goal_spin.setDecimals(3)
        self.route_goal_spin.setRange(0.0, 1e9)  # 0 == no length goal
        self.route_goal_spin.setToolTip(
            "Target length for the next route (0 = none). Units chosen alongside.\n"
            "Time units convert to length via the current effective index."
        )
        toolbar.addWidget(self.route_goal_spin)
        self.route_goal_unit_combo = QComboBox()
        self.route_goal_unit_combo.addItems(["µm", "fs", "ns"])
        toolbar.addWidget(self.route_goal_unit_combo)
        self.route_auto_match_check = QCheckBox("Auto")
        self.route_auto_match_check.setChecked(True)
        self.route_auto_match_check.setToolTip(
            "Auto: insert an adiabatic meander to approach the goal length.\n"
            "Off (manual): route directly and just report actual vs goal."
        )
        toolbar.addWidget(self.route_auto_match_check)
        self.route_diagonal_check = QCheckBox("Diagonal")
        self.route_diagonal_check.setChecked(True)  # on by default: prefer the short diagonal path
        self.route_diagonal_check.setToolTip(
            "Route directly with all-angle (diagonal) bends instead of\n"
            "manhattan, so a route takes the short diagonal path rather than\n"
            "U-turning on port orientation. Falls back to manhattan when a pair\n"
            "of ports can't be all-angle routed. Ignored when a length goal is set."
        )
        toolbar.addWidget(self.route_diagonal_check)
        self.route_taper_check = QCheckBox("Taper")
        self.route_taper_check.setChecked(True)
        self.route_taper_check.setToolTip(
            "Where a route meets a port of a different width, draw a taper\n"
            "between them instead of an abrupt step. The taper belongs to the\n"
            "route and is redrawn with it. To place a taper as a component of\n"
            "its own, right-click a port and choose Add Taper."
        )
        toolbar.addWidget(self.route_taper_check)

        # Second toolbar row: grid/snap/units, then the export + simulate actions.
        self.addToolBarBreak()
        toolbar = QToolBar("Grid & Units")
        self.addToolBar(toolbar)

        toolbar.addWidget(QLabel(" Grid (µm): "))
        self.grid_pitch_spin = QDoubleSpinBox()
        self.grid_pitch_spin.setDecimals(3)
        self.grid_pitch_spin.setRange(0.001, 1000.0)  # > 0: drawBackground's pitch-scaling loop requires it
        self.grid_pitch_spin.setSingleStep(0.1)
        self.grid_pitch_spin.setValue(self.view.grid_pitch)
        self.grid_pitch_spin.setToolTip(
            "Spacing of the background grid, in µm. When Snap is on, this is also "
            "the step that placement, dragging and routing round to."
        )
        self.grid_pitch_spin.valueChanged.connect(self._on_grid_pitch_changed)
        toolbar.addWidget(self.grid_pitch_spin)

        self.snap_checkbox = QCheckBox("Snap")
        self.snap_checkbox.setChecked(self.view.snap_enabled)
        self.snap_checkbox.setToolTip(
            "Snap placement, dragging and routing to the grid pitch on the left. "
            "Turn off for free, unsnapped positioning."
        )
        self.snap_checkbox.toggled.connect(self._on_snap_enabled_changed)
        toolbar.addWidget(self.snap_checkbox)

        toolbar.addWidget(QLabel(" Units: "))
        self.units_combo = QComboBox()
        for label, _ in UNIT_MODES:
            self.units_combo.addItem(label)
        self.units_combo.setToolTip(
            "Switch coordinate display between spatial (µm / nm) and propagation time (fs / ns).\n"
            "Propagation time uses the effective phase index from the last\n"
            "mode solve (or the core index if no solve has been run)."
        )
        self.units_combo.currentIndexChanged.connect(self._on_unit_mode_changed)
        toolbar.addWidget(self.units_combo)

        toolbar = QToolBar("Export & Simulate")
        self.addToolBar(toolbar)

        export_action = toolbar.addAction("Export GDS…")
        export_action.setToolTip("Write the current layout to a GDSII (.gds) file for a foundry/PDK toolchain.")
        export_action.triggered.connect(self._export_gds)

        toolbar.addSeparator()
        self.fdtd_window_action = toolbar.addAction("Simulate")
        self.fdtd_window_action.setToolTip("Open the FDTD simulation window (mode solve + propagation)")
        self.fdtd_window_action.triggered.connect(self._open_fdtd_window)

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        file_menu.setToolTipsVisible(True)  # show the per-item tooltips below on hover

        new_action = file_menu.addAction("New")
        new_action.setShortcut(QKeySequence.New)
        new_action.triggered.connect(self._new_project)

        project_settings_action = file_menu.addAction("Project Settings…")
        project_settings_action.setToolTip(
            "Material platform, core/cladding indices, thicknesses, and rib/slab "
            "etch layers — drives the FDTD stack and the suggested width. Reopenable "
            "anytime without clearing your design."
        )
        project_settings_action.triggered.connect(self._edit_project_settings)

        file_menu.addSeparator()

        open_action = file_menu.addAction("Open…")
        open_action.setShortcut(QKeySequence.Open)
        open_action.triggered.connect(self._open_project)

        save_action = file_menu.addAction("Save")
        save_action.setShortcut(QKeySequence.Save)
        save_action.triggered.connect(self._save_project)

        save_as_action = file_menu.addAction("Save As…")
        save_as_action.setShortcut(QKeySequence.SaveAs)
        save_as_action.triggered.connect(self._save_project_as)

        file_menu.addSeparator()

        import_ref_action = file_menu.addAction("Import Reference GDS…")
        import_ref_action.setToolTip(
            "Load a GDS as a non-editable backdrop to trace or align against — it's "
            "shown dimmed and is not part of your design or export."
        )
        import_ref_action.triggered.connect(self._import_reference_gds)

        clear_ref_action = file_menu.addAction("Clear Reference")
        clear_ref_action.setToolTip("Remove the reference GDS backdrop.")
        clear_ref_action.triggered.connect(self._clear_reference_gds)

        file_menu.addSeparator()

        import_custom_action = file_menu.addAction("Import Custom Components…")
        import_custom_action.setToolTip(
            "Load components from a Python file (gdsfactory @cell functions) so they "
            "appear in the palette and can be placed like built-ins."
        )
        import_custom_action.triggered.connect(self._import_custom_components)

        import_component_action = file_menu.addAction("Import Component…")
        import_component_action.setToolTip(
            "Load a component file (*.pcomp.json): a part's layout, ports, pins and circuit "
            "model in one file, like a KiCad library part.")
        import_component_action.triggered.connect(self._import_component_file)

        export_component_action = file_menu.addAction("Export Selection as Component…")
        export_component_action.setToolTip(
            "Write the selected instance(s) as a component file, with their circuit model; "
            "several instances become one part whose pins are their open ports and pads.")
        export_component_action.triggered.connect(self._export_selection_as_component)

        libraries_action = file_menu.addAction("Component Libraries…")
        libraries_action.setToolTip("Folders of component files to show in the palette at start-up.")
        libraries_action.triggered.connect(self._edit_component_libraries)

        file_menu.addSeparator()

        export_action = file_menu.addAction("Export GDS…")
        export_action.triggered.connect(self._export_gds)

        export_script_action = file_menu.addAction("Export Python Script…")
        export_script_action.setToolTip(
            "Write the layout as a runnable gdsfactory Python script — an alternative "
            "to GDS that re-creates the design (and routes) in code."
        )
        export_script_action.triggered.connect(self._export_python_script)

        file_menu.addSeparator()
        self.mcp_server_action = file_menu.addAction("MCP Server…")
        self.mcp_server_action.setToolTip(
            "Let an outside assistant (Claude Code, Claude Desktop, any MCP client) edit "
            "the layout open in this window."
        )
        self.mcp_server_action.triggered.connect(self._show_mcp_server_dialog)

        edit_menu = self.menuBar().addMenu("&Edit")
        edit_menu.setToolTipsVisible(True)

        undo_action = self.undo_stack.createUndoAction(self, "Undo")
        undo_action.setShortcut(QKeySequence.Undo)
        edit_menu.addAction(undo_action)

        redo_action = self.undo_stack.createRedoAction(self, "Redo")
        redo_action.setShortcut(QKeySequence.Redo)
        edit_menu.addAction(redo_action)

        edit_menu.addSeparator()

        # Stored as self.<x>_action (not local vars) so the canvas
        # right-click context menu can reuse these exact QAction objects
        # instead of duplicating their wiring.
        self.delete_action = edit_menu.addAction("Delete")
        self.delete_action.setShortcut(QKeySequence.Delete)
        self.delete_action.triggered.connect(self._delete_selected)

        self.rotate_action = edit_menu.addAction("Rotate 90°")
        self.rotate_action.setShortcut("R")
        self.rotate_action.triggered.connect(self._rotate_selected)

        self.flip_h_action = edit_menu.addAction("Flip Horizontal")
        self.flip_h_action.setShortcut("H")
        self.flip_h_action.triggered.connect(lambda: self._flip_selected("h"))

        self.flip_v_action = edit_menu.addAction("Flip Vertical")
        self.flip_v_action.setShortcut("V")
        self.flip_v_action.triggered.connect(lambda: self._flip_selected("v"))

        self.reset_transform_action = edit_menu.addAction("Reset Transform")
        self.reset_transform_action.setToolTip(
            "Reset the selected instance's rotation, mirror and scale to defaults. "
            "Its position is left where it is."
        )
        self.reset_transform_action.triggered.connect(self._reset_selected_transform)

        self._build_align_actions()
        align_menu = edit_menu.addMenu("Align")
        for action in self.align_actions:
            align_menu.addAction(action)
        align_menu.addSeparator()
        for action in self.distribute_actions:
            align_menu.addAction(action)

        edit_menu.addSeparator()

        self.copy_action = edit_menu.addAction("Copy")
        self.copy_action.setShortcut(QKeySequence.Copy)
        self.copy_action.triggered.connect(self._copy_selected)

        self.paste_action = edit_menu.addAction("Paste")
        self.paste_action.setShortcut(QKeySequence.Paste)
        self.paste_action.triggered.connect(self._paste_clipboard)

        self.duplicate_action = edit_menu.addAction("Duplicate")
        self.duplicate_action.setShortcut("Ctrl+D")
        self.duplicate_action.setToolTip(
            "Place a copy of each selected component next to it, with the same "
            "parameters, rotation, flip, scale and array. The copies become the selection."
        )
        self.duplicate_action.triggered.connect(self._duplicate_selected)

        edit_menu.addSeparator()

        self.select_all_action = edit_menu.addAction("Select All")
        self.select_all_action.setShortcut(QKeySequence.SelectAll)
        self.select_all_action.triggered.connect(self._select_all)

        view_menu = self.menuBar().addMenu("&View")
        view_menu.setToolTipsVisible(True)

        self.zoom_fit_action = view_menu.addAction("Zoom to Fit")
        self.zoom_fit_action.setShortcut("Ctrl+0")
        self.zoom_fit_action.triggered.connect(self.view.zoom_to_fit)

        self.zoom_selection_action = view_menu.addAction("Zoom to Selection")
        self.zoom_selection_action.setShortcut("Ctrl+Shift+0")
        self.zoom_selection_action.triggered.connect(self.view.zoom_to_selection)

        view_menu.addSeparator()
        self.thumbnails_action = view_menu.addAction("Component Thumbnails")
        self.thumbnails_action.setCheckable(True)
        self.thumbnails_action.setChecked(True)
        self.thumbnails_action.setToolTip(
            "Show a rendered thumbnail next to each component in the palette "
            "(rendered in the background; resets to on each launch)."
        )
        self.thumbnails_action.toggled.connect(self.palette.set_thumbnails_visible)

        view_menu.addSeparator()
        panels_menu = view_menu.addMenu("Panels")
        # toggleViewAction() gives a checkable action that stays in sync with
        # the dock's actual visibility (closing a dock unchecks it, and back).
        self.console_toggle_action.setText("Console")
        for dock in (
            self.palette_dock,
            self.properties_dock,
            self.layers_dock,
            self.drc_dock,
        ):
            panels_menu.addAction(dock.toggleViewAction())
        panels_menu.addAction(self.console_toggle_action)

        view_menu.addSeparator()
        self.fullscreen_action = view_menu.addAction("Full Screen")
        self.fullscreen_action.setShortcut("F11")
        self.fullscreen_action.setCheckable(True)
        self.fullscreen_action.triggered.connect(self._toggle_fullscreen)

        self.view.context_menu_requested.connect(self._show_canvas_context_menu)
        self.view.overlap_hint.connect(lambda msg: self.statusBar().showMessage(msg, 4000))
        self.view.select_mode_changed.connect(lambda msg: self.statusBar().showMessage(msg, 2000))

    def _on_cursor_position_changed(self, x: float, y: float) -> None:
        self._last_canvas_pos_um = (x, y)  # so toolbar/quick placements land where you're looking
        x_d = self.view.um_to_display(x)
        y_d = self.view.um_to_display(y)
        unit = self.view.unit_str()
        self.cursor_pos_label.setText(f"X: {x_d:.3f} {unit}   Y: {y_d:.3f} {unit}")

    def _placement_point_um(self) -> tuple[float, float]:
        """Where a direct (non-armed) placement should drop a component: the
        cursor's last position over the canvas if it has one, else the centre of
        the visible area — never the origin, which is usually off-screen."""
        if self._last_canvas_pos_um is not None:
            x, y = self._last_canvas_pos_um
        else:
            center = self.view.mapToScene(self.view.viewport().rect().center())
            x, y = center.x(), center.y()
        return self.view.snap(x), self.view.snap(y)

    def _on_unit_mode_changed(self, idx: int) -> None:
        mode = UNIT_MODES[idx][1]
        self.view.set_unit_mode(mode)
        # Propagate to the FDTD window's field views if it has been opened
        if self._fdtd_window is not None:
            self._fdtd_window.mode_view.set_unit_mode(mode)
            self._fdtd_window.run_view.set_unit_mode(mode)

    # -- actions --------------------------------------------------------------

    def _place_straight_waveguide(self) -> None:
        x, y = self._placement_point_um()
        command = AddInstanceCommand(self.document, self.scene, "straight", {"length": 10.0, "width": self.document.waveguide_width_um()}, x=x, y=y)
        self._push_add_instance(command, "straight")

    def _on_placement_armed_changed(self, armed: bool) -> None:
        # A single palette click already arms placement; surface that clearly so
        # it doesn't look like nothing happened (and prompt a needless double
        # click), and tell the user the next step.
        if armed and self.view.armed_component is not None:
            self.statusBar().showMessage(
                f"Click on the canvas to place {self.view.armed_component} (Esc to cancel)"
            )

    def _on_placement_requested(self, component_spec: str, x: float, y: float) -> None:
        command = AddInstanceCommand(self.document, self.scene, component_spec, {}, x=x, y=y)
        self._push_add_instance(command, component_spec)

    def _push_add_instance(self, command: AddInstanceCommand, component_spec: str) -> None:
        self.undo_stack.push(command)
        if command.error is not None:
            self.undo_stack.undo()  # pop the no-op command back off the stack
            self.statusBar().showMessage(f"Could not place {component_spec}: {command.error}", 6000)
            return
        self.statusBar().showMessage(f"Placed {component_spec} (instance #{command.inst_id})", 3000)

    def _selected_instance_ids(self) -> list[int]:
        # Filter by document membership (not item.is_route): the selection can
        # also hold routes, the reference backdrop, and annotation items, whose
        # ids aren't instance ids. Ids are unique across families (shared
        # counter), so membership is an exact test.
        return [
            item.inst_id
            for item in self.scene.selectedItems()
            if getattr(item, "inst_id", None) in self.document.instances
        ]

    def _selected_route_ids(self) -> list[int]:
        return [
            item.inst_id
            for item in self.scene.selectedItems()
            if getattr(item, "inst_id", None) in self.document.routes
        ]

    def _selected_annotation_ids(self) -> list[int]:
        return [
            item.ann_id
            for item in self.scene.selectedItems()
            if getattr(item, "ann_id", None) in self.document.annotations
        ]

    def _on_routing_mode_changed(self, enabled: bool) -> None:
        self.route_action.setChecked(enabled)
        if not enabled:
            self._pending_route_port = None
        else:
            self.statusBar().showMessage("Route: click a port to start", 3000)

    def _on_measure_mode_changed(self, enabled: bool) -> None:
        self.measure_action.setChecked(enabled)
        if enabled:
            self.statusBar().showMessage("Measure: click a first point", 3000)

    def _on_measurement_taken(self, dx: float, dy: float, distance: float) -> None:
        self.statusBar().showMessage(f"Distance: {distance:.3f} µm  (dx={dx:.3f}, dy={dy:.3f})", 8000)

    def _on_route_cross_section_changed(self, name: str) -> None:
        self.route_cross_section = name

    def _on_grid_pitch_changed(self, value: float) -> None:
        self.view.grid_pitch = value
        self.view.viewport().update()

    def _on_snap_enabled_changed(self, enabled: bool) -> None:
        self.view.snap_enabled = enabled

    def _on_route_pick_cancelled(self) -> None:
        """The view dropped a half-finished route (first Esc); clear our pending
        start port to match and hint that a second Esc exits routing mode."""
        self._pending_route_port = None
        self.statusBar().showMessage("Route cancelled — pick a start port (Esc again to exit routing)", 3000)

    # -- annotations (notes + callouts) -------------------------------------

    def _on_annotate_mode_changed(self, mode: str) -> None:
        """Keep the three annotate toolbar buttons mutually exclusive and in
        sync with the view (which is the source of truth — Esc or another tool
        can clear the mode without going through a button)."""
        self.note_action.setChecked(mode == "note")
        self.callout_box_action.setChecked(mode == "box")
        self.callout_arrow_action.setChecked(mode == "arrow")
        hints = {
            "note": "Add note: click on the canvas to place it",
            "box": "Draw box: select a note, then drag a rectangle around what it's about",
            "arrow": "Draw arrow: select a note, then drag an arrow to what it points at",
        }
        if mode in hints:
            self.statusBar().showMessage(hints[mode], 4000)

    def _on_note_requested(self, x: float, y: float) -> None:
        text, ok = QInputDialog.getMultiLineText(self, "Add note", "Note text:", "")
        if not ok or not text.strip():
            return
        self.undo_stack.push(AddAnnotationCommand(self.document, self.scene, text.strip(), x, y))

    def _on_callout_requested(self, kind: str, x0: float, y0: float, x1: float, y1: float) -> None:
        ann_ids = self._selected_annotation_ids()
        if len(ann_ids) != 1:
            self.statusBar().showMessage("Select exactly one note first, then draw its callout.", 4000)
            return
        ann_id = ann_ids[0]
        ann = self.document.annotations[ann_id]
        # Store the drag relative to the note's pin so the callout moves with it.
        shape = CalloutShape(kind=kind, points=[(x0 - ann.x, y0 - ann.y), (x1 - ann.x, y1 - ann.y)])
        self.undo_stack.push(AddCalloutCommand(self.document, self.scene, ann_id, shape))
        self.statusBar().showMessage(f"Added {kind} callout to note #{ann_id}", 2000)

    def _on_annotation_edit_requested(self, ann_id: int) -> None:
        ann = self.document.annotations.get(ann_id)
        if ann is None:
            return
        text, ok = QInputDialog.getMultiLineText(self, "Edit note", "Note text:", ann.text)
        if not ok or text.strip() == ann.text:
            return
        self.undo_stack.push(EditAnnotationTextCommand(self.document, self.scene, ann_id, ann.text, text.strip()))

    def _on_port_clicked(self, inst_id: int, port_name: str) -> None:
        if self._pending_route_port is None:
            self._pending_route_port = (inst_id, port_name)
            self.view.set_route_anchor(self.view._port_scene_pos(inst_id, port_name))
            self.statusBar().showMessage(f"Route: click the second port (from #{inst_id}:{port_name})", 5000)
            return
        a_inst_id, a_port = self._pending_route_port
        self._pending_route_port = None
        self.view.set_route_anchor(None)  # second port picked (or cancelled): drop the preview track
        if (a_inst_id, a_port) == (inst_id, port_name):
            return
        goal_um = self._route_goal_length_um()
        command = AddRouteCommand(
            self.document,
            self.scene,
            a_inst_id,
            a_port,
            inst_id,
            port_name,
            cross_section=self.route_cross_section,
            goal_length_um=goal_um,
            auto_match=bool(goal_um) and self.route_auto_match_check.isChecked(),
            diagonal=self.route_diagonal_check.isChecked(),
            tapers=self.route_taper_check.isChecked(),
        )
        self.undo_stack.push(command)
        if command.error is not None:
            self.undo_stack.undo()  # pop the no-op command back off the stack
            self.statusBar().showMessage(f"Routing failed: {command.error}", 5000)
            return
        route = self.document.routes[command.route_id]
        if route.goal_length_um:
            actual = self.route_length_um(route)
            self.statusBar().showMessage(
                f"Routed #{a_inst_id}:{a_port} -> #{inst_id}:{port_name}   "
                f"goal {route.goal_length_um:.3f} µm, actual {actual:.3f} µm "
                f"(Δ {actual - route.goal_length_um:+.3f} µm)",
                6000,
            )
        else:
            self.statusBar().showMessage(f"Routed #{a_inst_id}:{a_port} -> #{inst_id}:{port_name}", 3000)

    def _goal_length_to_um(self, value: float, unit: str) -> float | None:
        """A target length/delay in the given unit converted to µm (0 → None).
        Time units invert t = x·n_eff/c₀, the same effective index the unit
        switch uses. Shared by the routing toolbar and the route length editor."""
        if value <= 0:
            return None
        if unit == "fs":
            return value * C0_UM_PER_FS / self.view.n_eff
        if unit == "ns":
            return value * (C0_UM_PER_FS * 1e6) / self.view.n_eff
        return value

    def _route_goal_length_um(self) -> float | None:
        """The toolbar goal length converted to µm (0 → None)."""
        return self._goal_length_to_um(
            self.route_goal_spin.value(), self.route_goal_unit_combo.currentText()
        )

    def _on_selection_changed(self) -> None:
        ids = self._selected_instance_ids()
        if len(ids) != 1:
            route_ids = self._selected_route_ids()
            # Exactly one route (and no instance) selected -> offer its length
            # editor in the Properties panel, so a placed route's length can be
            # changed after the fact.
            if len(route_ids) == 1 and not ids:
                route = self.document.routes.get(route_ids[0])
                if route is not None:
                    length_um = self.route_length_um(route)
                    time_fs = length_um * self.view.n_eff / C0_UM_PER_FS
                    time_str = f"{time_fs / 1000:.3f} ps" if time_fs >= 1000 else f"{time_fs:.1f} fs"
                    self.properties_panel.show_route(
                        route.id, length_um, route.goal_length_um, route.auto_match, time_str
                    )
                    self._show_route_readout()
                    return
            self.properties_panel.clear()
            self._show_route_readout()
            return
        inst_id = ids[0]
        inst = self.document.instances[inst_id]
        spec = self.catalog_by_name.get(inst.component_spec)
        if spec is None:
            self.properties_panel.clear()
            return
        a = inst.array
        self.properties_panel.show_instance(
            inst_id,
            inst.component_spec,
            spec.signature,
            self.document.default_width_kwargs(inst.component_spec, inst.kwargs),
            columns=a.columns,
            rows=a.rows,
            column_pitch=a.column_pitch,
            row_pitch=a.row_pitch,
            bbox_extent=self.document.get_bbox_extent_for_instance(inst_id),
        )
        t = self.document.get_transform(inst_id)
        self.properties_panel.update_transform(t.x, t.y, t.rotation, t.mirror, t.mag)

    def route_length_um(self, route) -> float:
        """A route's physical length in µm (PlacedRoute.length is in database
        units = nm, so scale by the layout's dbu)."""
        return route.length * self.document.top.kcl.dbu

    def _show_route_readout(self) -> None:
        """When exactly one route is selected, report its length and the
        propagation time that length implies at the current effective index
        (the same n_eff the µm↔fs/ns unit switch uses)."""
        route_ids = self._selected_route_ids()
        if len(route_ids) != 1:
            return
        route = self.document.routes.get(route_ids[0])
        if route is None:
            return
        length_um = self.route_length_um(route)
        n_eff = self.view.n_eff
        time_fs = length_um * n_eff / C0_UM_PER_FS
        time_str = f"{time_fs / 1000:.3f} ps" if time_fs >= 1000 else f"{time_fs:.1f} fs"
        msg = f"Route #{route.id}: {length_um:.3f} µm   ·   {time_str}  (n={n_eff:.3f})"
        if route.goal_length_um:
            mode = "auto" if route.auto_match and route.meander_amplitude_um is not None else "manual"
            msg += f"   ·   goal {route.goal_length_um:.3f} µm (Δ {length_um - route.goal_length_um:+.3f}, {mode})"
        self.statusBar().showMessage(msg, 0)

    def _on_route_length_applied(self, route_id: int, value: float, unit: str, auto: bool) -> None:
        """Re-route a placed route to a new length target (from the Properties
        panel's route editor), as one undoable step."""
        route = self.document.routes.get(route_id)
        if route is None:
            return
        goal_um = self._goal_length_to_um(value, unit)
        command = SetRouteLengthCommand(
            self.document,
            self.scene,
            route_id,
            route.goal_length_um,
            route.auto_match,
            goal_um,
            bool(goal_um) and auto,
        )
        self.undo_stack.push(command)
        if command.error is not None:
            self.undo_stack.undo()  # pop the no-op command back off the stack
            self.statusBar().showMessage(f"Re-route failed: {command.error}", 5000)
            return
        updated = self.document.routes.get(route_id)
        if updated is not None:
            actual = self.route_length_um(updated)
            if updated.goal_length_um:
                self.statusBar().showMessage(
                    f"Route #{route_id}: goal {updated.goal_length_um:.3f} µm, "
                    f"actual {actual:.3f} µm (Δ {actual - updated.goal_length_um:+.3f} µm)",
                    6000,
                )
            else:
                self.statusBar().showMessage(f"Route #{route_id}: length goal cleared ({actual:.3f} µm)", 4000)
        # Refresh the panel's fields (and the on-canvas selection readout) to the
        # rebuilt route. The route item was replaced, so re-select it first.
        item = self.scene.route_items.get(route_id)
        if item is not None:
            self.scene.clearSelection()
            item.setSelected(True)

    def _on_properties_transform_applied(self, inst_id: int, x: float, y: float, rotation: float, mirror: bool, mag: float) -> None:
        if inst_id not in self.document.instances:
            return
        old_t = self.document.get_transform(inst_id)
        new_t = Transform(x=x, y=y, rotation=rotation % 360.0, mirror=mirror, mag=max(mag, 1e-6))
        self.undo_stack.push(MoveInstanceCommand(self.document, self.scene, inst_id, old_t, new_t))

    def _on_params_applied(self, inst_id: int, new_kwargs: dict) -> None:
        old_kwargs = dict(self.document.instances[inst_id].kwargs)
        command = EditParamsCommand(self.document, self.scene, inst_id, old_kwargs, new_kwargs)
        self.undo_stack.push(command)
        if command.error is not None:
            self.undo_stack.undo()  # pop the no-op command back off the stack
            self.statusBar().showMessage(f"Parameter update failed: {command.error}", 5000)
            return
        self.statusBar().showMessage(f"Updated parameters for instance #{inst_id}", 2000)

    def _on_array_applied(self, inst_id: int, columns: int, rows: int, column_pitch: float, row_pitch: float) -> None:
        if inst_id not in self.document.instances:
            return
        old_array = self.document.instances[inst_id].array
        new_array = ArraySpec(
            columns=max(1, columns),
            rows=max(1, rows),
            column_pitch=column_pitch,
            row_pitch=row_pitch,
        )
        self.undo_stack.push(SetArrayCommand(self.document, self.scene, inst_id, old_array, new_array))
        self.statusBar().showMessage(
            f"Set array {new_array.columns}×{new_array.rows} on instance #{inst_id}", 2000
        )

    def _delete_selected(self) -> None:
        inst_ids = self._selected_instance_ids()
        route_ids = self._selected_route_ids()
        annotation_ids = self._selected_annotation_ids()
        if not inst_ids and not route_ids and not annotation_ids:
            return
        # Routes must be pushed before instances: QUndoStack undoes a
        # macro's children in reverse push order, so this way undo restores
        # instances first and routes second — by the time a route's undo()
        # calls add_route() and looks up its endpoint instances, they're
        # already back. Pushing the other way round made a route's undo()
        # raise KeyError on a not-yet-restored endpoint, aborting the macro
        # partway through (confirmed empirically before this fix).
        self.undo_stack.beginMacro("Delete")
        for route_id in route_ids:
            self.undo_stack.push(DeleteRouteCommand(self.document, self.scene, route_id))
        for inst_id in inst_ids:
            self.undo_stack.push(DeleteInstanceCommand(self.document, self.scene, inst_id))
        for ann_id in annotation_ids:  # notes are independent, so order vs the above doesn't matter
            self.undo_stack.push(DeleteAnnotationCommand(self.document, self.scene, ann_id))
        self.undo_stack.endMacro()
        self.statusBar().showMessage(
            f"Deleted {len(inst_ids)} instance(s), {len(route_ids)} route(s), {len(annotation_ids)} note(s)", 2000
        )

    def _rotate_selected(self) -> None:
        ids = self._selected_instance_ids()
        if not ids:
            return
        self.undo_stack.beginMacro("Rotate")
        for inst_id in ids:
            old_t = self.document.get_transform(inst_id)
            # mag must be carried over explicitly — Transform's mag field
            # defaults to 1.0, so omitting it here would silently reset
            # any applied scale back to 100% on every rotate.
            new_t = Transform(
                x=old_t.x, y=old_t.y, rotation=(old_t.rotation + 90.0) % 360.0, mirror=old_t.mirror, mag=old_t.mag
            )
            self.undo_stack.push(MoveInstanceCommand(self.document, self.scene, inst_id, old_t, new_t))
        self.undo_stack.endMacro()

    def _flip_selected(self, axis: str) -> None:
        ids = self._selected_instance_ids()
        if not ids:
            return
        self.undo_stack.beginMacro("Flip Horizontal" if axis == "h" else "Flip Vertical")
        for inst_id in ids:
            old_t = self.document.get_transform(inst_id)
            new_t = flip_transform(old_t, axis)
            self.undo_stack.push(MoveInstanceCommand(self.document, self.scene, inst_id, old_t, new_t))
        self.undo_stack.endMacro()

    def _reset_selected_transform(self) -> None:
        """Clears rotation/mirror/scale back to defaults — position is left
        untouched. Replaces the old transform-overlay panel's Reset button
        now that rotate/scale are on-canvas drag gestures rather than a
        widget with its own button to put this on."""
        ids = self._selected_instance_ids()
        if not ids:
            return
        self.undo_stack.beginMacro("Reset Transform")
        for inst_id in ids:
            old_t = self.document.get_transform(inst_id)
            new_t = Transform(x=old_t.x, y=old_t.y, rotation=0.0, mirror=False, mag=1.0)
            self.undo_stack.push(MoveInstanceCommand(self.document, self.scene, inst_id, old_t, new_t))
        self.undo_stack.endMacro()

    def _selected_scene_bboxes(self) -> dict[int, QRectF]:
        """Each selected instance's axis-aligned bounding box in absolute
        scene coordinates — normalized explicitly rather than trusting
        QGraphicsItem.mapRectToScene()'s result to already have min<max in
        both axes, after finding empirically that a plain QRectF's
        top()/bottom()/left()/right() just return whatever min/max order
        the rect happened to be constructed with, not a guaranteed
        normalized min/max, unless you call .normalized() yourself."""
        ids = self._selected_instance_ids()
        boxes = {}
        for inst_id in ids:
            item = self.scene.items_by_inst.get(inst_id)
            if item is not None:
                boxes[inst_id] = item.mapRectToScene(item.boundingRect()).normalized()
        return boxes

    def _apply_axis_shifts(self, shifts: dict[int, float], axis: str, macro_name: str) -> None:
        """shifts: {inst_id: delta} to add to that instance's x (axis='x')
        or y (axis='y') — the other axis, rotation, mirror, and mag are
        left untouched. Skips instances whose shift is ~0 so a no-op
        align (already-aligned instance) doesn't push a useless undo
        entry."""
        nonzero = {i: d for i, d in shifts.items() if abs(d) > 1e-9}
        if not nonzero:
            return
        self.undo_stack.beginMacro(macro_name)
        for inst_id, delta in nonzero.items():
            old_t = self.document.get_transform(inst_id)
            new_x = old_t.x + delta if axis == "x" else old_t.x
            new_y = old_t.y + delta if axis == "y" else old_t.y
            new_t = Transform(x=new_x, y=new_y, rotation=old_t.rotation, mirror=old_t.mirror, mag=old_t.mag)
            self.undo_stack.push(MoveInstanceCommand(self.document, self.scene, inst_id, old_t, new_t))
        self.undo_stack.endMacro()

    def _build_align_actions(self) -> None:
        """Stored as self.align_actions/self.distribute_actions (not local
        vars) so the canvas right-click context menu can reuse these exact
        QAction objects, same pattern as rotate_action/mirror_action/etc."""
        align_specs = [
            ("Align Left Edges", "left"),
            ("Align Right Edges", "right"),
            ("Align Top Edges", "top"),
            ("Align Bottom Edges", "bottom"),
            ("Align Horizontal Centers", "center_h"),
            ("Align Vertical Centers", "center_v"),
        ]
        self.align_actions = []
        for label, edge in align_specs:
            action = QAction(label, self)
            action.triggered.connect(lambda checked=False, e=edge: self._align_selected(e))
            self.align_actions.append(action)

        distribute_specs = [("Distribute Horizontally", "x"), ("Distribute Vertically", "y")]
        self.distribute_actions = []
        for label, axis in distribute_specs:
            action = QAction(label, self)
            action.triggered.connect(lambda checked=False, a=axis: self._distribute_selected(a))
            self.distribute_actions.append(action)

    def _align_selected(self, edge: str) -> None:
        """edge: one of 'left', 'right', 'top', 'bottom', 'center_h',
        'center_v'. 'top'/'bottom' refer to the visual screen direction
        (confirmed empirically: larger scene-y renders higher on screen,
        due to the canvas's global Y-flip), not QRectF's own top()/
        bottom() naming, which is the opposite — QRectF.top() is the
        *smaller* y, the visual bottom here."""
        boxes = self._selected_scene_bboxes()
        if len(boxes) < 2:
            return
        if edge == "left":
            target, axis, get_val = min(b.left() for b in boxes.values()), "x", lambda b: b.left()
        elif edge == "right":
            target, axis, get_val = max(b.right() for b in boxes.values()), "x", lambda b: b.right()
        elif edge == "top":
            target, axis, get_val = max(b.bottom() for b in boxes.values()), "y", lambda b: b.bottom()
        elif edge == "bottom":
            target, axis, get_val = min(b.top() for b in boxes.values()), "y", lambda b: b.top()
        elif edge == "center_h":
            axis, get_val = "x", lambda b: b.center().x()
            target = sum(b.center().x() for b in boxes.values()) / len(boxes)
        elif edge == "center_v":
            axis, get_val = "y", lambda b: b.center().y()
            target = sum(b.center().y() for b in boxes.values()) / len(boxes)
        else:
            raise ValueError(f"unknown align edge: {edge!r}")

        shifts = {inst_id: target - get_val(box) for inst_id, box in boxes.items()}
        self._apply_axis_shifts(shifts, axis, f"Align {edge.replace('_', ' ').title()}")

    def _distribute_selected(self, axis: str) -> None:
        """axis: 'x' (horizontal) or 'y' (vertical). Spaces instances'
        centers evenly between the extreme two (by current center
        position along that axis), which stay fixed — the standard
        "distribute centers" behavior in vector/CAD editors. Needs at
        least 3 instances to do anything (with 2, the "extremes" are the
        whole selection and nothing moves)."""
        boxes = self._selected_scene_bboxes()
        if len(boxes) < 3:
            return
        ordered = sorted(boxes.items(), key=lambda kv: kv[1].center().x() if axis == "x" else kv[1].center().y())
        first_center = ordered[0][1].center().x() if axis == "x" else ordered[0][1].center().y()
        last_center = ordered[-1][1].center().x() if axis == "x" else ordered[-1][1].center().y()
        step = (last_center - first_center) / (len(ordered) - 1)

        shifts = {}
        for i, (inst_id, box) in enumerate(ordered):
            current_center = box.center().x() if axis == "x" else box.center().y()
            target_center = first_center + step * i
            shifts[inst_id] = target_center - current_center
        self._apply_axis_shifts(shifts, axis, f"Distribute {'Horizontally' if axis == 'x' else 'Vertically'}")

    def _selection_snapshot(self) -> dict | None:
        """What Copy and Duplicate take from the selection: the selected
        instances, plus each selected route's two end instances (a route can't
        exist without the ports it joins), and every route that is selected or
        runs between two of those instances. Positions are absolute; the clone
        offsets them."""
        inst_ids = list(dict.fromkeys(self._selected_instance_ids()))
        selected_routes = self._selected_route_ids()
        for route_id in selected_routes:
            route = self.document.routes[route_id]
            for end in (route.instance_id_a, route.instance_id_b):
                if end in self.document.instances and end not in inst_ids:
                    inst_ids.append(end)
        if not inst_ids:
            return None
        chosen = set(inst_ids)
        instances = []
        for inst_id in inst_ids:
            inst = self.document.instances[inst_id]
            instances.append(dict(id=inst_id, spec=inst.component_spec, kwargs=dict(inst.kwargs),
                                  transform=self.document.get_transform(inst_id), array=inst.array))
        routes = [
            dict(a=r.instance_id_a, port_a=r.port_name_a, b=r.instance_id_b, port_b=r.port_name_b,
                 cross_section=r.cross_section, goal_length_um=r.goal_length_um,
                 auto_match=r.auto_match, diagonal=r.diagonal, tapers=r.tapers)
            for r in self.document.routes.values()
            if r.instance_id_a in chosen and r.instance_id_b in chosen
        ]
        return dict(instances=instances, routes=routes)

    def _clone_snapshot(self, snapshot: dict, dx: float, dy: float, text: str) -> None:
        """Place a copy of ``snapshot`` shifted by (dx, dy), as one undo step:
        each instance with its parameters, rotation, flip, scale and array, and
        each route between them re-routed between the copies. The copies
        become the selection."""
        from phidler.model.commands import AddRouteCommand, MoveInstanceCommand, SetArrayCommand
        from phidler.model.document import ArraySpec

        new_id, failures, routed = {}, [], 0
        self.undo_stack.beginMacro(text)
        for entry in snapshot["instances"]:
            t = entry["transform"]
            # A failed placement is left inert in the macro rather than undone
            # mid-macro (AddInstanceCommand's .error guard makes it a no-op).
            command = AddInstanceCommand(
                self.document, self.scene, entry["spec"], dict(entry["kwargs"]),
                x=t.x + dx, y=t.y + dy, rotation=t.rotation, mirror=t.mirror,
                text=f"{text} {entry['spec']}",
            )
            self.undo_stack.push(command)
            if command.error is not None:
                failures.append(entry["spec"])
                continue
            copy_id = command.inst_id
            if t.mag != 1.0:
                placed = self.document.get_transform(copy_id)
                scaled = Transform(x=placed.x, y=placed.y, rotation=placed.rotation, mirror=placed.mirror, mag=t.mag)
                self.undo_stack.push(MoveInstanceCommand(self.document, self.scene, copy_id, placed, scaled))
            if entry["array"] != ArraySpec():
                self.undo_stack.push(SetArrayCommand(self.document, self.scene, copy_id, ArraySpec(), entry["array"]))
            new_id[entry["id"]] = copy_id
        new_routes = []
        for r in snapshot["routes"]:
            if r["a"] not in new_id or r["b"] not in new_id:
                continue  # an end failed to place
            before = set(self.document.routes)
            command = AddRouteCommand(
                self.document, self.scene, new_id[r["a"]], r["port_a"], new_id[r["b"]], r["port_b"],
                cross_section=r["cross_section"], goal_length_um=r["goal_length_um"],
                auto_match=r["auto_match"], diagonal=r["diagonal"], text=f"{text} route",
                tapers=r["tapers"],
            )
            self.undo_stack.push(command)
            added = set(self.document.routes) - before
            if added:
                routed += 1
                new_routes.extend(added)
            else:
                failures.append(f"route {r['port_a']}-{r['port_b']}")
        self.undo_stack.endMacro()

        self.scene.clearSelection()
        for copy_id in new_id.values():
            self.scene.items_by_inst[copy_id].setSelected(True)
        for route_id in new_routes:
            item = self.scene.route_items.get(route_id)
            if item is not None:
                item.setSelected(True)
        done = f"{len(new_id)} instance(s)" + (f" and {routed} route(s)" if routed else "")
        if failures:
            self.statusBar().showMessage(f"{text}: {done}; could not copy {', '.join(failures)}", 6000)
        else:
            self.statusBar().showMessage(f"{text}: {done}", 2000)

    def _copy_selected(self) -> None:
        snapshot = self._selection_snapshot()
        if snapshot is None:
            return
        self._clipboard = snapshot
        self._paste_count = 0
        n, r = len(snapshot["instances"]), len(snapshot["routes"])
        self.statusBar().showMessage(f"Copied {n} instance(s)" + (f" and {r} route(s)" if r else ""), 2000)

    def _paste_clipboard(self) -> None:
        """Paste the copied parts and their routes, keeping their layout,
        two grid steps further out each time so repeated pastes don't stack."""
        if not self._clipboard:
            return
        self._paste_count = getattr(self, "_paste_count", 0) + 1
        step = self.view.grid_pitch * 2 * self._paste_count
        self._clone_snapshot(self._clipboard, step, -step, "Paste")

    def _duplicate_selected(self) -> None:
        """Copy the selection in place, nudged two grid steps so it doesn't hide
        the original: parts with their parameters, transform and array, and the
        routes between them (a selected route brings its two end parts). The
        copies become the selection, so Ctrl+D again steps out a row. One undo
        step."""
        snapshot = self._selection_snapshot()
        if snapshot is None:
            return
        offset = self.view.grid_pitch * 2
        self._clone_snapshot(snapshot, offset, -offset, "Duplicate")

    def _select_all(self) -> None:
        for item in self.scene.items_by_inst.values():
            item.setSelected(True)
        for item in self.scene.route_items.values():
            item.setSelected(True)

    def _toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def _build_canvas_context_menu(self, pos: QPoint | None = None) -> QMenu:
        """Split from _show_canvas_context_menu so tests can exercise menu
        construction without calling the blocking QMenu.exec().

        When ``pos`` (a viewport point) lands on 2+ overlapping selectable items,
        the menu leads with a "Select under cursor" submenu listing each one, so
        an item buried under others can be picked by name."""
        menu = QMenu(self)
        if pos is not None:
            self._add_taper_menu_action(menu, pos)
            self._add_select_under_cursor_menu(menu, pos)
        menu.addAction(self.rotate_action)
        menu.addAction(self.flip_h_action)
        menu.addAction(self.flip_v_action)
        menu.addAction(self.reset_transform_action)
        menu.addAction(self.delete_action)
        menu.addSeparator()
        align_menu = menu.addMenu("Align")
        for action in self.align_actions:
            align_menu.addAction(action)
        align_menu.addSeparator()
        for action in self.distribute_actions:
            align_menu.addAction(action)
        menu.addSeparator()
        menu.addAction(self.copy_action)
        menu.addAction(self.paste_action)
        menu.addAction(self.duplicate_action)
        menu.addSeparator()
        menu.addAction(self.select_all_action)
        menu.addAction(self.zoom_fit_action)
        menu.addAction(self.zoom_selection_action)
        return menu

    def add_taper_at_port(self, inst_id: int, port_name: str, width_um: float | None = None,
                          length_um: float | None = None, push=None):
        """Place a ``taper`` component on a port, in the routing cross-section,
        as one undoable step, and return the new instance. Raises ValueError
        when the port cannot take one."""
        kwargs, transform = self.document.taper_placement(
            inst_id, port_name, self.route_cross_section, width_um=width_um, length_um=length_um
        )
        command = AddInstanceCommand(
            self.document, self.scene, "taper", kwargs, x=transform.x, y=transform.y,
            rotation=transform.rotation, mirror=transform.mirror,
        )
        (push or self.undo_stack.push)(command)
        if command.error is not None:
            raise command.error
        return self.document.instances[command.inst_id]

    def _add_taper_menu_action(self, menu: QMenu, pos: QPoint) -> None:
        """Lead the context menu with "Add Taper" when the click is on a port."""
        hit = self.view._nearest_port_for_routing(self.view.mapToScene(pos))
        if hit is None:
            return
        inst_id, port_name = hit
        try:
            kwargs, _transform = self.document.taper_placement(inst_id, port_name, self.route_cross_section)
        except Exception:  # noqa: BLE001 - a port that cannot take a taper just gets no entry
            return
        action = menu.addAction(
            f"Add Taper at #{inst_id}:{port_name}  ({kwargs['width1']:g} → {kwargs['width2']:g} µm)"
        )
        action.setObjectName("add_taper_action")

        def place() -> None:
            try:
                inst = self.add_taper_at_port(inst_id, port_name)
            except Exception as exc:  # noqa: BLE001
                self.statusBar().showMessage(f"Could not add a taper: {exc}", 6000)
                return
            self.statusBar().showMessage(
                f"Added taper #{inst.id} on #{inst_id}:{port_name}. Route from its o2 port; "
                "edit its length and widths in Properties.", 6000,
            )

        action.triggered.connect(place)
        menu.addSeparator()

    def _show_canvas_context_menu(self, pos: QPoint) -> None:
        menu = self._build_canvas_context_menu(pos)
        menu.exec(self.view.viewport().mapToGlobal(pos))

    def _add_select_under_cursor_menu(self, menu: QMenu, pos: QPoint) -> None:
        """Prepend a "Select under cursor" submenu to ``menu`` if 2+ selectable
        items overlap at ``pos``. Each entry selects just that item, so a buried
        component is reachable without cycling (Alt+click) to it."""
        stack = self.view.selectable_items_at(pos)
        if len(stack) < 2:
            return
        # Build the submenu with an explicit parent rather than menu.addMenu(str):
        # the string overload hands the returned QMenu to Python ownership, and
        # shiboken then collects it out from under the still-open menu. Parenting
        # to `menu` keeps C++ owning it for the menu's lifetime.
        submenu = QMenu("Select under cursor", menu)
        for item in stack:
            action = submenu.addAction(self._item_display_label(item))
            action.triggered.connect(lambda _checked=False, it=item: self._select_only(it))
        menu.addMenu(submenu)
        menu.addSeparator()

    def _item_display_label(self, item) -> str:
        """A human label for a scene item in the "Select under cursor" list:
        component name for an instance, cross-section for a route, a snippet for
        a note. The id disambiguates two of the same kind stacked together."""
        doc = self.document
        inst_id = getattr(item, "inst_id", None)
        ann_id = getattr(item, "ann_id", None)
        if inst_id in doc.instances:
            inst = doc.instances[inst_id]
            return f"{inst.component_spec}  (#{inst_id})"
        if inst_id in doc.routes:
            route = doc.routes[inst_id]
            return f"route  ({route.cross_section}, #{inst_id})"
        if ann_id in doc.annotations:
            text = doc.annotations[ann_id].text.strip().splitlines()
            head = (text[0][:24] if text else "").strip()
            return f"note  ({head!r}, #{ann_id})" if head else f"note  (#{ann_id})"
        return "item"

    def _select_only(self, item) -> None:
        """Make ``item`` the sole selection (used by the picker submenu)."""
        self.scene.clearSelection()
        item.setSelected(True)

    def _export_gds(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export GDS", "layout.gds", "GDS files (*.gds)")
        if not path:
            return
        try:
            written = self.document.export_gds(path)
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", f"Could not export to {path}:\n{exc}")
            return
        self.statusBar().showMessage(f"Exported to {written}", 5000)

    def _export_python_script(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Python Script", "layout.py", "Python files (*.py)")
        if not path:
            return
        try:
            export_python_script(self.document, path)
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", f"Could not export to {path}:\n{exc}")
            return
        self.statusBar().showMessage(f"Exported script to {path}", 5000)

    def _show_startup(self) -> None:
        """The launch window: pick a recent project, or start/open another.
        Split from _handle_startup_choice so the routing is testable without the
        modal dialog (same pattern as _new_project / _reset_to_new_project)."""
        from phidler.panels.startup_dialog import StartupDialog
        from phidler.recent_projects import load_recent

        dialog = StartupDialog(load_recent(), parent=self)
        dialog.exec()
        self._handle_startup_choice(dialog.choice)

    def _handle_startup_choice(self, choice: tuple | None) -> None:
        if choice is not None and choice[0] == "recent":
            self._load_project_file(choice[1])
        elif choice is not None and choice[0] == "open":
            self._open_project()
        else:  # ("new",) or the window was closed — fall back to a new project
            self._new_project()

    def _new_project(self) -> None:
        if not self._maybe_save_before_discarding():
            return
        dialog = ProjectSettingsDialog(self.document.project_settings, parent=self)
        if dialog.exec() != QDialog.Accepted:
            return
        self._reset_to_new_project(dialog.result_settings())

    def _reset_to_new_project(self, settings) -> None:
        """Split from _new_project so the actual reset logic is testable
        without the blocking modal dialog (same reasoning as
        _build_canvas_context_menu vs. _show_canvas_context_menu, and
        _apply_custom_components_file vs. _import_custom_components)."""
        inst_ids, route_ids = self.document.clear_all()
        for inst_id in inst_ids:
            self.scene.remove_instance_item(inst_id)
        for route_id in route_ids:
            self.scene.remove_route_item(route_id)
        self.scene.clear_annotation_items()  # clear_all() emptied the notes; drop their items too
        self.scene.clear_reference_item()
        self.scene.clear_drc_violations()
        self.undo_stack.clear()
        self.project_path = None
        self._apply_project_settings(settings)
        self._mark_saved()  # a fresh project starts clean (no unsaved changes)
        self.statusBar().showMessage("New project", 2000)

    def _apply_project_settings(self, settings) -> None:
        old = self.document.project_settings
        width_changed = (old.waveguide_width_um or None, old.cross_section) != (
            settings.waveguide_width_um or None, settings.cross_section
        )
        if width_changed and (old.waveguide_width_um or settings.waveguide_width_um):
            # Everything else first, then the width: set_waveguide_width needs
            # the outgoing width still in place to know what to rebuild from.
            self.document.project_settings = dataclasses.replace(
                settings, waveguide_width_um=old.waveguide_width_um, cross_section=old.cross_section
            )
            self._rebuild_for_waveguide_width(settings.waveguide_width_um, settings.cross_section)
        else:
            self.document.project_settings = settings
        # Read back from the document: the width may have been snapped to the
        # layout grid, or refused and left as it was.
        settings = self.document.project_settings
        self.route_cross_section = settings.cross_section
        self.cross_section_combo.setCurrentText(settings.cross_section)
        self.waveguide_width_spin.blockSignals(True)
        self.waveguide_width_spin.setValue(settings.waveguide_width_um or 0.0)
        self.waveguide_width_spin.blockSignals(False)

    def _rebuild_for_waveguide_width(self, width_um, cross_section: str) -> None:
        """Redraw the layout at a new project waveguide width and say what
        changed — including anything that could not follow."""
        routes_before = list(self.document.routes)
        try:
            inst_ids, route_ids = self.document.set_waveguide_width(width_um, cross_section)
        except ValueError as exc:
            # Refused: the document is back at (or never left) the old width,
            # but a rollback rebuilt the geometry, so the canvas still resyncs.
            inst_ids, route_ids = list(self.document.instances), list(self.document.routes)
            failure = str(exc)
        else:
            failure = None
        for inst_id in inst_ids:
            self.scene.resync_geometry(inst_id)
        for route_id in routes_before:
            self.scene.remove_route_item(route_id)
            if route_id in self.document.routes:
                self.scene.add_route_item(route_id)
        self._on_selection_changed()
        if failure is not None:
            self.statusBar().showMessage(failure, 12000)
            return
        message = (
            f"Waveguide width {self.document.waveguide_width_um():g} µm: "
            f"redrew {len(inst_ids)} component(s) and {len(route_ids)} route(s)."
        )
        dropped = len(routes_before) - len(self.document.routes)
        if dropped:
            message += f" {dropped} route(s) could not be redrawn and were removed."
        kept = sorted(self.document.width_fallback_specs)
        if kept:
            message += " Not at this width (they keep their own): " + ", ".join(kept) + "."
        self.statusBar().showMessage(message, 12000)

    def _on_waveguide_width_edited(self) -> None:
        value = self.waveguide_width_spin.value() or None
        if value == (self.document.project_settings.waveguide_width_um or None):
            return
        self._apply_project_settings(
            dataclasses.replace(self.document.project_settings, waveguide_width_um=value)
        )
        self._mark_dirty()  # settings aren't on the undo stack, so flag it here

    def _edit_project_settings(self) -> None:
        dialog = ProjectSettingsDialog(self.document.project_settings, parent=self)
        if dialog.exec() == QDialog.Accepted:
            self._apply_project_settings(dialog.result_settings())
            self._mark_dirty()  # settings aren't on the undo stack, so flag it here

    def _open_project(self) -> None:
        if not self._maybe_save_before_discarding():
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Project",
            "",
            "Phidler projects (*.phidler *.py);;Phidler project files (*.phidler);;Python scripts (*.py)",
        )
        if not path:
            return
        self._load_project_file(path)

    def _load_project_file(self, path: str) -> None:
        """Split from _open_project so the extension dispatch (.phidler vs
        .py) and the project_path safety behavior below are testable
        without the blocking QFileDialog call — same pattern as every
        other dialog-gated action in this app."""
        try:
            if path.endswith(".py"):
                # Best-effort, additive to .phidler: layer color/visibility
                # overrides and the reference GDS backdrop path have no
                # representation in the generated script and reset to
                # defaults — see import_script.py's module docstring.
                custom_specs = load_python_script(path, self.document, self.scene)
            else:
                custom_specs = load_project(path, self.document, self.scene)
        except Exception as exc:
            QMessageBox.critical(self, "Open failed", f"Could not load {path}:\n{exc}")
            return
        if custom_specs:
            # re-registers this project's custom parts in the palette too —
            # they only existed in the active PDK's registry because the
            # import above just re-ran it for this fresh document
            self._add_specs_to_palette(list(custom_specs.values()))
        self.waveguide_width_spin.blockSignals(True)
        self.waveguide_width_spin.setValue(self.document.project_settings.waveguide_width_um or 0.0)
        self.waveguide_width_spin.blockSignals(False)
        self.undo_stack.clear()
        # Deliberately NOT tracking project_path for a .py open: Save (Ctrl+S)
        # calls save_project(), which writes .phidler JSON — if project_path
        # pointed at the .py file, that would silently overwrite the user's
        # script with JSON content. Leaving it None forces the next Save
        # through Save As, where "project.phidler" is an explicit, visible
        # choice rather than a silent file-format swap.
        self.project_path = None if path.endswith(".py") else path
        add_recent(path)  # surface it in the startup window next time
        self._mark_saved()  # a freshly opened project has no unsaved changes yet
        self.statusBar().showMessage(f"Opened {path}", 3000)

    def _save_project(self) -> bool:
        """Save to the current path (or prompt for one). Returns True on success,
        False if the user cancelled the Save-As dialog or the write failed — so
        callers gating on a save (the on-exit prompt) can abort."""
        if self.project_path is None:
            return self._save_project_as()
        return self._save_project_to(self.project_path)

    def _save_project_as(self) -> bool:
        path, _ = QFileDialog.getSaveFileName(self, "Save Project As", "project.phidler", "Phidler projects (*.phidler)")
        if not path:
            return False
        return self._save_project_to(path)

    def _save_project_to(self, path: str) -> bool:
        # Pull the FDTD window's live settings into the document first, so an
        # open-but-unsaved simulation set-up is captured in this save.
        if self._fdtd_window is not None:
            self._fdtd_window.sync_config_to_document()
        try:
            save_project(self.document, path)
        except Exception as exc:
            QMessageBox.critical(self, "Save failed", f"Could not save to {path}:\n{exc}")
            return False
        self.project_path = path
        add_recent(path)
        self._mark_saved()  # this is now the clean baseline; clears the modified marker
        self.statusBar().showMessage(f"Saved {path}", 3000)
        return True

    def _import_reference_gds(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import Reference GDS", "", "GDS files (*.gds)")
        if not path:
            return
        try:
            self.document.import_reference(path)
        except Exception as exc:
            QMessageBox.critical(self, "Import failed", f"Could not import {path}:\n{exc}")
            return
        self.scene.show_reference()
        self._mark_dirty()  # the reference path is saved with the project
        self.statusBar().showMessage(f"Imported reference {path}", 3000)

    def _clear_reference_gds(self) -> None:
        self.document.clear_reference()
        self.scene.clear_reference_item()
        self._mark_dirty()

    def _add_specs_to_palette(self, specs: list) -> None:
        """Add components to the catalog and the palette, each under its own
        category (custom Python parts, component files, library folders).
        A spec already listed under the same name replaces the old entry."""
        by_cat: dict[str, list] = {}
        for spec in specs:
            old = self.catalog_by_name.get(spec.name)
            if old is not None and old.category == spec.category:
                self.catalog[spec.category] = [s for s in self.catalog.get(spec.category, [])
                                               if s.name != spec.name]
                self.palette.remove_component(spec.category, spec.name)
            self.catalog_by_name[spec.name] = spec
            self.catalog.setdefault(spec.category, []).append(spec)
            by_cat.setdefault(spec.category, []).append(spec)
        self.palette.add_components(by_cat)

    # -- component files ---------------------------------------------------

    def _import_component_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import Component", "", "Component files (*.pcomp.json);;All files (*)")
        if path:
            self._apply_component_file(path)

    def _apply_component_file(self, path: str, trust: bool | None = None) -> None:
        """Load a component file into the palette (testable without the
        dialog). A file carrying generator source asks whether to trust it
        unless ``trust`` is given."""
        from phidler import component_files as cf

        try:
            asked_key = None
            if trust is None and cf.needs_trust(path) and not cf.is_trusted(cf.file_key(path)):
                asked_key = cf.file_key(path)
                answer = QMessageBox.question(
                    self, "Run the component's generator?",
                    f"{path} carries Python code that rebuilds the part with other parameters. "
                    "Only allow it if you trust where the file came from.\n\nWithout it the "
                    "part still places and simulates with its fixed geometry and model.",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
                trust = answer == QMessageBox.Yes
            loaded = cf.load_component_file(path, trust=bool(trust))
            if trust and asked_key not in (None, loaded.component_file.key):
                # Not the content the question was about.
                loaded.component_file.trust = False
                raise ValueError("the file changed while the question was open; import it again")
            if trust and cf.needs_trust(path):
                cf.remember_trust(loaded.component_file.key)
        except Exception as exc:
            QMessageBox.critical(self, "Import failed", f"Could not load the component file {path}:\n{exc}")
            return
        self._add_specs_to_palette([loaded.spec])
        self.document.record_custom_component_path(path)
        self._mark_dirty()
        self.statusBar().showMessage(f"Imported component {loaded.component_file.name} from {path}", 8000)

    def _load_component_libraries(self) -> None:
        """Scan the configured library folders into the palette."""
        from phidler import component_files as cf
        from phidler.component_libraries import library_dirs

        if not cf.AVAILABLE:
            return
        specs, failed = [], []
        for folder in library_dirs():
            loaded, bad = cf.scan_library(folder)
            specs += [x.spec for x in loaded]
            failed += bad
        if specs:
            self._add_specs_to_palette(specs)
        if failed:
            self.statusBar().showMessage("Some library components failed to load: " + "; ".join(failed), 10000)

    def _edit_component_libraries(self) -> None:
        from phidler.component_libraries import LibrariesDialog

        dlg = LibrariesDialog(self)
        if dlg.exec():
            self._load_component_libraries()

    def _export_selection_as_component(self) -> None:
        from phidler.component_libraries import ExportComponentDialog

        ids = self._selected_instance_ids()
        if not ids:
            QMessageBox.information(self, "Export as Component", "Select the instance(s) to export first.")
            return
        dlg = ExportComponentDialog(self, self.document, ids)
        dlg.exec()

    def _import_custom_components(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import Custom Components", "", "Python files (*.py)")
        if not path:
            return
        self._apply_custom_components_file(path)

    def _apply_custom_components_file(self, path: str) -> None:
        """Split from _import_custom_components so the load+merge logic is
        testable without the blocking QFileDialog call (the same reasoning
        as _build_canvas_context_menu vs. _show_canvas_context_menu)."""
        try:
            result = load_custom_components(path)
        except Exception as exc:
            QMessageBox.critical(self, "Import failed", f"Could not load components from {path}:\n{exc}")
            return
        if not result.specs:
            QMessageBox.warning(
                self,
                "No components found",
                f"{path} didn't contain any usable component factories "
                "(a callable with no required arguments that returns a gf.Component).",
            )
            return
        self._add_specs_to_palette(list(result.specs.values()))
        self.document.record_custom_component_path(path)
        self._mark_dirty()  # the custom-component path is recorded in the project
        message = f"Imported {len(result.specs)} custom component(s) from {path}"
        if result.skipped:
            message += f" — skipped: {', '.join(result.skipped)}"
        self.statusBar().showMessage(message, 8000)

    def _on_instances_moved(self, inst_ids: list[int]) -> None:
        self.statusBar().showMessage(f"Moved instance(s): {inst_ids}", 2000)
