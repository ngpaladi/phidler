"""File → MCP Server…: start the app's MCP server and show an outside client
(Claude Code, Claude Desktop, …) how to connect to it."""

from __future__ import annotations

from typing import Callable

from PySide6.QtGui import QFontDatabase, QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)


class McpServerDialog(QDialog):
    """Controls for the in-app MCP server.

    The window owns the server; this dialog only asks it to act:
    ``get_server()`` returns the running server or None, ``start()`` starts
    it (returning it, or raising with the reason), ``stop()`` stops it and
    ``new_token()`` replaces the token (restarting a running server)."""

    def __init__(
        self,
        *,
        unavailable_reason: str | None,
        get_server: Callable[[], object | None],
        start: Callable[[], object],
        stop: Callable[[], None],
        new_token: Callable[[], None],
        autostart: bool,
        set_autostart: Callable[[bool], None],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("MCP Server")
        self.setMinimumWidth(620)
        self._get_server, self._start, self._stop, self._new_token = get_server, start, stop, new_token

        layout = QVBoxLayout(self)
        intro = QLabel(
            "An MCP client connected to this server edits the layout open in this window. "
            "Its changes appear on the canvas and in the Console as it makes them, and each "
            "of its steps is one undo."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        mono = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        layout.addWidget(QLabel("Register it with Claude Code:"))
        self.command_edit = QPlainTextEdit()
        self.command_edit.setReadOnly(True)
        self.command_edit.setFont(mono)
        self.command_edit.setFixedHeight(64)
        layout.addWidget(self.command_edit)
        layout.addWidget(QLabel("Or, for a client that takes a JSON configuration:"))
        self.config_edit = QPlainTextEdit()
        self.config_edit.setReadOnly(True)
        self.config_edit.setFont(mono)
        self.config_edit.setFixedHeight(170)
        layout.addWidget(self.config_edit)

        note = QLabel(
            "The server accepts connections from this computer only, and only with the token "
            "above. Anyone holding the token can run code in this app, so treat it like a password."
        )
        note.setWordWrap(True)
        layout.addWidget(note)

        self.autostart_check = QCheckBox("Start the server when Phidler starts")
        self.autostart_check.setChecked(autostart)
        self.autostart_check.toggled.connect(set_autostart)
        layout.addWidget(self.autostart_check)

        row = QHBoxLayout()
        self.toggle_button = QPushButton()
        self.toggle_button.clicked.connect(self._toggle)
        row.addWidget(self.toggle_button)
        self.copy_command_button = QPushButton("Copy Command")
        self.copy_command_button.clicked.connect(
            lambda: QGuiApplication.clipboard().setText(self.command_edit.toPlainText())
        )
        row.addWidget(self.copy_command_button)
        self.copy_config_button = QPushButton("Copy JSON")
        self.copy_config_button.clicked.connect(
            lambda: QGuiApplication.clipboard().setText(self.config_edit.toPlainText())
        )
        row.addWidget(self.copy_config_button)
        self.token_button = QPushButton("New Token")
        self.token_button.setToolTip(
            "Replace the token. Clients set up with the old one stop working until given the new one."
        )
        self.token_button.clicked.connect(self._replace_token)
        row.addWidget(self.token_button)
        row.addStretch(1)
        layout.addLayout(row)

        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._unavailable = unavailable_reason
        self._error: str | None = None
        self.refresh()

    def refresh(self) -> None:
        server = self._get_server()
        usable = self._unavailable is None
        for widget in (self.toggle_button, self.token_button, self.autostart_check):
            widget.setEnabled(usable)
        for widget in (self.copy_command_button, self.copy_config_button):
            widget.setEnabled(server is not None)
        self.toggle_button.setText("Stop Server" if server is not None else "Start Server")
        if not usable:
            self.status_label.setText(self._unavailable)
        elif self._error:
            self.status_label.setText(f"<b>Could not start:</b> {self._error}")
        elif server is None:
            self.status_label.setText("<b>Stopped.</b> Start the server to see how to connect.")
        else:
            self.status_label.setText(f"<b>Running</b> at {server.url}")
        self.command_edit.setPlainText(server.claude_command() if server is not None else "")
        self.config_edit.setPlainText(server.external_config_json() if server is not None else "")

    def _toggle(self) -> None:
        self._error = None
        if self._get_server() is not None:
            self._stop()
        else:
            try:
                self._start()
            except Exception as exc:  # noqa: BLE001 - shown in the dialog
                self._error = str(exc)
        self.refresh()

    def _replace_token(self) -> None:
        self._error = None
        try:
            self._new_token()
        except Exception as exc:  # noqa: BLE001
            self._error = str(exc)
        self.refresh()
