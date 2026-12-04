from __future__ import annotations

from typing import Any

from PySide6.QtGui import QUndoCommand

from .annotation import Annotation, CalloutShape
from .document import LayoutDocument, Transform
from .placed_instance import ArraySpec


class AddInstanceCommand(QUndoCommand):
    def __init__(
        self,
        document: LayoutDocument,
        scene,
        component_spec: str,
        kwargs: dict[str, Any],
        x: float = 0.0,
        y: float = 0.0,
        rotation: float = 0.0,
        mirror: bool = False,
        text: str | None = None,
    ) -> None:
        super().__init__(text or f"Place {component_spec}")
        self.document = document
        self.scene = scene
        self.component_spec = component_spec
        self.kwargs = kwargs
        self.x, self.y, self.rotation, self.mirror = x, y, rotation, mirror
        self.inst_id: int | None = None
        self._removed_inst = None
        self.error: Exception | None = None

    def redo(self) -> None:
        # Same QUndoStack.push()-inserts-even-when-redo-raises hazard as
        # AddRouteCommand/EditParamsCommand. Built-in catalog components are
        # exhaustively verified placeable (tests/test_scale.py), but
        # user-supplied custom components are not — a broken one must leave
        # inst_id as None rather than letting the exception escape, or a
        # later undo() would call remove_instance(None).
        self.error = None
        try:
            if self._removed_inst is None:
                inst = self.document.add_instance(
                    self.component_spec, self.kwargs, self.x, self.y, self.rotation, self.mirror
                )
                self.inst_id = inst.id
            else:
                self.document.restore_instance(
                    self._removed_inst, Transform(self.x, self.y, self.rotation, self.mirror)
                )
        except Exception as exc:
            self.error = exc
            return
        self.scene.add_instance_item(self.inst_id)

    def undo(self) -> None:
        if self.inst_id is None:
            return
        self._removed_inst = self.document.remove_instance(self.inst_id)
        self.scene.remove_instance_item(self.inst_id)


class DeleteInstanceCommand(QUndoCommand):
    def __init__(self, document: LayoutDocument, scene, inst_id: int, text: str | None = None) -> None:
        super().__init__(text or "Delete instance")
        self.document = document
        self.scene = scene
        self.inst_id = inst_id
        self._removed_inst = None
        self._transform: Transform | None = None

    def redo(self) -> None:
        self._transform = self.document.get_transform(self.inst_id)
        self._removed_inst = self.document.remove_instance(self.inst_id)
        self.scene.remove_instance_item(self.inst_id)

    def undo(self) -> None:
        self.document.restore_instance(self._removed_inst, self._transform)
        self.scene.add_instance_item(self.inst_id)


class MoveInstanceCommand(QUndoCommand):
    """Wraps an already-applied position/rotation/mirror change (Qt's
    built-in drag already moved the item visually) in an undo command so
    the change participates in the undo stack."""

    def __init__(
        self,
        document: LayoutDocument,
        scene,
        inst_id: int,
        old_transform: Transform,
        new_transform: Transform,
        text: str | None = None,
    ) -> None:
        super().__init__(text or "Move")
        self.document = document
        self.scene = scene
        self.inst_id = inst_id
        self.old_transform = old_transform
        self.new_transform = new_transform

    def redo(self) -> None:
        self._apply(self.new_transform)

    def undo(self) -> None:
        self._apply(self.old_transform)

    def _apply(self, transform: Transform) -> None:
        self.document.set_transform(self.inst_id, transform)
        item = self.scene.items_by_inst.get(self.inst_id)
        if item is not None:
            item.apply_transform(transform.x, transform.y, transform.rotation, transform.mirror, transform.mag)
            item.rotation_deg = transform.rotation
            item.mirror = transform.mirror
            item.mag = transform.mag

        # Re-route any tracks attached to this instance so they follow it to its
        # new position (covers drag, rotate, flip, and their undo/redo, which all
        # go through this command).
        for route_id in self.document.routes_for_instance(self.inst_id):
            self.scene.remove_route_item(route_id)
            if self.document.rebuild_route(route_id) is not None:
                self.scene.add_route_item(route_id)


class EditParamsCommand(QUndoCommand):
    def __init__(
        self,
        document: LayoutDocument,
        scene,
        inst_id: int,
        old_kwargs: dict[str, Any],
        new_kwargs: dict[str, Any],
        text: str | None = None,
    ) -> None:
        super().__init__(text or "Edit parameters")
        self.document = document
        self.scene = scene
        self.inst_id = inst_id
        self.old_kwargs = old_kwargs
        self.new_kwargs = new_kwargs
        self.error: Exception | None = None

    def redo(self) -> None:
        self._apply(self.new_kwargs)

    def undo(self) -> None:
        self._apply(self.old_kwargs)

    def _apply(self, kwargs: dict[str, Any]) -> None:
        # Same QUndoStack.push()-inserts-even-when-redo-raises hazard as
        # AddRouteCommand: update_instance_params builds the new cell before
        # touching the old ref, so a bad kwarg (e.g. an invalid cross_section
        # name) leaves the instance untouched rather than half-deleted — but
        # the exception must still be swallowed here, not left to escape and
        # poison the undo stack.
        self.error = None
        try:
            self.document.update_instance_params(self.inst_id, kwargs)
        except Exception as exc:
            self.error = exc
            return
        self.scene.resync_geometry(self.inst_id)


class SetArrayCommand(QUndoCommand):
    """Turn an instance into (or out of) a rectangular array. resync_geometry
    re-pulls the now-tiled polygons, so the canvas updates the same way a
    parameter edit does."""

    def __init__(
        self,
        document: LayoutDocument,
        scene,
        inst_id: int,
        old_array: ArraySpec,
        new_array: ArraySpec,
        text: str | None = None,
    ) -> None:
        super().__init__(text or "Edit array")
        self.document = document
        self.scene = scene
        self.inst_id = inst_id
        self.old_array = old_array
        self.new_array = new_array

    def redo(self) -> None:
        self._apply(self.new_array)

    def undo(self) -> None:
        self._apply(self.old_array)

    def _apply(self, array: ArraySpec) -> None:
        self.document.set_array(self.inst_id, array)
        self.scene.resync_geometry(self.inst_id)


class AddRouteCommand(QUndoCommand):
    """Routing is deterministic given the same ports/cross_section, so redo
    after an undo just re-runs add_route rather than trying to restore the
    deleted klayout refs (route_single creates them internally; there's no
    standalone cell object to keep around the way there is for instances)."""

    def __init__(
        self,
        document: LayoutDocument,
        scene,
        inst_a_id: int,
        port_a: str,
        inst_b_id: int,
        port_b: str,
        cross_section: str = "strip",
        goal_length_um: float | None = None,
        auto_match: bool = False,
        diagonal: bool = False,
        text: str | None = None,
        tapers: bool = False,
    ) -> None:
        super().__init__(text or "Add route")
        self.tapers = tapers
        self.document = document
        self.scene = scene
        self.inst_a_id = inst_a_id
        self.port_a = port_a
        self.inst_b_id = inst_b_id
        self.port_b = port_b
        self.cross_section = cross_section
        self.goal_length_um = goal_length_um
        self.auto_match = auto_match
        self.diagonal = diagonal
        self._meander_amplitude_um: float | None = None  # captured so redo rebuilds the same geometry
        self.route_id: int | None = None
        self.error: Exception | None = None

    def redo(self) -> None:
        # QUndoStack.push() still inserts a command onto the stack even if
        # redo() raises, so a routing failure (e.g. incompatible ports) must
        # be swallowed here and left as a no-op rather than propagating —
        # otherwise a later undo() would try to remove a route that was
        # never actually created.
        self.error = None
        try:
            route = self.document.add_route(
                self.inst_a_id,
                self.port_a,
                self.inst_b_id,
                self.port_b,
                self.cross_section,
                route_id=self.route_id,
                goal_length_um=self.goal_length_um,
                auto_match=self.auto_match,
                meander_amplitude_um=self._meander_amplitude_um,
                diagonal=self.diagonal,
                tapers=self.tapers,
            )
        except Exception as exc:  # surfaced to the caller via .error, not re-raised (see note above)
            self.error = exc
            return
        self.route_id = route.id
        self._meander_amplitude_um = route.meander_amplitude_um  # reuse on the next redo for determinism
        self.scene.add_route_item(self.route_id)

    def undo(self) -> None:
        if self.route_id is None:
            return
        self.document.remove_route(self.route_id)
        self.scene.remove_route_item(self.route_id)


class SetRouteLengthCommand(QUndoCommand):
    """Change a placed route's length goal (and re-run its meander) as one
    undoable step. redo/undo both re-route via document.set_route_goal, so the
    geometry is regenerated for whichever goal is active — the same
    determinism argument as AddRouteCommand's redo."""

    def __init__(
        self,
        document: LayoutDocument,
        scene,
        route_id: int,
        old_goal_um: float | None,
        old_auto: bool,
        new_goal_um: float | None,
        new_auto: bool,
        text: str | None = None,
    ) -> None:
        super().__init__(text or "Change route length")
        self.document = document
        self.scene = scene
        self.route_id = route_id
        self.old_goal_um = old_goal_um
        self.old_auto = old_auto
        self.new_goal_um = new_goal_um
        self.new_auto = new_auto
        self.error: Exception | None = None

    def redo(self) -> None:
        self._apply(self.new_goal_um, self.new_auto)

    def undo(self) -> None:
        self._apply(self.old_goal_um, self.old_auto)

    def _apply(self, goal_um: float | None, auto: bool) -> None:
        # Same swallow-and-report contract as AddRouteCommand: QUndoStack.push()
        # keeps the command even if redo() raises, so a re-route failure must not
        # propagate (a later undo would then re-route with the old goal, which is
        # fine, but the exception mid-push corrupts the stack).
        self.error = None
        self.scene.remove_route_item(self.route_id)
        try:
            result = self.document.set_route_goal(self.route_id, goal_um, auto)
        except Exception as exc:  # surfaced via .error, not re-raised
            self.error = exc
            return
        if result is not None:
            self.scene.add_route_item(self.route_id)


class DeleteRouteCommand(QUndoCommand):
    def __init__(self, document: LayoutDocument, scene, route_id: int, text: str | None = None) -> None:
        super().__init__(text or "Delete route")
        self.document = document
        self.scene = scene
        self.route_id = route_id
        self._saved: tuple[int, str, int, str, str] | None = None
        self._recipe: dict[str, Any] = {}
        self.error: Exception | None = None

    def redo(self) -> None:
        route = self.document.routes[self.route_id]
        self._saved = (
            route.instance_id_a,
            route.port_name_a,
            route.instance_id_b,
            route.port_name_b,
            route.cross_section,
        )
        # The rest of how it was drawn, so undo brings back the same route
        # rather than a plain one between the same ports.
        self._recipe = dict(
            goal_length_um=route.goal_length_um,
            auto_match=route.auto_match,
            meander_amplitude_um=route.meander_amplitude_um,
            diagonal=route.diagonal,
            tapers=route.tapers,
        )
        self.document.remove_route(self.route_id)
        self.scene.remove_route_item(self.route_id)

    def undo(self) -> None:
        # If this route's endpoint instance was independently deleted in
        # the meantime (no cascade-delete — see add_route's docstring),
        # restoring it is impossible: leave it removed rather than letting
        # add_route's KeyError/ValueError escape mid-undo and abort
        # whatever macro this is part of.
        self.error = None
        inst_a_id, port_a, inst_b_id, port_b, cross_section = self._saved
        try:
            self.document.add_route(
                inst_a_id, port_a, inst_b_id, port_b, cross_section, route_id=self.route_id, **self._recipe
            )
        except Exception as exc:
            self.error = exc
            return
        self.scene.add_route_item(self.route_id)


# -- annotations (notes + callout drawings) --------------------------------
#
# These are pure-data (no live gdsfactory/klayout objects), so — unlike
# AddInstanceCommand/AddRouteCommand — creation can't fail and there's no
# .error dance: redo/undo just mutate document.annotations and re-sync the
# matching scene item. Each command re-syncs via scene.refresh_annotation_item
# (rebuilds the item's text + geometry) or add/remove_annotation_item.


class AddAnnotationCommand(QUndoCommand):
    def __init__(self, document: LayoutDocument, scene, text: str, x: float, y: float, color: str | None = None,
                 label: str | None = None) -> None:
        super().__init__(label or "Add note")
        self.document = document
        self.scene = scene
        self.text = text
        self.x = x
        self.y = y
        self.color = color
        self.ann_id: int | None = None

    def redo(self) -> None:
        kwargs = {} if self.color is None else {"color": self.color}
        ann = self.document.add_annotation(self.text, self.x, self.y, ann_id=self.ann_id, **kwargs)
        self.ann_id = ann.id  # reuse the same id on any later redo (matches add_route)
        self.scene.add_annotation_item(self.ann_id)

    def undo(self) -> None:
        if self.ann_id is None:
            return
        self.document.remove_annotation(self.ann_id)
        self.scene.remove_annotation_item(self.ann_id)


class DeleteAnnotationCommand(QUndoCommand):
    def __init__(self, document: LayoutDocument, scene, ann_id: int, label: str | None = None) -> None:
        super().__init__(label or "Delete note")
        self.document = document
        self.scene = scene
        self.ann_id = ann_id
        self._removed: Annotation | None = None

    def redo(self) -> None:
        self._removed = self.document.remove_annotation(self.ann_id)
        self.scene.remove_annotation_item(self.ann_id)

    def undo(self) -> None:
        # Restore the same object, so its shapes/color/id all come back intact.
        self.document.restore_annotation(self._removed)
        self.scene.add_annotation_item(self.ann_id)


class MoveAnnotationCommand(QUndoCommand):
    """Wraps an already-applied note move (the item was dragged visually) so it
    joins the undo stack — same shape as MoveInstanceCommand."""

    def __init__(self, document: LayoutDocument, scene, ann_id: int,
                 old_x: float, old_y: float, new_x: float, new_y: float, label: str | None = None) -> None:
        super().__init__(label or "Move note")
        self.document = document
        self.scene = scene
        self.ann_id = ann_id
        self.old_x, self.old_y = old_x, old_y
        self.new_x, self.new_y = new_x, new_y

    def redo(self) -> None:
        self._apply(self.new_x, self.new_y)

    def undo(self) -> None:
        self._apply(self.old_x, self.old_y)

    def _apply(self, x: float, y: float) -> None:
        self.document.set_annotation_position(self.ann_id, x, y)
        self.scene.refresh_annotation_item(self.ann_id)


class EditAnnotationTextCommand(QUndoCommand):
    def __init__(self, document: LayoutDocument, scene, ann_id: int, old_text: str, new_text: str,
                 label: str | None = None) -> None:
        super().__init__(label or "Edit note text")
        self.document = document
        self.scene = scene
        self.ann_id = ann_id
        self.old_text = old_text
        self.new_text = new_text

    def redo(self) -> None:
        self._apply(self.new_text)

    def undo(self) -> None:
        self._apply(self.old_text)

    def _apply(self, text: str) -> None:
        self.document.set_annotation_text(self.ann_id, text)
        self.scene.refresh_annotation_item(self.ann_id)


class AddCalloutCommand(QUndoCommand):
    """Attach one callout drawing (rect/arrow) to an existing note. The shape's
    points are already relative to the note's pin (see model/annotation.py)."""

    def __init__(self, document: LayoutDocument, scene, ann_id: int, shape: CalloutShape,
                 label: str | None = None) -> None:
        super().__init__(label or f"Add {shape.kind} callout")
        self.document = document
        self.scene = scene
        self.ann_id = ann_id
        self.shape = shape

    def redo(self) -> None:
        self.document.add_annotation_shape(self.ann_id, self.shape)
        self.scene.refresh_annotation_item(self.ann_id)

    def undo(self) -> None:
        self.document.remove_annotation_shape(self.ann_id, self.shape)
        self.scene.refresh_annotation_item(self.ann_id)
