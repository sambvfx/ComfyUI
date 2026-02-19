"""Convert rich LiteGraph workflow JSON to ComfyUI API prompt format.

The ComfyUI /prompt endpoint expects the "API format" - a flat dict of
{node_id: {class_type, inputs}}.  The frontend's richer LiteGraph format
(with nodes array, links array, widgets_values, visual metadata) must
normally be converted by the JavaScript graphToPrompt() before submission.

This module provides server-side detection and conversion so that saved
.json workflows can be POSTed directly.

Known limitation: The JS graphToPrompt() can execute custom serializeValue()
and virtual node applyToGraph() callbacks.  This Python converter handles
standard nodes and common virtual nodes (Reroute, Note) but cannot run
arbitrary JS.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# Widget types that correspond to on-node widgets (not link-only slots).
_WIDGET_TYPE_STRINGS = frozenset({"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"})

# Virtual node types that are handled by the frontend and never executed.
_VIRTUAL_NODE_TYPES = frozenset({"Reroute", "Note"})

# Node mode constants from LiteGraph.
_MODE_NEVER = 2   # muted
_MODE_BYPASS = 4


def is_rich_workflow(data: dict) -> bool:
    """Return True if *data* looks like a LiteGraph rich workflow.

    The signature is having both ``"nodes"`` (list) and ``"links"`` (list)
    top-level keys.
    """
    return (
        isinstance(data.get("nodes"), list)
        and isinstance(data.get("links"), list)
    )


def is_widget_type(input_type) -> bool:
    """Return True if *input_type* represents an on-node widget.

    Widget types are INT, FLOAT, STRING, BOOLEAN, COMBO, or an old-style
    combo expressed as a plain ``list`` of choices.  Everything else (MODEL,
    CLIP, IMAGE, …) is a link-only slot.
    """
    if isinstance(input_type, list):
        return True
    if isinstance(input_type, str):
        return input_type in _WIDGET_TYPE_STRINGS
    return False


class WorkflowConversionError(Exception):
    """Raised when one or more nodes fail to convert."""

    def __init__(self, errors: list[dict]):
        self.errors = errors
        messages = [f"Node {e['node_id']} ({e['class_type']}): {e['message']}" for e in errors]
        super().__init__("Workflow conversion failed:\n" + "\n".join(messages))


class WorkflowConverter:
    """Converts a rich LiteGraph workflow dict to ComfyUI API prompt format."""

    def __init__(self, workflow: dict):
        self.workflow = workflow
        self.nodes_by_id: dict[int, dict] = {}
        self.links_by_id: dict[int, list] = {}

        for node in workflow.get("nodes", []):
            self.nodes_by_id[node["id"]] = node

        for link in workflow.get("links", []):
            # link: [link_id, src_node, src_slot, dst_node, dst_slot, type_str]
            self.links_by_id[link[0]] = link

    def convert(self) -> dict:
        """Return the API-format prompt dict."""
        output: dict[str, dict] = {}
        errors: list[dict] = []

        for node in self.workflow.get("nodes", []):
            node_id = node["id"]
            node_type = node.get("type", "")
            mode = node.get("mode", 0)

            # Skip muted / bypassed nodes.
            if mode in (_MODE_NEVER, _MODE_BYPASS):
                continue

            # Skip virtual node types.
            if node_type in _VIRTUAL_NODE_TYPES:
                continue

            # Look up the node class.
            import nodes
            class_def = nodes.NODE_CLASS_MAPPINGS.get(node_type)
            if class_def is None:
                errors.append({
                    "node_id": str(node_id),
                    "class_type": node_type,
                    "message": f"Unknown node type: {node_type}",
                })
                continue

            try:
                inputs = self._convert_node_inputs(node, class_def)
            except Exception as exc:
                errors.append({
                    "node_id": str(node_id),
                    "class_type": node_type,
                    "message": str(exc),
                })
                continue

            entry: dict = {
                "class_type": node_type,
                "inputs": inputs,
            }
            title = node.get("title") or node.get("properties", {}).get("Node name for S&R", node_type)
            entry["_meta"] = {"title": title}

            output[str(node_id)] = entry

        # Final pass: remove broken links (references to nodes not in output).
        valid_ids = set(output.keys())
        for node_id, entry in output.items():
            inputs = entry["inputs"]
            for key, value in list(inputs.items()):
                if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int):
                    if value[0] not in valid_ids:
                        del inputs[key]

        if errors:
            raise WorkflowConversionError(errors)

        return output

    def _convert_node_inputs(self, node: dict, class_def) -> dict:
        """Build the ``inputs`` dict for a single node."""
        input_defs = class_def.INPUT_TYPES()
        required = input_defs.get("required", {})
        optional = input_defs.get("optional", {})

        # Build map of connected inputs from the node's input slots.
        connected_inputs: dict[str, int] = {}
        for inp in node.get("inputs", []):
            if inp.get("link") is not None:
                connected_inputs[inp["name"]] = inp["link"]

        widgets_values = node.get("widgets_values", [])
        widget_idx = 0
        result: dict = {}

        # Walk required then optional in dict insertion order.
        for input_name, input_spec in list(required.items()) + list(optional.items()):
            input_type = input_spec[0]
            input_opts = input_spec[1] if len(input_spec) > 1 else {}
            force_input = input_opts.get("forceInput", False)

            if is_widget_type(input_type) and not force_input:
                # Widget-type input.
                if input_name in connected_inputs:
                    resolved = self._resolve_link(connected_inputs[input_name])
                    if resolved is not None:
                        result[input_name] = resolved
                else:
                    if widget_idx < len(widgets_values):
                        value = widgets_values[widget_idx]
                        result[input_name] = value
                # Always advance past the widget value.
                widget_idx += 1
                # control_after_generate stores an extra value (the control mode).
                if input_opts.get("control_after_generate"):
                    widget_idx += 1
            else:
                # Link-type input (or forceInput).
                if input_name in connected_inputs:
                    resolved = self._resolve_link(connected_inputs[input_name])
                    if resolved is not None:
                        result[input_name] = resolved
                # Unconnected optional link → skip.

        return result

    def _resolve_link(self, link_id: int, _seen: set | None = None) -> list | None:
        """Resolve a link ID to ``[str_node_id, output_slot]``.

        Follows Reroute chains.  Returns None if the source is muted/bypassed
        or the link is broken.
        """
        if _seen is None:
            _seen = set()
        if link_id in _seen:
            return None  # cycle
        _seen.add(link_id)

        link = self.links_by_id.get(link_id)
        if link is None:
            return None

        src_node_id = link[1]
        src_slot = link[2]

        src_node = self.nodes_by_id.get(src_node_id)
        if src_node is None:
            return None

        # Skip muted / bypassed source nodes.
        if src_node.get("mode", 0) in (_MODE_NEVER, _MODE_BYPASS):
            return None

        # Follow Reroute chains.
        if src_node.get("type") == "Reroute":
            reroute_inputs = src_node.get("inputs", [])
            if reroute_inputs and reroute_inputs[0].get("link") is not None:
                return self._resolve_link(reroute_inputs[0]["link"], _seen)
            return None

        return [str(src_node_id), src_slot]


def convert_rich_workflow_to_prompt(data: dict) -> dict:
    """Convert a rich LiteGraph workflow to a /prompt request body.

    Returns a dict with ``prompt`` and ``extra_data`` keys suitable for
    the existing ``post_prompt`` handler.
    """
    converter = WorkflowConverter(data)
    prompt = converter.convert()
    return {
        "prompt": prompt,
        "extra_data": {
            "extra_pnginfo": {
                "workflow": data,
            },
        },
    }
