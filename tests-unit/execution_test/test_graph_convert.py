import pytest
from unittest.mock import patch, MagicMock


# ---------------------------------------------------------------------------
# Fake node classes for testing
# ---------------------------------------------------------------------------

class FakeEmptyLatentImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "width": ("INT", {"default": 512}),
                "height": ("INT", {"default": 512}),
                "batch_size": ("INT", {"default": 1}),
            }
        }


class FakeCheckpointLoaderSimple:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "ckpt_name": (["model_a.safetensors", "model_b.safetensors"],),
            }
        }


class FakeCLIPTextEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"multiline": True}),
                "clip": ("CLIP",),
            }
        }


class FakeKSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "seed": ("INT", {"default": 0, "control_after_generate": True}),
                "steps": ("INT", {"default": 20}),
                "cfg": ("FLOAT", {"default": 8.0}),
                "sampler_name": (["euler", "euler_ancestral", "dpmpp_2m"],),
                "scheduler": (["normal", "karras"],),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "latent_image": ("LATENT",),
                "denoise": ("FLOAT", {"default": 1.0}),
            }
        }


class FakeForceInputNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "value": ("FLOAT", {"default": 0.0, "forceInput": True}),
                "label": ("STRING", {"default": "test"}),
            }
        }


FAKE_NODE_MAPPINGS = {
    "EmptyLatentImage": FakeEmptyLatentImage,
    "CheckpointLoaderSimple": FakeCheckpointLoaderSimple,
    "CLIPTextEncode": FakeCLIPTextEncode,
    "KSampler": FakeKSampler,
    "ForceInputNode": FakeForceInputNode,
}

import sys

# Mock nodes module to prevent CUDA initialization during import.
# Must persist in sys.modules because graph_convert uses a lazy
# ``import nodes`` inside WorkflowConverter.convert().
mock_nodes = MagicMock()
mock_nodes.NODE_CLASS_MAPPINGS = FAKE_NODE_MAPPINGS
sys.modules["nodes"] = mock_nodes

from comfy_execution.graph_convert import (
    is_rich_workflow,
    is_widget_type,
    WorkflowConversionError,
    WorkflowConverter,
    convert_rich_workflow_to_prompt,
)


# ---------------------------------------------------------------------------
# Tests: is_rich_workflow
# ---------------------------------------------------------------------------

class TestIsRichWorkflow:
    def test_rich_workflow_detected(self):
        data = {"nodes": [{}], "links": []}
        assert is_rich_workflow(data) is True

    def test_api_format_not_detected(self):
        data = {"prompt": {"1": {"class_type": "KSampler", "inputs": {}}}}
        assert is_rich_workflow(data) is False

    def test_nodes_not_list(self):
        data = {"nodes": "not_a_list", "links": []}
        assert is_rich_workflow(data) is False

    def test_links_not_list(self):
        data = {"nodes": [], "links": "not_a_list"}
        assert is_rich_workflow(data) is False

    def test_empty_dict(self):
        assert is_rich_workflow({}) is False


# ---------------------------------------------------------------------------
# Tests: is_widget_type
# ---------------------------------------------------------------------------

class TestIsWidgetType:
    def test_int(self):
        assert is_widget_type("INT") is True

    def test_float(self):
        assert is_widget_type("FLOAT") is True

    def test_string(self):
        assert is_widget_type("STRING") is True

    def test_boolean(self):
        assert is_widget_type("BOOLEAN") is True

    def test_combo(self):
        assert is_widget_type("COMBO") is True

    def test_list_combo(self):
        assert is_widget_type(["option_a", "option_b"]) is True

    def test_model_is_link(self):
        assert is_widget_type("MODEL") is False

    def test_clip_is_link(self):
        assert is_widget_type("CLIP") is False

    def test_image_is_link(self):
        assert is_widget_type("IMAGE") is False

    def test_conditioning_is_link(self):
        assert is_widget_type("CONDITIONING") is False


# ---------------------------------------------------------------------------
# Tests: Simple conversion (EmptyLatentImage — all widgets, no links)
# ---------------------------------------------------------------------------

class TestSimpleConversion:
    def test_empty_latent_image(self):
        workflow = {
            "nodes": [
                {
                    "id": 5,
                    "type": "EmptyLatentImage",
                    "inputs": [],
                    "outputs": [{"name": "LATENT", "type": "LATENT", "links": [7]}],
                    "widgets_values": [1024, 768, 4],
                    "properties": {"Node name for S&R": "EmptyLatentImage"},
                }
            ],
            "links": [],
        }
        converter = WorkflowConverter(workflow)
        result = converter.convert()

        assert "5" in result
        assert result["5"]["class_type"] == "EmptyLatentImage"
        assert result["5"]["inputs"] == {"width": 1024, "height": 768, "batch_size": 4}


# ---------------------------------------------------------------------------
# Tests: Link resolution (CheckpointLoaderSimple → CLIPTextEncode)
# ---------------------------------------------------------------------------

class TestLinkResolution:
    def test_checkpoint_to_clip_text_encode(self):
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "CheckpointLoaderSimple",
                    "inputs": [],
                    "outputs": [
                        {"name": "MODEL", "type": "MODEL", "links": []},
                        {"name": "CLIP", "type": "CLIP", "links": [1]},
                        {"name": "VAE", "type": "VAE", "links": []},
                    ],
                    "widgets_values": ["model_a.safetensors"],
                    "properties": {},
                },
                {
                    "id": 2,
                    "type": "CLIPTextEncode",
                    "inputs": [
                        {"name": "text", "type": "STRING", "link": None},
                        {"name": "clip", "type": "CLIP", "link": 1},
                    ],
                    "outputs": [{"name": "CONDITIONING", "type": "CONDITIONING", "links": []}],
                    "widgets_values": ["a beautiful landscape"],
                    "properties": {},
                },
            ],
            "links": [
                # [link_id, src_node, src_slot, dst_node, dst_slot, type]
                [1, 1, 1, 2, 1, "CLIP"],
            ],
        }
        converter = WorkflowConverter(workflow)
        result = converter.convert()

        assert result["1"]["inputs"] == {"ckpt_name": "model_a.safetensors"}
        assert result["2"]["inputs"]["text"] == "a beautiful landscape"
        assert result["2"]["inputs"]["clip"] == ["1", 1]


# ---------------------------------------------------------------------------
# Tests: Muted and bypassed nodes
# ---------------------------------------------------------------------------

class TestMutedBypassed:
    def test_muted_node_excluded(self):
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "EmptyLatentImage",
                    "mode": 2,  # NEVER / muted
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": [512, 512, 1],
                }
            ],
            "links": [],
        }
        converter = WorkflowConverter(workflow)
        result = converter.convert()
        assert "1" not in result

    def test_bypassed_node_excluded(self):
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "EmptyLatentImage",
                    "mode": 4,  # BYPASS
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": [512, 512, 1],
                }
            ],
            "links": [],
        }
        converter = WorkflowConverter(workflow)
        result = converter.convert()
        assert "1" not in result


# ---------------------------------------------------------------------------
# Tests: Reroute tracing
# ---------------------------------------------------------------------------

class TestRerouteTracing:
    def test_link_through_reroute(self):
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "CheckpointLoaderSimple",
                    "inputs": [],
                    "outputs": [
                        {"name": "MODEL", "type": "MODEL", "links": []},
                        {"name": "CLIP", "type": "CLIP", "links": [10]},
                        {"name": "VAE", "type": "VAE", "links": []},
                    ],
                    "widgets_values": ["model_a.safetensors"],
                    "properties": {},
                },
                {
                    "id": 100,
                    "type": "Reroute",
                    "inputs": [{"name": "", "type": "*", "link": 10}],
                    "outputs": [{"name": "", "type": "CLIP", "links": [11]}],
                    "properties": {},
                },
                {
                    "id": 2,
                    "type": "CLIPTextEncode",
                    "inputs": [
                        {"name": "text", "type": "STRING", "link": None},
                        {"name": "clip", "type": "CLIP", "link": 11},
                    ],
                    "outputs": [],
                    "widgets_values": ["hello world"],
                    "properties": {},
                },
            ],
            "links": [
                [10, 1, 1, 100, 0, "CLIP"],
                [11, 100, 0, 2, 1, "CLIP"],
            ],
        }
        converter = WorkflowConverter(workflow)
        result = converter.convert()

        # Reroute should not appear in output.
        assert "100" not in result
        # CLIPTextEncode should resolve through the reroute to node 1.
        assert result["2"]["inputs"]["clip"] == ["1", 1]

    def test_reroute_chain(self):
        """Multiple reroutes in series."""
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "CheckpointLoaderSimple",
                    "inputs": [],
                    "outputs": [
                        {"name": "MODEL", "type": "MODEL", "links": []},
                        {"name": "CLIP", "type": "CLIP", "links": [10]},
                        {"name": "VAE", "type": "VAE", "links": []},
                    ],
                    "widgets_values": ["model_a.safetensors"],
                    "properties": {},
                },
                {
                    "id": 100,
                    "type": "Reroute",
                    "inputs": [{"name": "", "type": "*", "link": 10}],
                    "outputs": [{"name": "", "type": "CLIP", "links": [11]}],
                    "properties": {},
                },
                {
                    "id": 101,
                    "type": "Reroute",
                    "inputs": [{"name": "", "type": "*", "link": 11}],
                    "outputs": [{"name": "", "type": "CLIP", "links": [12]}],
                    "properties": {},
                },
                {
                    "id": 2,
                    "type": "CLIPTextEncode",
                    "inputs": [
                        {"name": "text", "type": "STRING", "link": None},
                        {"name": "clip", "type": "CLIP", "link": 12},
                    ],
                    "outputs": [],
                    "widgets_values": ["hello world"],
                    "properties": {},
                },
            ],
            "links": [
                [10, 1, 1, 100, 0, "CLIP"],
                [11, 100, 0, 101, 0, "CLIP"],
                [12, 101, 0, 2, 1, "CLIP"],
            ],
        }
        converter = WorkflowConverter(workflow)
        result = converter.convert()
        assert result["2"]["inputs"]["clip"] == ["1", 1]


# ---------------------------------------------------------------------------
# Tests: Note nodes
# ---------------------------------------------------------------------------

class TestNoteNodes:
    def test_note_node_skipped(self):
        workflow = {
            "nodes": [
                {
                    "id": 99,
                    "type": "Note",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": ["This is a note"],
                    "properties": {},
                }
            ],
            "links": [],
        }
        converter = WorkflowConverter(workflow)
        result = converter.convert()
        assert "99" not in result


# ---------------------------------------------------------------------------
# Tests: control_after_generate (KSampler seed)
# ---------------------------------------------------------------------------

class TestControlAfterGenerate:
    def test_ksampler_seed_with_control_mode(self):
        """The seed widget is followed by a control_mode widget value.

        widgets_values for KSampler:
        [seed_value, control_mode, steps, cfg, sampler_name, scheduler, denoise]
        """
        workflow = {
            "nodes": [
                {
                    "id": 3,
                    "type": "KSampler",
                    "inputs": [
                        {"name": "model", "type": "MODEL", "link": 1},
                        {"name": "positive", "type": "CONDITIONING", "link": 2},
                        {"name": "negative", "type": "CONDITIONING", "link": 3},
                        {"name": "latent_image", "type": "LATENT", "link": 4},
                    ],
                    "outputs": [{"name": "LATENT", "type": "LATENT", "links": []}],
                    "widgets_values": [
                        156680208700286,  # seed
                        "fixed",          # control_after_generate mode (skipped)
                        20,               # steps
                        8.0,              # cfg
                        "euler",          # sampler_name
                        "normal",         # scheduler
                        1.0,              # denoise
                    ],
                    "properties": {},
                },
                # Dummy source nodes for links.
                {"id": 10, "type": "CheckpointLoaderSimple", "inputs": [],
                 "outputs": [{"links": [1]}, {"links": []}, {"links": []}],
                 "widgets_values": ["model_a.safetensors"], "properties": {}},
                {"id": 11, "type": "CLIPTextEncode",
                 "inputs": [{"name": "text", "link": None}, {"name": "clip", "link": None}],
                 "outputs": [{"links": [2]}],
                 "widgets_values": ["positive prompt"], "properties": {}},
                {"id": 12, "type": "CLIPTextEncode",
                 "inputs": [{"name": "text", "link": None}, {"name": "clip", "link": None}],
                 "outputs": [{"links": [3]}],
                 "widgets_values": ["negative prompt"], "properties": {}},
                {"id": 13, "type": "EmptyLatentImage", "inputs": [],
                 "outputs": [{"links": [4]}],
                 "widgets_values": [512, 512, 1], "properties": {}},
            ],
            "links": [
                [1, 10, 0, 3, 0, "MODEL"],
                [2, 11, 0, 3, 1, "CONDITIONING"],
                [3, 12, 0, 3, 2, "CONDITIONING"],
                [4, 13, 0, 3, 3, "LATENT"],
            ],
        }
        converter = WorkflowConverter(workflow)
        result = converter.convert()

        ksampler = result["3"]["inputs"]
        assert ksampler["seed"] == 156680208700286
        assert ksampler["steps"] == 20
        assert ksampler["cfg"] == 8.0
        assert ksampler["sampler_name"] == "euler"
        assert ksampler["scheduler"] == "normal"
        assert ksampler["denoise"] == 1.0
        assert ksampler["model"] == ["10", 0]
        assert ksampler["positive"] == ["11", 0]
        assert ksampler["negative"] == ["12", 0]
        assert ksampler["latent_image"] == ["13", 0]
        # The "fixed" control_mode should NOT appear.
        assert "fixed" not in ksampler.values()


# ---------------------------------------------------------------------------
# Tests: Broken links
# ---------------------------------------------------------------------------

class TestBrokenLinks:
    def test_link_to_missing_node_removed(self):
        """If a link references a node not in output (e.g. muted), remove it."""
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "EmptyLatentImage",
                    "mode": 2,  # muted — excluded from output
                    "inputs": [],
                    "outputs": [{"links": [1]}],
                    "widgets_values": [512, 512, 1],
                },
                {
                    "id": 2,
                    "type": "CLIPTextEncode",
                    "inputs": [
                        {"name": "text", "type": "STRING", "link": None},
                        {"name": "clip", "type": "CLIP", "link": 1},
                    ],
                    "outputs": [],
                    "widgets_values": ["hello"],
                    "properties": {},
                },
            ],
            "links": [
                [1, 1, 0, 2, 1, "LATENT"],
            ],
        }
        converter = WorkflowConverter(workflow)
        result = converter.convert()

        # Node 1 is muted, so CLIPTextEncode's clip input should be removed.
        assert "clip" not in result["2"]["inputs"]


# ---------------------------------------------------------------------------
# Tests: Missing node types
# ---------------------------------------------------------------------------

class TestMissingNodeTypes:
    def test_unknown_node_raises_error(self):
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "SomeCustomNodeThatDoesNotExist",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": [],
                    "properties": {},
                }
            ],
            "links": [],
        }
        converter = WorkflowConverter(workflow)
        with pytest.raises(WorkflowConversionError) as exc_info:
            converter.convert()

        assert len(exc_info.value.errors) == 1
        assert exc_info.value.errors[0]["class_type"] == "SomeCustomNodeThatDoesNotExist"


# ---------------------------------------------------------------------------
# Tests: forceInput
# ---------------------------------------------------------------------------

class TestForceInput:
    def test_force_input_treated_as_link(self):
        """A widget type with forceInput=True should be treated as a link slot."""
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "EmptyLatentImage",
                    "inputs": [],
                    "outputs": [{"links": []}],
                    "widgets_values": [512, 512, 1],
                    "properties": {},
                },
                {
                    "id": 2,
                    "type": "ForceInputNode",
                    "inputs": [
                        {"name": "value", "type": "FLOAT", "link": 1},
                    ],
                    "outputs": [],
                    "widgets_values": ["my_label"],
                    "properties": {},
                },
            ],
            "links": [
                [1, 1, 0, 2, 0, "FLOAT"],
            ],
        }
        converter = WorkflowConverter(workflow)
        result = converter.convert()

        # value should be a link, label should be a widget value
        assert result["2"]["inputs"]["value"] == ["1", 0]
        assert result["2"]["inputs"]["label"] == "my_label"


# ---------------------------------------------------------------------------
# Tests: End-to-end wrapper
# ---------------------------------------------------------------------------

class TestConvertRichWorkflowToPrompt:
    def test_returns_correct_structure(self):
        workflow = {
            "nodes": [
                {
                    "id": 5,
                    "type": "EmptyLatentImage",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": [512, 512, 1],
                    "properties": {"Node name for S&R": "EmptyLatentImage"},
                }
            ],
            "links": [],
        }
        result = convert_rich_workflow_to_prompt(workflow)

        assert "prompt" in result
        assert "extra_data" in result
        assert "5" in result["prompt"]
        assert result["extra_data"]["extra_pnginfo"]["workflow"] is workflow

    def test_error_propagates(self):
        workflow = {
            "nodes": [
                {"id": 1, "type": "NonExistentNode", "inputs": [],
                 "outputs": [], "widgets_values": [], "properties": {}}
            ],
            "links": [],
        }
        with pytest.raises(WorkflowConversionError):
            convert_rich_workflow_to_prompt(workflow)


# ---------------------------------------------------------------------------
# Tests: _meta title
# ---------------------------------------------------------------------------

class TestMetaTitle:
    def test_custom_title(self):
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "EmptyLatentImage",
                    "title": "My Custom Title",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": [512, 512, 1],
                    "properties": {},
                }
            ],
            "links": [],
        }
        converter = WorkflowConverter(workflow)
        result = converter.convert()
        assert result["1"]["_meta"]["title"] == "My Custom Title"

    def test_fallback_to_node_name_property(self):
        workflow = {
            "nodes": [
                {
                    "id": 1,
                    "type": "EmptyLatentImage",
                    "inputs": [],
                    "outputs": [],
                    "widgets_values": [512, 512, 1],
                    "properties": {"Node name for S&R": "EmptyLatentImage"},
                }
            ],
            "links": [],
        }
        converter = WorkflowConverter(workflow)
        result = converter.convert()
        assert result["1"]["_meta"]["title"] == "EmptyLatentImage"
