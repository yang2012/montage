"""Contract tests for ComfyUI provider tools.

These tests verify that the tools satisfy the BaseTool contract without
requiring a running ComfyUI server.  They check class attributes,
schemas, status reporting, and cost estimates.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tools.base_tool import (
    BaseTool,
    ToolRuntime,
    ToolStability,
    ToolStatus,
    ToolTier,
)
from tools.audio.comfyui_music import ComfyUIMusic
from tools.graphics.comfyui_image import ComfyUIImage
from tools.graphics.image_selector import ImageSelector
from tools.graphics.minimax_h3_local_image import MinimaxH3LocalImage
from tools.tool_registry import ToolRegistry
from tools.video.comfyui_video import ComfyUIVideo
from tools.video.minimax_h3_local_video import MinimaxH3LocalVideo
from tools.video.video_selector import VideoSelector

TOOLS = [
    ComfyUIImage,
    ComfyUIVideo,
    ComfyUIMusic,
    MinimaxH3LocalImage,
    MinimaxH3LocalVideo,
]
WORKFLOW_DIR = Path(__file__).resolve().parent.parent.parent / "tools" / "_comfyui" / "workflows"
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


# ------------------------------------------------------------------
# Contract compliance
# ------------------------------------------------------------------

@pytest.mark.parametrize("cls", TOOLS, ids=lambda c: c.name)
class TestContract:

    def test_inherits_base_tool(self, cls):
        assert issubclass(cls, BaseTool)

    def test_has_required_identity(self, cls):
        tool = cls()
        assert tool.name
        assert tool.version
        assert tool.capability
        assert tool.provider == "comfyui"
        assert tool.tier == ToolTier.GENERATE
        assert tool.stability in {ToolStability.EXPERIMENTAL, ToolStability.BETA}
        assert tool.runtime == ToolRuntime.LOCAL_GPU

    def test_has_input_schema(self, cls):
        tool = cls()
        schema = tool.input_schema
        assert schema.get("type") == "object"
        assert "prompt" in schema.get("properties", {})
        assert "prompt" in schema.get("required", [])

    def test_has_capabilities(self, cls):
        tool = cls()
        assert len(tool.capabilities) > 0

    def test_has_agent_skills(self, cls):
        tool = cls()
        assert tool.agent_skills
        assert "comfyui" in tool.agent_skills

    def test_comfyui_layer3_skill_exists(self, cls):
        skill_path = PROJECT_ROOT / ".agents" / "skills" / "comfyui" / "SKILL.md"
        assert skill_path.exists()
        assert "output_node" in skill_path.read_text(encoding="utf-8")

    def test_has_fallbacks(self, cls):
        tool = cls()
        assert tool.fallback or tool.fallback_tools

    def test_cost_is_zero(self, cls):
        tool = cls()
        assert tool.estimate_cost({"prompt": "test"}) == 0.0

    def test_runtime_estimate_positive(self, cls):
        tool = cls()
        assert tool.estimate_runtime({"prompt": "test"}) > 0

    def test_get_info_returns_dict(self, cls):
        tool = cls()
        info = tool.get_info()
        assert isinstance(info, dict)
        assert info["name"] == tool.name
        assert info["provider"] == "comfyui"
        assert info["runtime"] == "local_gpu"
        assert info["setup_offer"]["env_var"] == "COMFYUI_SERVER_URL"

    def test_video_resource_profile_does_not_mandate_16gb(self, cls):
        if cls is not ComfyUIVideo:
            return
        tool = ComfyUIVideo()
        info = tool.get_info()
        assert info["resource_profile"]["vram_mb"] == 8000
        assert info["resource_profiles"]["provider_floor"]["vram_mb"] == 8000
        assert info["resource_profiles"]["bundled_wan22_14b_fp8"]["vram_mb"] == 16000
        assert "not a ComfyUI provider-wide requirement" in (
            info["resource_profiles"]["bundled_wan22_14b_fp8"]["applies_to"]
        )

    def test_status_unavailable_without_server(self, cls):
        """Without a running server, status should be UNAVAILABLE."""
        tool = cls()
        # Point to a port that's almost certainly not running ComfyUI
        tool._client.server_url = "http://127.0.0.1:19999"
        assert tool.get_status() == ToolStatus.UNAVAILABLE

    def test_idempotency_key_fields(self, cls):
        tool = cls()
        assert len(tool.idempotency_key_fields) > 0
        assert "prompt" in tool.idempotency_key_fields

    def test_custom_workflow_schema_requires_output_node_contract(self, cls):
        tool = cls()
        if not tool.supports.get("custom_workflow"):
            return
        props = tool.input_schema.get("properties", {})
        assert "workflow_json" in props
        assert "workflow_path" in props
        assert "output_node" in props

    def test_custom_workflow_requires_output_node(self, cls):
        tool = cls()
        if not tool.supports.get("custom_workflow"):
            return
        result = tool.execute({"prompt": "test", "workflow_json": "{}"})
        assert result.success is False
        assert "output_node" in result.error


# ------------------------------------------------------------------
# Workflow files
# ------------------------------------------------------------------

EXPECTED_WORKFLOWS = [
    "flux2-txt2img.json",
    "wan22-i2v-4step.json",
    "wan22-t2v-4step.json",
    "ace-step-1-t2a.json",
    "minimax-h3-image-t2i.json",
    "minimax-h3-ref2va-209.json",
    "minimax-h3-sol-attn-portrait-124.json",
    "minimax-h3-multi-ref-turbo.json",
    "minimax-h3-omniref-vsa-124.json",
    "minimax-h3-i2va-firstframe.json",
    "seedvr2-3b-int8-refinement.json",
]


@pytest.mark.parametrize("filename", EXPECTED_WORKFLOWS)
def test_workflow_exists_and_valid_json(filename):
    path = WORKFLOW_DIR / filename
    assert path.exists(), f"Missing workflow: {path}"
    with open(path) as f:
        data = json.load(f)
    assert isinstance(data, dict)
    assert len(data) > 0


def test_flux2_workflow_has_templated_nodes():
    with open(WORKFLOW_DIR / "flux2-txt2img.json") as f:
        w = json.load(f)
    assert "4" in w  # CLIPTextEncode (prompt)
    assert "7" in w  # RandomNoise (seed)
    assert "13" in w  # SaveImage (output)


def test_i2v_workflow_has_templated_nodes():
    with open(WORKFLOW_DIR / "wan22-i2v-4step.json") as f:
        w = json.load(f)
    assert "93" in w   # CLIPTextEncode (prompt)
    assert "97" in w   # LoadImage (reference)
    assert "86" in w   # KSamplerAdvanced (seed)
    assert "108" in w  # SaveVideo (output)


def test_t2v_workflow_has_templated_nodes():
    with open(WORKFLOW_DIR / "wan22-t2v-4step.json") as f:
        w = json.load(f)
    assert "2" in w   # CLIPTextEncode (prompt)
    assert "12" in w  # KSamplerAdvanced (seed)
    assert "16" in w  # SaveVideo (output)


def test_t2v_workflow_latent_is_temporal_not_an_image_batch():
    """A video model needs a video latent. This is not pedantry.

    Node 11 was an ``EmptyLatentImage`` with ``batch_size`` set to the frame
    count from the workflow's first commit until it was found by inspection.
    That asks for N unrelated images rather than one N-frame video, and the
    resulting mp4 has the right frame count, the right duration, the right
    codec and a clean ffprobe -- it just strobes. Every structural test in this
    file passed the whole time, because they checked that nodes existed rather
    than what they were.

    ComfyUI's own ``video_wan2_2_14B_t2v`` template uses
    ``EmptyHunyuanLatentVideo``; the i2v sibling in this directory has always
    used ``WanImageToVideo`` correctly.
    """
    with open(WORKFLOW_DIR / "wan22-t2v-4step.json") as f:
        w = json.load(f)
    latent = w["11"]
    assert latent["class_type"] != "EmptyLatentImage", (
        "node 11 is an image latent; output will be unrelated stills that "
        "strobe inside a structurally valid mp4"
    )
    assert latent["class_type"] in {
        "EmptyHunyuanLatentVideo",
        "Wan22ImageToVideoLatent",
        "WanImageToVideo",
    }, f"unexpected latent node {latent['class_type']!r}"
    inputs = latent["inputs"]
    assert "length" in inputs, "a temporal latent carries the frame count in `length`"
    assert inputs["length"] > 1, "a single-frame latent is not a video"
    assert inputs.get("batch_size", 1) == 1, (
        "batch_size is how many separate clips to generate, not how many "
        "frames each has -- setting it to the frame count is the original bug"
    )


def test_t2v_builder_patches_frame_count_into_length_not_batch_size():
    """The builder must not put the frame count back where it does not belong.

    Fixing the workflow alone is not enough: ``_build_t2v`` patches node 11 on
    every call, so a builder still writing ``batch_size: num_frames`` would
    reintroduce the bug against a corrected workflow.
    """
    from tools.video.comfyui_video import ComfyUIVideo

    workflow, _ = ComfyUIVideo()._build_t2v(
        {"prompt": "x", "width": 832, "height": 480, "num_frames": 81},
        seed=1,
        output_path=Path("out.mp4"),
    )
    assert workflow["11"]["inputs"]["length"] == 81
    assert workflow["11"]["inputs"]["batch_size"] == 1


def test_t2v_workflow_uses_14b_compatible_vae():
    with open(WORKFLOW_DIR / "wan22-t2v-4step.json") as f:
        w = json.load(f)
    assert w["4"]["inputs"]["vae_name"] == "wan_2.1_vae.safetensors"


def test_t2v_metadata_stack_uses_14b_compatible_vae():
    from tools._comfyui.metadata import BUNDLED_MODEL_STACKS

    vae_entry = next(item for item in BUNDLED_MODEL_STACKS["wan22-t2v-4step"] if item["role"] == "vae")
    assert vae_entry["name"] == "wan_2.1_vae.safetensors"
    assert "Wan_2.1_ComfyUI_repackaged" in vae_entry["download_url"]


# ------------------------------------------------------------------
# Client unit tests
# ------------------------------------------------------------------

class TestClientHelpers:

    def test_load_workflow(self):
        from tools._comfyui.client import ComfyUIClient
        w = ComfyUIClient.load_workflow(WORKFLOW_DIR / "flux2-txt2img.json")
        assert isinstance(w, dict)
        assert "1" in w

    def test_load_workflow_reads_utf8_non_ascii_content(self, monkeypatch, tmp_path):
        from tools._comfyui.client import ComfyUIClient

        workflow = {"1": {"inputs": {"text": "\u955c\u5934\u7f13\u6162\u63a8\u8fdb"}}}
        workflow_path = tmp_path / "workflow.json"
        workflow_path.write_text(
            json.dumps(workflow, ensure_ascii=False),
            encoding="utf-8",
        )

        real_open = open
        encoding = None

        def tracked_open(*args, **kwargs):
            nonlocal encoding
            encoding = kwargs.get("encoding")
            return real_open(*args, **kwargs)

        monkeypatch.setattr("builtins.open", tracked_open)

        assert ComfyUIClient.load_workflow(workflow_path) == workflow
        assert encoding == "utf-8"

    def test_patch_workflow(self):
        from tools._comfyui.client import ComfyUIClient
        w = ComfyUIClient.load_workflow(WORKFLOW_DIR / "flux2-txt2img.json")
        patched = ComfyUIClient.patch_workflow(w, {
            "4": {"text": "hello world"},
            "7": {"noise_seed": 123},
        })
        assert patched["4"]["inputs"]["text"] == "hello world"
        assert patched["7"]["inputs"]["noise_seed"] == 123
        # Original unchanged
        assert w["4"]["inputs"]["text"] == ""

    def test_patch_workflow_bad_node(self):
        from tools._comfyui.client import ComfyUIClient, ComfyUIError
        w = {"1": {"inputs": {"x": 1}}}
        with pytest.raises(ComfyUIError, match="not found"):
            ComfyUIClient.patch_workflow(w, {"99": {"x": 2}})

    def test_submit_surfaces_node_errors_before_http_error(self, monkeypatch):
        from tools._comfyui.client import ComfyUIClient, ComfyUIError

        class FakeResponse:
            status_code = 400

            def json(self):
                return {
                    "error": {"message": "Prompt outputs failed validation"},
                    "node_errors": {"4": {"class_type": "MissingNode"}},
                }

            def raise_for_status(self):
                raise AssertionError("HTTPError should not hide node_errors")

        monkeypatch.setattr(
            "tools._comfyui.client.requests.post",
            lambda *args, **kwargs: FakeResponse(),
        )

        with pytest.raises(ComfyUIError, match="Node errors"):
            ComfyUIClient("http://comfy.test").submit({})

    def test_random_seed_range(self):
        from tools._comfyui.client import ComfyUIClient
        for _ in range(100):
            s = ComfyUIClient.random_seed()
            assert 0 <= s < 2**32

    def test_generate_passes_history_item_type_to_view(self, monkeypatch, tmp_path):
        from tools._comfyui.client import ComfyUIClient

        client = ComfyUIClient("http://comfy.test")
        seen = {}

        monkeypatch.setattr(client, "submit", lambda workflow: "prompt-1")
        monkeypatch.setattr(client, "poll", lambda prompt_id, **kwargs: {
            "outputs": {
                "9": {
                    "images": [{
                        "filename": "preview.png",
                        "subfolder": "previews",
                        "type": "temp",
                    }]
                }
            }
        })

        def fake_download(filename, subfolder, dest, folder_type="output"):
            seen["filename"] = filename
            seen["subfolder"] = subfolder
            seen["folder_type"] = folder_type
            return Path(dest)

        monkeypatch.setattr(client, "download", fake_download)

        client.generate({"9": {"inputs": {}}}, "9", tmp_path / "preview.png")

        assert seen == {
            "filename": "preview.png",
            "subfolder": "previews",
            "folder_type": "temp",
        }

    def test_poll_timeout_carries_prompt_id_for_recovery(self, monkeypatch):
        from tools._comfyui.client import ComfyUIClient, ComfyUIError

        client = ComfyUIClient("http://comfy.test")
        monkeypatch.setattr(
            "tools._comfyui.client.requests.get",
            lambda *a, **k: type("R", (), {
                "raise_for_status": lambda self: None,
                "json": lambda self: {},
            })(),
        )
        monkeypatch.setattr("tools._comfyui.client.time.sleep", lambda s: None)

        with pytest.raises(ComfyUIError) as excinfo:
            client.poll("prompt-timeout-1", timeout=0, interval=0)

        assert excinfo.value.prompt_id == "prompt-timeout-1"
        assert "prompt-timeout-1" in str(excinfo.value)

    def test_generate_resume_prompt_id_skips_resubmit(self, monkeypatch, tmp_path):
        from tools._comfyui.client import ComfyUIClient
        import sys

        client = ComfyUIClient("http://comfy.test")

        def fail_submit(workflow):
            raise AssertionError("submit() should not be called when resuming")

        monkeypatch.setattr(client, "submit", fail_submit)
        _install_fake_websocket(monkeypatch, frames=[])
        monkeypatch.setattr(
            sys.modules["websocket"],
            "create_connection",
            lambda *a, **k: (_ for _ in ()).throw(
                AssertionError("resumed jobs must use history polling")
            ),
        )
        monkeypatch.setattr(client, "poll", lambda prompt_id, **kwargs: {
            "outputs": {"9": {"images": [{
                "filename": "resumed.png", "subfolder": "", "type": "output",
            }]}}
        })
        monkeypatch.setattr(client, "download", lambda filename, subfolder, dest, folder_type="output": Path(dest))

        paths = client.generate(
            {"9": {"inputs": {}}}, "9", tmp_path / "out.png",
            resume_prompt_id="already-running-id",
        )
        assert paths == [tmp_path / "out.png"]

    def test_generate_reads_audio_key_from_savaudio_node(self, monkeypatch, tmp_path):
        """The native SaveAudio node writes outputs under "audio", not
        "images"/"gifs" -- comfyui_music depends on this being handled."""
        from tools._comfyui.client import ComfyUIClient

        client = ComfyUIClient("http://comfy.test")
        monkeypatch.setattr(client, "submit", lambda workflow: "p1")
        monkeypatch.setattr(client, "poll", lambda prompt_id, **kwargs: {
            "outputs": {"9": {"audio": [{
                "filename": "track.flac", "subfolder": "", "type": "output",
            }]}}
        })
        monkeypatch.setattr(client, "download", lambda filename, subfolder, dest, folder_type="output": Path(dest))

        paths = client.generate({"9": {"inputs": {}}}, "9", tmp_path / "out.flac")
        assert paths == [tmp_path / "out.flac"]

    def test_is_default_url_when_env_not_set(self, monkeypatch):
        from tools._comfyui.client import ComfyUIClient
        monkeypatch.delenv("COMFYUI_SERVER_URL", raising=False)
        client = ComfyUIClient()
        assert client.is_default_url is True

    def test_is_not_default_url_when_env_set(self, monkeypatch):
        from tools._comfyui.client import ComfyUIClient
        monkeypatch.setenv("COMFYUI_SERVER_URL", "http://myhost:9999")
        client = ComfyUIClient()
        assert client.is_default_url is False

    def test_unavailable_reason_default_url(self, monkeypatch):
        from tools._comfyui.client import ComfyUIClient
        monkeypatch.delenv("COMFYUI_SERVER_URL", raising=False)
        client = ComfyUIClient()
        msg = client.unavailable_reason()
        assert "COMFYUI_SERVER_URL" in msg
        assert ".env" in msg

    def test_unavailable_reason_custom_url(self, monkeypatch):
        from tools._comfyui.client import ComfyUIClient
        monkeypatch.setenv("COMFYUI_SERVER_URL", "http://myhost:9999")
        client = ComfyUIClient()
        msg = client.unavailable_reason()
        assert "myhost:9999" in msg
        assert "COMFYUI_SERVER_URL" not in msg

    def test_submit_includes_client_id_for_websocket_targeting(self, monkeypatch):
        from tools._comfyui.client import ComfyUIClient

        client = ComfyUIClient("http://comfy.test")
        seen = {}

        def fake_post(url, json=None, timeout=None):
            seen.update(json)
            return type("R", (), {
                "raise_for_status": lambda self: None,
                "json": lambda self: {"prompt_id": "abc"},
            })()

        monkeypatch.setattr("tools._comfyui.client.requests.post", fake_post)
        client.submit({"1": {"inputs": {}}})
        assert seen["client_id"] == client.client_id


class TestMultiServer:

    def test_capability_env_var_takes_priority_over_shared(self, monkeypatch):
        from tools._comfyui.client import ComfyUIClient

        monkeypatch.setenv("COMFYUI_SERVER_URL", "http://shared:8188")
        monkeypatch.setenv("COMFYUI_VIDEO_SERVER_URL", "http://video-gpu:8188")
        client = ComfyUIClient(capability="video")
        assert client.server_url == "http://video-gpu:8188"

    def test_falls_back_to_shared_when_capability_var_unset(self, monkeypatch):
        from tools._comfyui.client import ComfyUIClient

        monkeypatch.setenv("COMFYUI_SERVER_URL", "http://shared:8188")
        monkeypatch.delenv("COMFYUI_IMAGE_SERVER_URL", raising=False)
        client = ComfyUIClient(capability="image")
        assert client.server_url == "http://shared:8188"

    def test_other_capability_env_var_does_not_leak_across_tools(self, monkeypatch):
        from tools._comfyui.client import ComfyUIClient

        monkeypatch.delenv("COMFYUI_SERVER_URL", raising=False)
        monkeypatch.setenv("COMFYUI_IMAGE_SERVER_URL", "http://image-gpu:8188")
        monkeypatch.delenv("COMFYUI_VIDEO_SERVER_URL", raising=False)
        video_client = ComfyUIClient(capability="video")
        assert video_client.server_url == "http://localhost:8188"

    def test_explicit_server_url_wins_over_capability_env_var(self, monkeypatch):
        from tools._comfyui.client import ComfyUIClient

        monkeypatch.setenv("COMFYUI_VIDEO_SERVER_URL", "http://video-gpu:8188")
        client = ComfyUIClient("http://explicit:1234", capability="video")
        assert client.server_url == "http://explicit:1234"

    def test_no_capability_behaves_as_before(self, monkeypatch):
        from tools._comfyui.client import ComfyUIClient

        monkeypatch.setenv("COMFYUI_SERVER_URL", "http://shared:8188")
        client = ComfyUIClient()
        assert client.server_url == "http://shared:8188"
        assert client.is_default_url is False

    def test_is_default_url_true_only_when_both_vars_unset(self, monkeypatch):
        from tools._comfyui.client import ComfyUIClient

        monkeypatch.delenv("COMFYUI_SERVER_URL", raising=False)
        monkeypatch.delenv("COMFYUI_IMAGE_SERVER_URL", raising=False)
        client = ComfyUIClient(capability="image")
        assert client.is_default_url is True

        monkeypatch.setenv("COMFYUI_IMAGE_SERVER_URL", "http://image-gpu:8188")
        client2 = ComfyUIClient(capability="image")
        assert client2.is_default_url is False

    def test_unavailable_reason_mentions_capability_and_shared_var(self, monkeypatch):
        from tools._comfyui.client import ComfyUIClient

        monkeypatch.delenv("COMFYUI_SERVER_URL", raising=False)
        monkeypatch.delenv("COMFYUI_VIDEO_SERVER_URL", raising=False)
        client = ComfyUIClient(capability="video")
        msg = client.unavailable_reason()
        assert "COMFYUI_VIDEO_SERVER_URL" in msg
        assert "COMFYUI_SERVER_URL" in msg

    def test_image_and_video_tools_use_independent_servers(self, monkeypatch):
        from tools.graphics.comfyui_image import ComfyUIImage
        from tools.video.comfyui_video import ComfyUIVideo

        monkeypatch.delenv("COMFYUI_SERVER_URL", raising=False)
        monkeypatch.setenv("COMFYUI_IMAGE_SERVER_URL", "http://image-gpu:8188")
        monkeypatch.setenv("COMFYUI_VIDEO_SERVER_URL", "http://video-gpu:8188")

        image_tool = ComfyUIImage()
        video_tool = ComfyUIVideo()

        assert image_tool._client.server_url == "http://image-gpu:8188"
        assert video_tool._client.server_url == "http://video-gpu:8188"


class _FakeWSTimeout(Exception):
    pass


class _FakeWSConn:
    def __init__(self, frames):
        self._frames = list(frames)

    def settimeout(self, value):
        pass

    def recv(self):
        if not self._frames:
            raise _FakeWSTimeout()
        return self._frames.pop(0)

    def close(self):
        pass


def _install_fake_websocket(monkeypatch, frames):
    """Inject a fake `websocket` module so wait_ws() runs without the real
    optional websocket-client dependency installed."""
    import sys
    import types

    fake_module = types.SimpleNamespace(
        WebSocketTimeoutException=_FakeWSTimeout,
        create_connection=lambda url, timeout=10: _FakeWSConn(frames),
    )
    monkeypatch.setitem(sys.modules, "websocket", fake_module)


class TestWebsocketWait:

    def test_wait_ws_returns_job_completed_before_connection(self, monkeypatch):
        from tools._comfyui.client import ComfyUIClient
        import sys

        client = ComfyUIClient("http://comfy.test")
        _install_fake_websocket(monkeypatch, frames=[])
        monkeypatch.setattr(
            sys.modules["websocket"],
            "create_connection",
            lambda *a, **k: (_ for _ in ()).throw(
                AssertionError("completed history must avoid websocket connection")
            ),
        )
        monkeypatch.setattr(
            "tools._comfyui.client.requests.get",
            lambda *a, **k: type("R", (), {
                "raise_for_status": lambda self: None,
                "json": lambda self: {"done": {"outputs": {"9": {}}}},
            })(),
        )

        assert client.wait_ws("done", timeout=5) == {"outputs": {"9": {}}}

    def test_wait_ws_completes_on_executing_none_node(self, monkeypatch, tmp_path):
        from tools._comfyui.client import ComfyUIClient

        client = ComfyUIClient("http://comfy.test")
        progress_events = []
        frames = [
            json.dumps({"type": "progress", "data": {
                "value": 2, "max": 20, "prompt_id": "p1",
            }}),
            json.dumps({"type": "executing", "data": {
                "node": None, "prompt_id": "p1",
            }}),
        ]
        _install_fake_websocket(monkeypatch, frames)
        history_calls = iter(({}, {}, {"p1": {"outputs": {"9": {}}}}))
        monkeypatch.setattr(
            "tools._comfyui.client.requests.get",
            lambda *a, **k: type("R", (), {
                "raise_for_status": lambda self: None,
                "json": lambda self: next(history_calls),
            })(),
        )

        entry = client.wait_ws("p1", timeout=5, on_progress=progress_events.append)

        assert entry == {"outputs": {"9": {}}}
        assert progress_events == [{"value": 2, "max": 20, "prompt_id": "p1"}]

    def test_wait_ws_execution_error_raises_with_prompt_id(self, monkeypatch):
        from tools._comfyui.client import ComfyUIClient, ComfyUIError

        client = ComfyUIClient("http://comfy.test")
        frames = [
            json.dumps({"type": "execution_error", "data": {
                "prompt_id": "p2", "exception_message": "boom",
            }}),
        ]
        _install_fake_websocket(monkeypatch, frames)

        with pytest.raises(ComfyUIError) as excinfo:
            client.wait_ws("p2", timeout=5)

        assert excinfo.value.prompt_id == "p2"

    def test_wait_ws_ignores_other_prompts_on_shared_connection(self, monkeypatch):
        from tools._comfyui.client import ComfyUIClient

        client = ComfyUIClient("http://comfy.test")
        frames = [
            # Another job's event on the same client_id -- must not trigger completion.
            json.dumps({"type": "executing", "data": {
                "node": None, "prompt_id": "someone-elses-job",
            }}),
            json.dumps({"type": "executing", "data": {
                "node": None, "prompt_id": "p3",
            }}),
        ]
        _install_fake_websocket(monkeypatch, frames)
        monkeypatch.setattr(
            "tools._comfyui.client.requests.get",
            lambda *a, **k: type("R", (), {
                "raise_for_status": lambda self: None,
                "json": lambda self: {"p3": {"outputs": {}}},
            })(),
        )

        entry = client.wait_ws("p3", timeout=5)
        assert entry == {"outputs": {}}

    def test_wait_ws_timeout_raises_comfyuierror_with_prompt_id(self, monkeypatch):
        from tools._comfyui.client import ComfyUIClient, ComfyUIError

        client = ComfyUIClient("http://comfy.test")
        _install_fake_websocket(monkeypatch, frames=[])  # recv() always times out

        with pytest.raises(ComfyUIError) as excinfo:
            client.wait_ws("p4", timeout=0)

        assert excinfo.value.prompt_id == "p4"

    def test_wait_falls_back_to_poll_when_websocket_unavailable(self, monkeypatch):
        """No websocket-client installed (or any transport failure) must
        silently fall back to REST polling, not blow up the whole call."""
        from tools._comfyui.client import ComfyUIClient
        import sys

        client = ComfyUIClient("http://comfy.test")
        monkeypatch.delitem(sys.modules, "websocket", raising=False)
        monkeypatch.setattr(
            "builtins.__import__",
            _raise_on_websocket_import(__import__),
        )
        monkeypatch.setattr(
            client, "poll", lambda prompt_id, **kwargs: {"outputs": {"used": "poll"}}
        )

        entry = client._wait("p5", timeout=5, interval=5)
        assert entry == {"outputs": {"used": "poll"}}

    def test_wait_does_not_swallow_genuine_comfyuierror_from_websocket(self, monkeypatch):
        """A real execution error detected over the websocket must propagate,
        not be masked by a fallback-to-poll retry."""
        from tools._comfyui.client import ComfyUIClient, ComfyUIError

        client = ComfyUIClient("http://comfy.test")
        frames = [
            json.dumps({"type": "execution_error", "data": {
                "prompt_id": "p6", "exception_message": "bad node",
            }}),
        ]
        _install_fake_websocket(monkeypatch, frames)

        def fail_poll(prompt_id, **kwargs):
            raise AssertionError("poll() should not be called after a real ws error")

        monkeypatch.setattr(client, "poll", fail_poll)

        with pytest.raises(ComfyUIError) as excinfo:
            client._wait("p6", timeout=5, interval=5)
        assert excinfo.value.prompt_id == "p6"


def _raise_on_websocket_import(real_import):
    def _import(name, *args, **kwargs):
        if name == "websocket":
            raise ImportError("no module named websocket")
        return real_import(name, *args, **kwargs)
    return _import


# ------------------------------------------------------------------
# Model discovery (offline, no server needed)
# ------------------------------------------------------------------

class TestModelRequirements:

    def test_image_tool_has_required_models(self):
        from tools.graphics.comfyui_image import _REQUIRED_MODELS
        assert len(_REQUIRED_MODELS) > 0
        assert any("flux" in m.lower() for m in _REQUIRED_MODELS)

    def test_video_tool_has_required_models_i2v(self):
        from tools.video.comfyui_video import _REQUIRED_MODELS_I2V
        assert len(_REQUIRED_MODELS_I2V) > 0
        assert any("i2v" in m.lower() for m in _REQUIRED_MODELS_I2V)

    def test_video_tool_has_required_models_t2v(self):
        from tools.video.comfyui_video import _REQUIRED_MODELS_T2V
        assert len(_REQUIRED_MODELS_T2V) > 0
        assert any("t2v" in m.lower() for m in _REQUIRED_MODELS_T2V)

    def test_music_tool_has_required_models(self):
        from tools.audio.comfyui_music import _REQUIRED_MODELS
        assert len(_REQUIRED_MODELS) > 0
        assert any("ace_step" in m.lower() for m in _REQUIRED_MODELS)


# ------------------------------------------------------------------
# Custom workflow contract and provenance
# ------------------------------------------------------------------

class TestCustomWorkflowContract:

    def test_image_custom_workflow_uses_caller_output_node_and_provenance(self, tmp_path):
        tool = ComfyUIImage()
        tool._client.is_available = lambda: True
        seen = {}

        def fake_generate(workflow, output_node, dest, **kwargs):
            seen["workflow"] = workflow
            seen["output_node"] = output_node
            return [Path(dest)]

        tool._client.generate = fake_generate

        result = tool.execute({
            "prompt": "test",
            "workflow_json": json.dumps({"99": {"inputs": {}}}),
            "output_node": "99",
            "workflow_model": "custom-flux",
            "output_path": str(tmp_path / "image.png"),
        })

        assert result.success is True
        assert seen["output_node"] == "99"
        assert result.model == "custom-flux"
        assert result.data["model"] == "custom-flux"
        assert result.data["workflow_provenance"]["source"] == "user_supplied"
        assert result.data["workflow_provenance"]["output_node"] == "99"
        assert result.data["workflow_provenance"]["workflow_hash_sha256"]
        assert result.data["workflow_provenance"]["model_stack_source"] == (
            "unknown_custom_workflow"
        )

    def test_video_custom_workflow_uses_caller_output_node_and_provenance(self, tmp_path):
        tool = ComfyUIVideo()
        tool._client.is_available = lambda: True
        seen = {}

        def fake_generate(workflow, output_node, dest, **kwargs):
            seen["workflow"] = workflow
            seen["output_node"] = output_node
            return [Path(dest)]

        tool._client.generate = fake_generate

        result = tool.execute({
            "prompt": "test",
            "workflow_json": json.dumps({"42": {"inputs": {}}}),
            "output_node": "42",
            "workflow_model": "custom-wan",
            "output_path": str(tmp_path / "video.mp4"),
        })

        assert result.success is True
        assert seen["output_node"] == "42"
        assert result.model == "custom-wan"
        assert result.data["model"] == "custom-wan"
        assert result.data["workflow_provenance"]["source"] == "user_supplied"
        assert result.data["workflow_provenance"]["output_node"] == "42"
        assert result.data["workflow_provenance"]["workflow_hash_sha256"]
        assert result.data["workflow_provenance"]["model_stack_source"] == (
            "unknown_custom_workflow"
        )

    def test_video_custom_workflow_path_loads_utf8_and_uses_output_node(self, tmp_path):
        workflow = {
            "20": {
                "inputs": {"text": "\u955c\u5934\u7f13\u6162\u63a8\u8fdb"},
                "class_type": "SaveVideo",
            }
        }
        workflow_path = tmp_path / "workflow.json"
        workflow_path.write_text(
            json.dumps(workflow, ensure_ascii=False),
            encoding="utf-8",
        )

        tool = ComfyUIVideo()
        tool._client.is_available = lambda: True
        seen = {}

        def fake_generate(loaded_workflow, output_node, dest, **kwargs):
            seen["workflow"] = loaded_workflow
            seen["output_node"] = output_node
            return [Path(dest)]

        tool._client.generate = fake_generate

        result = tool.execute({
            "prompt": "test",
            "workflow_path": str(workflow_path),
            "output_node": "20",
            "workflow_model": "MiniMax-H3",
            "model_family": "minimax_h3_local",
            "output_path": str(tmp_path / "video.mp4"),
        })

        assert result.success is True
        assert seen == {"workflow": workflow, "output_node": "20"}
        assert result.data["workflow_provenance"]["workflow_path"] == str(workflow_path)
        assert result.data["workflow_provenance"]["output_node"] == "20"

    def test_custom_workflow_accepts_model_stack_provenance(self, tmp_path):
        tool = ComfyUIVideo()
        tool._client.is_available = lambda: True
        tool._client.generate = lambda workflow, output_node, dest, **kwargs: [Path(dest)]

        result = tool.execute({
            "prompt": "test",
            "workflow_json": json.dumps({"42": {"inputs": {}}}),
            "output_node": "42",
            "workflow_model_stack": [{"role": "lora", "name": "style.safetensors"}],
            "output_path": str(tmp_path / "video.mp4"),
        })

        provenance = result.data["workflow_provenance"]
        assert provenance["model_stack"] == [{"role": "lora", "name": "style.safetensors"}]
        assert provenance["model_stack_source"] == "caller_supplied"

    @staticmethod
    def _render_tiny_clip(workflow, output_node, dest, **kwargs):
        # 64x112, 13 frames at 24 fps: nothing like the WAN 832x480/81/16 defaults.
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "testsrc=size=64x112:rate=24",
                "-frames:v", "13", "-pix_fmt", "yuv420p", str(dest),
            ],
            check=True,
        )
        return [Path(dest)]

    @pytest.mark.skipif(
        not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
        reason="FFmpeg required",
    )
    def test_video_custom_workflow_reports_probed_output_metadata(self, tmp_path):
        tool = ComfyUIVideo()
        tool._client.is_available = lambda: True
        tool._client.generate = self._render_tiny_clip

        result = tool.execute({
            "prompt": "test",
            "model_family": "ltx_2.5_local",
            "workflow_json": json.dumps({"3": {"inputs": {}}}),
            "output_node": "3",
            "output_path": str(tmp_path / "clip.mp4"),
        })

        assert result.success is True
        assert result.data["metadata_source"] == "ffprobe"
        assert result.data["width"] == 64
        assert result.data["height"] == 112
        assert result.data["fps"] == 24
        assert result.data["num_frames"] == 13
        assert result.data["duration_seconds"] == pytest.approx(13 / 24, abs=0.01)
        assert "metadata_warning" not in result.data

    @pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg required")
    def test_video_metadata_falls_back_to_request_when_probe_fails(
        self, tmp_path, monkeypatch
    ):
        tool = ComfyUIVideo()
        tool._client.is_available = lambda: True
        tool._client.generate = self._render_tiny_clip
        monkeypatch.setattr("tools.video._shared.shutil.which", lambda name: None)

        result = tool.execute({
            "prompt": "test",
            "workflow_json": json.dumps({"3": {"inputs": {}}}),
            "output_node": "3",
            "num_frames": 49,
            "output_path": str(tmp_path / "clip.mp4"),
        })

        assert result.success is True
        assert result.data["metadata_source"] == "requested"
        assert "not the output file" in result.data["metadata_warning"]
        assert result.data["width"] == 832
        assert result.data["height"] == 480
        assert result.data["num_frames"] == 49
        assert result.data["fps"] == 16

    def test_video_timeout_surfaces_resumable_prompt_id(self, tmp_path):
        from tools._comfyui.client import ComfyUIError

        tool = ComfyUIVideo()
        tool._client.is_available = lambda: True

        def fake_generate(workflow, output_node, dest, **kwargs):
            raise ComfyUIError("Prompt timed-out-id did not complete within 5s", prompt_id="timed-out-id")

        tool._client.generate = fake_generate

        result = tool.execute({
            "prompt": "test",
            "workflow_json": json.dumps({"42": {"inputs": {}}}),
            "output_node": "42",
            "output_path": str(tmp_path / "video.mp4"),
            "timeout_seconds": 5,
        })

        assert result.success is False
        assert result.data["prompt_id"] == "timed-out-id"
        assert "resume_prompt_id" in result.error
        assert "timed-out-id" in result.error

    def test_video_passes_timeout_and_resume_prompt_id_through(self, tmp_path):
        tool = ComfyUIVideo()
        tool._client.is_available = lambda: True
        seen = {}

        def fake_generate(workflow, output_node, dest, **kwargs):
            seen.update(kwargs)
            return [Path(dest)]

        tool._client.generate = fake_generate

        result = tool.execute({
            "prompt": "test",
            "workflow_json": json.dumps({"42": {"inputs": {}}}),
            "output_node": "42",
            "output_path": str(tmp_path / "video.mp4"),
            "timeout_seconds": 7200,
            "resume_prompt_id": "already-running-id",
        })

        assert result.success is True
        assert seen["timeout"] == 7200
        assert seen["resume_prompt_id"] == "already-running-id"

    def test_video_default_timeout_is_generous_not_900s(self, tmp_path):
        tool = ComfyUIVideo()
        tool._client.is_available = lambda: True
        seen = {}

        def fake_generate(workflow, output_node, dest, **kwargs):
            seen.update(kwargs)
            return [Path(dest)]

        tool._client.generate = fake_generate

        tool.execute({
            "prompt": "test",
            "workflow_json": json.dumps({"42": {"inputs": {}}}),
            "output_node": "42",
            "output_path": str(tmp_path / "video.mp4"),
        })

        # Regression guard: the old hardcoded 900s timeout false-failed real
        # renders on modest local GPUs (observed ~1360-1630s for non-accelerated
        # custom Wan 1.3B workflows at 832x480/81-97 frames).
        assert seen["timeout"] > 900

    def test_image_missing_models_are_structured(self):
        tool = ComfyUIImage()
        tool._client.is_available = lambda: True
        tool._client.check_models = lambda required: (
            [],
            ["flux2-vae.safetensors"],
        )

        result = tool.execute({"prompt": "test"})

        assert result.success is False
        assert result.data["provider"] == "comfyui"
        assert result.data["missing_models"][0]["name"] == "flux2-vae.safetensors"
        assert result.data["missing_models"][0]["destination_hint"] == "ComfyUI/models/vae/"
        assert result.data["missing_models"][0]["download_url"]

    def test_video_missing_models_are_structured(self):
        tool = ComfyUIVideo()
        tool._client.is_available = lambda: True
        tool._client.check_models = lambda required: (
            [],
            ["wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors"],
        )

        result = tool.execute({"prompt": "test", "operation": "text_to_video"})

        assert result.success is False
        assert result.data["operation"] == "text_to_video"
        assert result.data["missing_models"][0]["role"] == "diffusion_model_high_noise"
        assert result.data["missing_models"][0]["download_url"]

    def test_bundled_workflow_provenance_records_hash_and_stack(self, tmp_path):
        tool = ComfyUIImage()
        tool._client.is_available = lambda: True
        tool._client.check_models = lambda required: (list(required), [])
        tool._client.generate = lambda workflow, output_node, dest, **kwargs: [Path(dest)]

        result = tool.execute({
            "prompt": "test",
            "output_path": str(tmp_path / "image.png"),
        })

        provenance = result.data["workflow_provenance"]
        assert provenance["source"] == "bundled"
        assert provenance["workflow_hash_sha256"]
        assert any(item["role"] == "vae" for item in provenance["model_stack"])


class TestComfyUIMusic:

    def test_capability_and_provider(self):
        tool = ComfyUIMusic()
        assert tool.capability == "music_generation"
        assert tool.provider == "comfyui"

    def test_bundled_path_requires_no_workflow_json_or_output_node(self, tmp_path):
        """Without workflow_json/workflow_path it should attempt the bundled
        ACE-Step workflow, not demand a custom one."""
        tool = ComfyUIMusic()
        tool._client.is_available = lambda: True
        tool._client.check_models = lambda required: (list(required), [])
        tool._client.generate = lambda workflow, output_node, dest, **kwargs: [Path(dest)]

        result = tool.execute({
            "prompt": "ambient pad",
            "output_path": str(tmp_path / "music.mp3"),
        })

        assert result.success is True
        assert result.data["workflow_provenance"]["source"] == "bundled"

    def test_custom_workflow_without_output_node_errors(self):
        tool = ComfyUIMusic()
        tool._client.is_available = lambda: True

        result = tool.execute({
            "prompt": "ambient pad",
            "workflow_json": json.dumps({"9": {"inputs": {}}}),
        })

        assert result.success is False
        assert "output_node" in result.error

    def test_bundled_missing_models_returns_structured_payload(self):
        tool = ComfyUIMusic()
        tool._client.is_available = lambda: True
        tool._client.check_models = lambda required: ([], list(required))

        result = tool.execute({"prompt": "ambient pad"})

        assert result.success is False
        assert result.data["missing_models"][0]["name"] == "ace_step_v1_3.5b.safetensors"
        assert result.data["missing_models"][0]["download_url"]

    def test_bundled_generation_patches_tags_lyrics_and_seed(self, tmp_path):
        tool = ComfyUIMusic()
        tool._client.is_available = lambda: True
        tool._client.check_models = lambda required: (list(required), [])
        seen = {}

        def fake_generate(workflow, output_node, dest, **kwargs):
            seen["workflow"] = workflow
            seen["output_node"] = output_node
            return [Path(dest)]

        tool._client.generate = fake_generate

        result = tool.execute({
            "prompt": "lofi hip hop, chill, rain sounds",
            "lyrics": "[verse]\nquiet streets",
            "duration_seconds": 45,
            "seed": 777,
            "output_path": str(tmp_path / "music.mp3"),
        })

        assert result.success is True
        assert seen["output_node"] == "10"
        assert seen["workflow"]["2"]["inputs"]["tags"] == "lofi hip hop, chill, rain sounds"
        assert seen["workflow"]["2"]["inputs"]["lyrics"] == "[verse]\nquiet streets"
        assert seen["workflow"]["4"]["inputs"]["seconds"] == 45
        assert seen["workflow"]["8"]["inputs"]["seed"] == 777
        assert result.data["model"] == "ace-step-v1-3.5b"

    def test_bundled_generation_preserves_seed_zero(self, tmp_path):
        tool = ComfyUIMusic()
        tool._client.is_available = lambda: True
        tool._client.check_models = lambda required: (list(required), [])
        seen = {}

        def fake_generate(workflow, output_node, dest, **kwargs):
            seen["seed"] = workflow["8"]["inputs"]["seed"]
            return [Path(dest)]

        tool._client.generate = fake_generate
        result = tool.execute({
            "prompt": "deterministic test",
            "seed": 0,
            "output_path": str(tmp_path / "music.mp3"),
        })

        assert result.success is True
        assert result.seed == 0
        assert seen["seed"] == 0

    def test_get_status_degraded_when_model_missing(self):
        tool = ComfyUIMusic()
        tool._client.is_available = lambda: True
        tool._client.check_models = lambda required: ([], list(required))
        assert tool.get_status() == ToolStatus.DEGRADED

    def test_unavailable_server_reports_unavailable_reason(self):
        tool = ComfyUIMusic()
        tool._client.is_available = lambda: False
        tool._client.unavailable_reason = lambda: "no server here"

        result = tool.execute({
            "prompt": "ambient pad",
            "workflow_json": json.dumps({"9": {"inputs": {}}}),
            "output_node": "9",
        })

        assert result.success is False
        assert result.error == "no server here"

    def test_successful_generation_returns_provenance_and_duration(self, tmp_path, monkeypatch):
        tool = ComfyUIMusic()
        tool._client.is_available = lambda: True

        dest_file = tmp_path / "music.mp3"

        def fake_generate(workflow, output_node, dest, **kwargs):
            Path(dest).write_bytes(b"fake-audio-bytes")
            return [Path(dest)]

        tool._client.generate = fake_generate
        monkeypatch.setattr("shutil.which", lambda name: None)  # no ffprobe in test env

        result = tool.execute({
            "prompt": "upbeat synthwave",
            "workflow_json": json.dumps({"9": {"inputs": {}}}),
            "output_node": "9",
            "output_path": str(dest_file),
            "workflow_name": "my-ace-step-graph",
            "workflow_model": "ace-step-v1-3.5b",
        })

        assert result.success is True
        assert result.data["provider"] == "comfyui"
        assert result.data["model"] == "ace-step-v1-3.5b"
        assert result.data["output"] == str(dest_file)
        assert result.data["format"] == "mp3"
        assert result.data["duration_seconds"] is None  # ffprobe unavailable
        provenance = result.data["workflow_provenance"]
        assert provenance["source"] == "user_supplied"
        assert provenance["output_node"] == "9"
        assert provenance["workflow_hash_sha256"]

    def test_timeout_surfaces_resumable_prompt_id(self, tmp_path):
        from tools._comfyui.client import ComfyUIError

        tool = ComfyUIMusic()
        tool._client.is_available = lambda: True

        def fake_generate(workflow, output_node, dest, **kwargs):
            raise ComfyUIError("timed out", prompt_id="music-prompt-id")

        tool._client.generate = fake_generate

        result = tool.execute({
            "prompt": "ambient pad",
            "workflow_json": json.dumps({"9": {"inputs": {}}}),
            "output_node": "9",
            "output_path": str(tmp_path / "music.mp3"),
        })

        assert result.success is False
        assert result.data["prompt_id"] == "music-prompt-id"
        assert "resume_prompt_id" in result.error

    def test_passes_timeout_and_resume_prompt_id_through(self, tmp_path):
        tool = ComfyUIMusic()
        tool._client.is_available = lambda: True
        seen = {}

        def fake_generate(workflow, output_node, dest, **kwargs):
            seen.update(kwargs)
            return [Path(dest)]

        tool._client.generate = fake_generate

        tool.execute({
            "prompt": "ambient pad",
            "workflow_json": json.dumps({"9": {"inputs": {}}}),
            "output_node": "9",
            "output_path": str(tmp_path / "music.mp3"),
            "timeout_seconds": 3600,
            "resume_prompt_id": "already-running-id",
        })

        assert seen["timeout"] == 3600
        assert seen["resume_prompt_id"] == "already-running-id"

    def test_registry_discovers_comfyui_music_under_music_generation(self):
        registry = ToolRegistry()
        tool = ComfyUIMusic()
        registry.register(tool)
        registry._discovered_packages.add("tools")

        by_capability = registry.get_by_capability("music_generation")
        assert any(t.name == "comfyui_music" for t in by_capability)

    def test_uses_music_capability_env_var_for_multi_server(self, monkeypatch):
        monkeypatch.delenv("COMFYUI_SERVER_URL", raising=False)
        monkeypatch.setenv("COMFYUI_MUSIC_SERVER_URL", "http://music-gpu:8188")
        tool = ComfyUIMusic()
        assert tool._client.server_url == "http://music-gpu:8188"


class TestComfyUISetupOffer:

    def test_provider_menu_summary_includes_structured_setup_offer(self):
        registry = ToolRegistry()
        tool = ComfyUIImage()
        tool._client.is_available = lambda: False
        registry.register(tool)
        registry._discovered_packages.add("tools")

        summary = registry.provider_menu_summary()

        offer = summary["setup_offers"][0]
        assert offer["tool"] == "comfyui_image"
        assert offer["env_var"] == "COMFYUI_SERVER_URL"
        assert offer["default_url"] == "http://localhost:8188"
        assert offer["health_check"] == "GET /system_stats"


# ------------------------------------------------------------------
# Operation-specific video readiness
# ------------------------------------------------------------------

class TestVideoOperationReadiness:

    def test_video_tool_reports_partial_operation_readiness(self):
        from tools.video.comfyui_video import _REQUIRED_MODELS_I2V, _REQUIRED_MODELS_T2V

        tool = ComfyUIVideo()
        tool._client.is_available = lambda: True

        def fake_check_models(required):
            if required == _REQUIRED_MODELS_T2V:
                return list(required), []
            if required == _REQUIRED_MODELS_I2V:
                return [], list(required)
            return [], list(required)

        tool._client.check_models = fake_check_models

        assert tool.get_status() == ToolStatus.AVAILABLE
        assert tool.is_operation_available("text_to_video") is True
        assert tool.is_operation_available("image_to_video") is False
        assert tool.operation_statuses() == {
            "text_to_video": "available",
            "image_to_video": "degraded",
        }

    def test_video_selector_filters_operation_unready_tools(self):
        class PartialVideoTool(BaseTool):
            name = "partial_video"
            capability = "video_generation"
            provider = "partial"
            supports = {"image_to_video": True}
            input_schema = {"type": "object", "properties": {}}

            def is_operation_available(self, operation):
                return operation == "text_to_video"

            def execute(self, inputs):
                raise AssertionError("not used")

        selector = VideoSelector()
        candidates = [PartialVideoTool()]

        assert selector._filter_candidates(
            {"operation": "image_to_video"}, candidates
        ) == []

    def test_video_selector_rank_uses_target_operation_for_readiness(self):
        class PartialVideoTool(BaseTool):
            name = "partial_video"
            capability = "video_generation"
            provider = "partial"
            supports = {"image_to_video": True}
            input_schema = {"type": "object", "properties": {}}

            def is_operation_available(self, operation):
                return operation == "text_to_video"

            def execute(self, inputs):
                raise AssertionError("not used")

        selector = VideoSelector()
        candidates = [PartialVideoTool()]
        rank_inputs = selector._rank_inputs({
            "operation": "rank",
            "target_operation": "image_to_video",
        })

        assert rank_inputs["operation"] == "image_to_video"
        assert selector._filter_candidates(rank_inputs, candidates) == []


# ------------------------------------------------------------------
# Custom-workflow selector eligibility
# ------------------------------------------------------------------

class _DegradedComfyVideo(BaseTool):
    """Server reachable, but bundled WAN models missing -> DEGRADED, no
    operation ready. Stands in for comfyui_video on a low-VRAM box."""

    name = "comfyui_video"
    capability = "video_generation"
    provider = "comfyui"
    supports = {"custom_workflow": True, "image_to_video": True}
    input_schema = {"type": "object", "properties": {"workflow_json": {"type": "string"}}}

    def get_status(self):
        return ToolStatus.DEGRADED

    def is_operation_available(self, operation):
        return False

    def execute(self, inputs):
        raise AssertionError("not used")


class _DegradedComfyImage(BaseTool):
    name = "comfyui_image"
    capability = "image_generation"
    provider = "comfyui"
    supports = {"custom_workflow": True}
    input_schema = {"type": "object", "properties": {"workflow_json": {"type": "string"}}}

    def get_status(self):
        return ToolStatus.DEGRADED

    def execute(self, inputs):
        raise AssertionError("not used")


class TestCustomWorkflowSelectorEligibility:

    def test_video_selector_passes_degraded_tool_for_custom_workflow(self):
        selector = VideoSelector()
        candidates = [_DegradedComfyVideo()]
        inputs = {
            "prompt": "x",
            "operation": "text_to_video",
            "workflow_json": "{}",
            "output_node": "14",
        }
        # Without the custom-workflow path this DEGRADED, operation-unready tool
        # would be filtered out; with it, it is eligible and selectable.
        filtered = selector._filter_candidates(inputs, candidates)
        assert [t.name for t in filtered] == ["comfyui_video"]
        assert selector._tool_selectable(candidates[0], inputs) is True

    def test_video_selector_custom_workflow_requires_output_node(self):
        selector = VideoSelector()
        candidates = [_DegradedComfyVideo()]
        inputs = {"prompt": "x", "operation": "text_to_video", "workflow_json": "{}"}
        # output_node missing -> not eligible -> filtered out.
        assert selector._filter_candidates(inputs, candidates) == []
        assert selector._tool_selectable(candidates[0], inputs) is False

    def test_video_selector_custom_workflow_needs_server(self):
        class _OfflineComfyVideo(_DegradedComfyVideo):
            def get_status(self):
                return ToolStatus.UNAVAILABLE

        selector = VideoSelector()
        candidates = [_OfflineComfyVideo()]
        inputs = {
            "prompt": "x",
            "operation": "text_to_video",
            "workflow_json": "{}",
            "output_node": "14",
        }
        assert selector._filter_candidates(inputs, candidates) == []

    def test_image_selector_passes_degraded_tool_for_custom_workflow(self):
        selector = ImageSelector()
        candidates = [_DegradedComfyImage()]
        inputs = {"prompt": "x", "workflow_json": "{}", "output_node": "13"}
        filtered = selector._filter_candidates(inputs, candidates)
        assert [t.name for t in filtered] == ["comfyui_image"]
        assert selector._tool_selectable(candidates[0], inputs) is True

    def test_image_selector_custom_workflow_requires_output_node(self):
        selector = ImageSelector()
        candidates = [_DegradedComfyImage()]
        inputs = {"prompt": "x", "workflow_json": "{}"}
        assert selector._filter_candidates(inputs, candidates) == []
        assert selector._tool_selectable(candidates[0], inputs) is False

    def test_selector_schemas_expose_custom_workflow_inputs(self):
        for selector in (VideoSelector(), ImageSelector()):
            props = selector.input_schema["properties"]
            for field in (
                "workflow_json",
                "workflow_path",
                "output_node",
                "workflow_name",
                "workflow_model",
                "workflow_model_stack",
            ):
                assert field in props, f"{selector.name} missing {field}"


class TestCompactExecutionError:
    """Issue #615: surface one actionable line instead of raw message dumps."""

    _EXEC_ERROR_MESSAGES = [
        "execution_interrupt",
        [
            "execution_error",
            {
                "prompt_id": "abc",
                "node_id": "3",
                "node_type": "KSampler",
                "exception_type": "ValueError",
                "exception_message": "expected float tensor\n<hundreds of lines of latent tensor repr>",
                "traceback": ["tb line 1", "tb line 2"],
            },
        ],
    ]

    def test_extracts_node_type_and_first_line(self):
        from tools._comfyui.client import compact_execution_error

        text = compact_execution_error(self._EXEC_ERROR_MESSAGES)
        assert text == "KSampler: ValueError: expected float tensor"
        assert "latent tensor repr" not in text

    def test_falls_back_to_node_id_when_node_type_missing(self):
        from tools._comfyui.client import compact_execution_error

        msgs = [["execution_error", {"node_id": "7", "exception_message": "boom"}]]
        assert compact_execution_error(msgs) == "7: Error: boom"

    def test_truncates_at_limit(self):
        from tools._comfyui.client import compact_execution_error

        msgs = [["execution_error", {"node_type": "N", "exception_message": "x" * 5000}]]
        assert len(compact_execution_error(msgs)) == 1500
        assert len(compact_execution_error(msgs, limit=50)) == 50

    def test_non_exec_error_payloads_json_fallback(self):
        from tools._comfyui.client import compact_execution_error

        assert compact_execution_error("plain string") == "plain string"
        text = compact_execution_error([["other_event", {"k": "v"}]])
        assert "other_event" in text

    def test_history_entry_raises_compact_error_with_prompt_id(self, monkeypatch):
        from tools._comfyui import client as client_module
        from tools._comfyui.client import ComfyUIClient, ComfyUIError

        class FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "abc": {
                        "status": {
                            "status_str": "error",
                            "messages": TestCompactExecutionError._EXEC_ERROR_MESSAGES,
                        }
                    }
                }

        monkeypatch.setattr(
            "tools._comfyui.client.requests.get", lambda *a, **k: FakeResponse()
        )
        c = ComfyUIClient("http://localhost:8188")
        with pytest.raises(ComfyUIError) as exc_info:
            c._history_entry("abc")
        assert exc_info.value.prompt_id == "abc"
        assert "KSampler: ValueError: expected float tensor" in str(exc_info.value)
        assert "latent tensor repr" not in str(exc_info.value)


class TestComfyUITiming:
    """Issue #617: split queue / execution / download instead of wall time."""

    _ENTRY = {
        "status": {
            "messages": [
                ["execution_start", {"timestamp": 1000.0}],
                ["execution_cached", {"nodes": ["1"]}],
                ["execution_success", {"timestamp": 1042.5}],
            ]
        },
        "outputs": {
            "9": {"images": [{"filename": "out.mp4", "subfolder": "", "type": "output"}]}
        },
    }

    def test_history_execution_seconds_from_server_timestamps(self):
        from tools._comfyui.client import history_execution_seconds

        assert history_execution_seconds(self._ENTRY) == 42.5

    def test_history_execution_seconds_normalizes_milliseconds(self):
        from tools._comfyui.client import history_execution_seconds

        entry = {
            "status": {
                "messages": [
                    ["execution_start", {"timestamp": 1700000000000}],
                    ["execution_success", {"timestamp": 1700000007500}],
                ]
            }
        }
        assert history_execution_seconds(entry) == 7.5

    def test_history_execution_seconds_missing_or_negative(self):
        from tools._comfyui.client import history_execution_seconds

        assert history_execution_seconds({"status": {"messages": []}}) is None
        assert history_execution_seconds({}) is None
        entry = {
            "status": {
                "messages": [
                    ["execution_start", {"timestamp": 200.0}],
                    ["execution_success", {"timestamp": 100.0}],
                ]
            }
        }
        assert history_execution_seconds(entry) is None

    def test_generate_populates_last_timing(self, tmp_path):
        from tools._comfyui.client import ComfyUIClient

        client = ComfyUIClient("http://localhost:8188")
        client.submit = lambda workflow: "prompt-1"
        client._wait = lambda prompt_id, **kw: dict(self._ENTRY)
        client.download = lambda *a, **k: None

        dest = tmp_path / "out.mp4"
        paths = client.generate(
            {"1": {}}, output_node="9", dest=dest, timeout=5, interval=1
        )
        assert paths == [dest]
        timing = client.last_timing
        assert timing is not None
        assert timing["prompt_id"] == "prompt-1"
        assert timing["comfy_prompt_exec_s"] == 42.5
        assert timing["timing_source"] == "history_messages"
        for key in ("submit_s", "client_queue_and_poll_s", "download_s"):
            assert isinstance(timing[key], float) and timing[key] >= 0

    def test_generate_last_timing_without_history_timestamps(self, tmp_path):
        from tools._comfyui.client import ComfyUIClient

        client = ComfyUIClient("http://localhost:8188")
        client.submit = lambda workflow: "prompt-2"
        client._wait = lambda prompt_id, **kw: {
            "status": {},
            "outputs": {"9": {"images": [{"filename": "o.mp4", "subfolder": "", "type": "output"}]}},
        }
        client.download = lambda *a, **k: None

        client.generate({"1": {}}, output_node="9", dest=tmp_path / "o.mp4")
        assert client.last_timing["comfy_prompt_exec_s"] is None
        assert client.last_timing["timing_source"] == "poll_wall"

    def test_video_result_surfaces_timing_split(self, tmp_path):
        from tools.video.comfyui_video import ComfyUIVideo

        tool = ComfyUIVideo()
        tool._client.is_available = lambda: True
        tool._client.check_models = lambda required: (list(required), [])

        def fake_generate(workflow, output_node, dest, **kwargs):
            Path(dest).write_bytes(b"mp4")
            tool._client.last_timing = {
                "prompt_id": "p",
                "submit_s": 0.1,
                "client_queue_and_poll_s": 30.0,
                "comfy_prompt_exec_s": 120.0,
                "download_s": 1.2,
                "poll_interval_s": 10,
                "timing_source": "history_messages",
            }
            return [Path(dest)]

        tool._client.generate = fake_generate

        result = tool.execute({
            "prompt": "test",
            "workflow_json": json.dumps({"42": {"inputs": {}}}),
            "output_node": "42",
            "output_path": str(tmp_path / "video.mp4"),
        })
        assert result.success is True
        timing = result.data["timing"]
        assert timing["comfy_prompt_exec_s"] == 120.0
        assert timing["client_queue_and_poll_s"] == 30.0
        assert timing["wall_s"] >= timing["client_overhead_s"] >= 0


class TestComfyUIClientProxyAndCache:

    def test_private_and_loopback_urls_bypass_env_proxy(self):
        from tools._comfyui.client import _is_private_or_loopback_url

        assert _is_private_or_loopback_url("http://localhost:8188") is True
        assert _is_private_or_loopback_url("http://127.0.0.1:8188") is True
        assert _is_private_or_loopback_url("http://10.10.10.2:8197") is True
        assert _is_private_or_loopback_url("http://192.168.1.50:8188") is True
        assert _is_private_or_loopback_url("https://comfy.example.com") is False

    def test_probe_cache_deduplicates_repeated_status_checks(self, monkeypatch):
        from tools._comfyui.client import ComfyUIClient

        calls = {"count": 0}

        def fake_get(url, timeout=None):
            calls["count"] += 1
            return type("R", (), {
                "status_code": 200,
                "raise_for_status": lambda self: None,
                "json": lambda self: {},
            })()

        monkeypatch.setattr("tools._comfyui.client.requests.get", fake_get)
        client = ComfyUIClient("http://10.10.10.2:8197")
        assert client.is_available() is True
        assert client.is_available() is True
        assert calls["count"] == 1

        # Changing server_url invalidates the cached probe immediately.
        client.server_url = "http://10.10.10.3:8197"
        assert client.is_available() is True
        assert calls["count"] == 2


class TestMinimaxH3LocalTools:

    def test_h3_workflows_have_templated_nodes(self):
        with open(WORKFLOW_DIR / "minimax-h3-image-t2i.json", encoding="utf-8") as f:
            img_w = json.load(f)
        assert img_w["5"]["class_type"] == "MiniMaxH3ImageConditioning"
        assert img_w["7"]["class_type"] == "KSampler"
        assert img_w["9"]["class_type"] == "SaveImage"

        with open(WORKFLOW_DIR / "minimax-h3-ref2va-209.json", encoding="utf-8") as f:
            vid_w = json.load(f)
        assert vid_w["r2_8"]["class_type"] == "MiniMaxH3ReferenceToVideo"
        assert vid_w["r2_8"]["inputs"]["length"] == 209
        assert vid_w["r2_12"]["class_type"] == "RandomNoise"
        assert vid_w["r2_18"]["class_type"] == "LoadImage"
        assert vid_w["r2_15"]["class_type"] == "VAEDecodeAudio"
        assert vid_w["r2_17"]["class_type"] == "SaveVideo"

    def test_h3_video_operation_readiness_excludes_text_to_video(self):
        tool = MinimaxH3LocalVideo()
        tool._client.is_available = lambda: True
        tool._client.check_models = lambda required: (list(required), [])
        tool._client.check_nodes = lambda required: (list(required), [])

        assert tool.get_status() == ToolStatus.AVAILABLE
        assert tool.is_operation_available("text_to_video") is False
        assert tool.is_operation_available("image_to_video") is True
        assert tool.is_operation_available("reference_to_video") is True

    def test_h3_video_degraded_when_custom_nodes_missing(self):
        tool = MinimaxH3LocalVideo()
        tool._client.is_available = lambda: True
        tool._client.check_models = lambda required: (list(required), [])
        tool._client.check_nodes = lambda required: ([], ["MiniMaxH3ReferenceToVideo"])

        assert tool.get_status() == ToolStatus.DEGRADED
        assert tool.is_operation_available("image_to_video") is False

    def test_h3_video_enforces_fixed_recipe_on_selector_hints(self, tmp_path):
        ref = tmp_path / "ref.png"
        ref.write_bytes(b"png")
        tool = MinimaxH3LocalVideo()

        assert tool.execute({"prompt": "x", "operation": "text_to_video"}).success is False

        # In auto mode, unsupported aspect ratios, durations > 15.083s, and off-grid lengths fail fast
        bad_square = tool.execute({
            "prompt": "x", "reference_image_path": str(ref), "aspect_ratio": "1:1"
        })
        assert bad_square.success is False
        assert "1024x576" in bad_square.error and "576x1024" in bad_square.error

        bad_offgrid = tool.execute({
            "prompt": "x", "reference_image_path": str(ref), "length": 100
        })
        assert bad_offgrid.success is False
        assert "5 + 17k" in bad_offgrid.error

        # When pinning recipe='ref2va-209', 9:16, non-209 duration, and >1 ref image still fail fast
        bad_ratio = tool.execute({
            "prompt": "x",
            "recipe": "ref2va-209",
            "reference_image_path": str(ref),
            "aspect_ratio": "9:16",
        })
        assert bad_ratio.success is False
        assert "1024x576" in bad_ratio.error

        bad_dur = tool.execute({
            "prompt": "x",
            "recipe": "ref2va-209",
            "reference_image_path": str(ref),
            "duration": "5",
        })
        assert bad_dur.success is False
        assert "209 frames" in bad_dur.error

        bad_multi = tool.execute({
            "prompt": "x",
            "recipe": "ref2va-209",
            "reference_image_paths": [str(ref), str(ref)],
        })
        assert bad_multi.success is False
        assert "1 image" in bad_multi.error

    def test_h3_image_multi_reference_edit_wires_dotted_autogrow_slots(self, tmp_path):
        from PIL import Image

        ref1 = tmp_path / "r1.png"
        ref2 = tmp_path / "r2.png"
        Image.new("RGB", (64, 64), "red").save(ref1)
        Image.new("RGB", (64, 64), "blue").save(ref2)
        out_path = tmp_path / "edit_out.png"

        tool = MinimaxH3LocalImage()
        tool._client.is_available = lambda: True
        tool._client.ensure_running = lambda **kw: True
        tool._client.check_models = lambda required: (list(required), [])
        tool._client.check_nodes = lambda required: (list(required), [])
        uploaded = []
        tool._client.upload_image = lambda p, *a: uploaded.append(Path(p).name) or f"srv_{Path(p).name}"
        seen = {}

        def fake_generate(workflow, output_node, dest, **kw):
            seen["workflow"] = workflow
            Image.new("RGB", (1024, 576)).save(dest)
            return [Path(dest)]

        tool._client.generate = fake_generate
        assert tool.accepts_image_input({"image_paths": [str(ref1), str(ref2)]}) is True

        # Out-of-bounds <Picture 3> with 2 refs fails fast
        bad_label = tool.execute({
            "prompt": "Combine <Picture 1> and <Picture 3>",
            "image_paths": [str(ref1), str(ref2)],
            "output_path": str(out_path),
        })
        assert bad_label.success is False
        assert "[3]" in bad_label.error

        res = tool.execute({
            "prompt": "Place <Picture 1> inside <Picture 2>",
            "image_paths": [str(ref1), str(ref2)],
            "output_path": str(out_path),
            "seed": 99,
        })
        assert res.success is True, res.error
        assert res.data["operation"] == "image_to_image"
        assert res.data["reference_count"] == 2
        cond_inputs = seen["workflow"]["5"]["inputs"]
        assert cond_inputs["images.image_1"] == ["reference1", 0]
        assert cond_inputs["images.image_2"] == ["reference2", 0]
        assert seen["workflow"]["reference1"]["inputs"]["image"] == "srv_r1.png"
        assert seen["workflow"]["reference2"]["inputs"]["image"] == "srv_r2.png"

    def test_h3_video_multi_recipe_routing_and_video_refs(self, tmp_path, monkeypatch):
        ref1 = tmp_path / "a.png"
        ref2 = tmp_path / "b.png"
        vref = tmp_path / "motion.mp4"
        ref1.write_bytes(b"png1")
        ref2.write_bytes(b"png2")
        vref.write_bytes(b"mp4")

        tool = MinimaxH3LocalVideo()
        tool._client.is_available = lambda: True
        tool._client.ensure_running = lambda **kw: True
        tool._client.check_models = lambda required: (list(required), [])
        tool._client.check_nodes = lambda required: (list(required), [])
        tool._client.upload_image = lambda p, *a: f"up_{Path(p).name}"
        tool._client.upload_video = lambda p, *a: f"vid_{Path(p).name}"
        monkeypatch.setattr(tool, "_has_audio_stream", lambda p: True)

        captured = []

        def fake_generate(workflow, output_node, dest, **kw):
            captured.append((output_node, workflow))
            Path(dest).write_bytes(b"mp4")
            return [Path(dest)]

        tool._client.generate = fake_generate

        # 1) 9:16 single-ref at ~5s -> auto routes to sol-attn-portrait-124
        monkeypatch.setattr(
            "tools.video.minimax_h3_local_video.probe_output",
            lambda p: {"video_width": 576, "video_height": 1024, "duration_seconds": 5.167},
        )
        r_portrait = tool.execute({
            "prompt": "Portrait shot of <Picture 1> smiling; <d>[Chinese] 你好。</d>",
            "reference_image_path": str(ref1),
            "aspect_ratio": "9:16",
            "duration": 5.0,
            "output_path": str(tmp_path / "p.mp4"),
            "seed": 11,
        })
        assert r_portrait.success is True, r_portrait.error
        assert r_portrait.data["recipe"] == "sol-attn-portrait-124"
        assert r_portrait.data["num_frames"] == 124
        assert captured[-1][1]["r2_sparse"]["inputs"]["selection"] == "sol-attn"

        # 2) visible_actors=2 at 16:9 124f single composite ref -> auto routes to omniref-vsa-124 when installed
        monkeypatch.setattr(
            "tools.video.minimax_h3_local_video.probe_output",
            lambda p: {"video_width": 1024, "video_height": 576, "duration_seconds": 5.167},
        )
        r_omni = tool.execute({
            "prompt": "Two-shot from composite <Picture 1> talking in rain.",
            "reference_image_path": str(ref1),
            "visible_actors": 2,
            "length": 124,
            "output_path": str(tmp_path / "omni.mp4"),
            "seed": 12,
        })
        assert r_omni.success is True, r_omni.error
        assert r_omni.data["recipe"] == "omniref-vsa-124"

        # 3) Short-tier 56 frames + multi-image + motion reference video -> routes to multi-ref-turbo
        monkeypatch.setattr(
            "tools.video.minimax_h3_local_video.probe_output",
            lambda p: {"video_width": 1024, "video_height": 576, "duration_seconds": 2.333},
        )
        r_multi = tool.execute({
            "prompt": "<Picture 1> and <Picture 2> follow camera motion of <Video 1>.",
            "reference_image_paths": [str(ref1), str(ref2)],
            "reference_video_paths": [str(vref)],
            "length": 56,
            "output_path": str(tmp_path / "multi.mp4"),
            "seed": 13,
        })
        assert r_multi.success is True, r_multi.error
        assert r_multi.data["recipe"] == "multi-ref-turbo"
        assert r_multi.data["frame_tier"] == "measured-short"
        wf_multi = captured[-1][1]
        assert wf_multi["r2_8"]["inputs"]["length"] == 56
        assert wf_multi["r2_8"]["inputs"]["ref_videos.ref_video_0"] == ["h3_ref_video_0_components", 0]

        # 4) Close-up framing lock (lock_framing=True) -> auto routes to i2va-firstframe with first+last frame
        monkeypatch.setattr(
            "tools.video.minimax_h3_local_video.probe_output",
            lambda p: {"video_width": 576, "video_height": 1024, "duration_seconds": 5.167},
        )
        r_i2va = tool.execute({
            "prompt": (
                "subject_definitions:\n<Picture 1> is the first frame at 0.00 seconds.\n"
                "summary:\nLocked close-up.\n"
                "retention_analysis:\n<Picture 1>: fully_preserved.\n"
                "detailed_description:\nCamera: Locked tripod.\n"
                "overall_soundscape:\nQuiet room tone, no speech.\n"
                "non_diegetic_music:\nnone"
            ),
            "reference_image_path": str(ref1),
            "aspect_ratio": "9:16",
            "lock_framing": True,
            "actor_count_lock": 1,
            "spatial_layout": "Desk screen-left, rainy window screen-right, 180-deg axis along wall.",
            "output_path": str(tmp_path / "i2va_locked.mp4"),
            "seed": 14,
        })
        assert r_i2va.success is True, r_i2va.error
        assert r_i2va.data["recipe"] == "i2va-firstframe"
        wf_i2va = captured[-1][1]
        assert wf_i2va["r2_8"]["class_type"] == "MiniMaxH3ImageToVideo"
        assert wf_i2va["r2_8"]["inputs"]["first_frame"] == ["r2_keyframe", 0]
        assert wf_i2va["r2_8"]["inputs"]["last_frame"] == ["r2_keyframe", 0]
        assert "EXACT 1 CHARACTERS — NO DUPLICATES." in wf_i2va["r2_8"]["inputs"]["prompt"]
        assert "Spatial layout: Desk screen-left" in wf_i2va["r2_8"]["inputs"]["prompt"]

    def test_supervisor_ensure_running_and_seedvr2_upscale(self, tmp_path, monkeypatch):
        from tools._comfyui.client import ComfyUIClient
        from tools.enhancement.seedvr2_local_upscale import SeedVR2LocalUpscale

        monkeypatch.setenv("COMFYUI_SUPERVISOR_URL", "http://10.10.10.2:8300")
        posted = {}

        def fake_post(url, json=None, timeout=None, **kw):
            posted["url"] = url
            posted["json"] = json
            return type("Resp", (), {
                "status_code": 200,
                "raise_for_status": lambda self: None,
                "json": lambda self: {"ready": True},
            })()

        client = ComfyUIClient("http://10.10.10.2:8198")
        calls = {"avail": 0}
        client.is_available = lambda: (calls.__setitem__("avail", calls["avail"] + 1) or calls["avail"] > 1)
        monkeypatch.setattr("tools._comfyui.client.requests.post", fake_post)
        assert client.ensure_running(timeout_sec=90) is True
        assert posted["url"] == "http://10.10.10.2:8300/ensure"
        assert posted["json"]["port"] == 8198
        assert posted["json"]["unit"] == "comfyui-hd2k.service"

        # SeedVR2 contract & mocked execution (no audio stream -> direct copy)
        upscaler = SeedVR2LocalUpscale("http://10.10.10.2:8198")
        assert upscaler.tier == ToolTier.ENHANCE
        assert upscaler.capability == "enhancement"
        assert upscaler.estimate_cost({"video_path": "x.mp4"}) == 0.0

        src_vid = tmp_path / "src_1024x576.mp4"
        src_vid.write_bytes(b"srcmp4")
        out_vid = tmp_path / "out_2k.mp4"

        upscaler._client.ensure_running = lambda **kw: True
        upscaler._probe_stack = lambda: {"ready": True, "reachable": True}
        upscaler._client.upload_video = lambda p: "uploaded_src.mp4"

        def fake_up_gen(workflow, output_node, dest, **kw):
            assert workflow["resize"]["inputs"]["width"] == 2048
            assert workflow["resize"]["inputs"]["height"] == 1152
            assert workflow["sample"]["inputs"]["seed"] == 17
            Path(dest).write_bytes(b"upscaled2k")
            return [Path(dest)]

        upscaler._client.generate = fake_up_gen
        monkeypatch.setattr(
            "tools.enhancement.seedvr2_local_upscale._probe_video",
            lambda p: (
                {"width": 1024, "height": 576, "fps": 24.0, "duration_sec": 5.167, "frames": 124, "audio_count": 0}
                if Path(p) == src_vid
                else {"width": 2048, "height": 1152, "fps": 24.0, "duration_sec": 5.167, "frames": 124, "audio_count": 0}
            ),
        )
        up_res = upscaler.execute({
            "video_path": str(src_vid),
            "target": "2k",
            "seed": 17,
            "output_path": str(out_vid),
        })
        assert up_res.success is True, up_res.error
        assert up_res.data["width"] == 2048
        assert up_res.data["height"] == 1152
        assert out_vid.is_file()

    def test_h3_video_resume_skips_reference_upload(self, tmp_path, monkeypatch):
        tool = MinimaxH3LocalVideo()
        tool._client.is_available = lambda: True
        tool._client.upload_image = lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("upload_image must not run when resuming")
        )
        dest = tmp_path / "resumed.mp4"

        def fake_generate(workflow, output_node, dest, **kw):
            Path(dest).write_bytes(b"mp4")
            return [Path(dest)]

        tool._client.generate = fake_generate
        monkeypatch.setattr(
            "tools.video.minimax_h3_local_video.probe_output",
            lambda p: {"video_width": 1024, "video_height": 576, "duration_seconds": 8.708},
        )
        monkeypatch.setattr(tool, "_has_audio_stream", lambda p: True)

        res = tool.execute({
            "output_path": str(dest),
            "resume_prompt_id": "running-job-1",
        })
        assert res.success is True, res.error
        assert res.data["output"] == str(dest)

    def test_h3_image_defaults_output_path_and_maps_aspect_ratio(self, tmp_path, monkeypatch):
        from PIL import Image

        monkeypatch.chdir(tmp_path)
        tool = MinimaxH3LocalImage()
        tool._client.is_available = lambda: True
        tool._client.check_models = lambda required: (list(required), [])
        tool._client.check_nodes = lambda required: (list(required), [])
        seen = {}

        def fake_generate(workflow, output_node, dest, **kw):
            seen["cond"] = workflow["5"]["inputs"]
            Image.new("RGB", (seen["cond"]["width"], seen["cond"]["height"])).save(dest)
            return [Path(dest)]

        tool._client.generate = fake_generate

        res = tool.execute({"prompt": "a harbour in mist", "aspect_ratio": "9:16", "seed": 42})
        assert res.success is True, res.error
        assert seen["cond"]["width"] == 576
        assert seen["cond"]["height"] == 1024
        assert Path(res.data["output"]).name == "h3_local_image_42.png"

    def test_h3_image_resolves_numeric_nodes_on_custom_workflow_path(self, tmp_path):
        from PIL import Image

        custom_wf = {
            "10": {"class_type": "MiniMaxH3ImageConditioning", "inputs": {"prompt": "", "width": 1024, "height": 576}},
            "20": {"class_type": "KSampler", "inputs": {"seed": 0, "steps": 6, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple"}},
            "30": {"class_type": "SaveImage", "inputs": {}},
        }
        wf_path = tmp_path / "exported_h3_image.json"
        wf_path.write_text(json.dumps(custom_wf), encoding="utf-8")
        out_path = tmp_path / "out.png"

        tool = MinimaxH3LocalImage()
        tool._client.is_available = lambda: True
        tool._client.check_models = lambda required: (list(required), [])
        tool._client.check_nodes = lambda required: (list(required), [])
        seen = {}

        def fake_generate(workflow, output_node, dest, **kw):
            seen["workflow"] = workflow
            seen["output_node"] = output_node
            Image.new("RGB", (1024, 576)).save(dest)
            return [Path(dest)]

        tool._client.generate = fake_generate
        res = tool.execute({
            "prompt": "harbour",
            "workflow_path": str(wf_path),
            "output_path": str(out_path),
            "seed": 7,
        })
        assert res.success is True, res.error
        assert seen["output_node"] == "30"
        assert seen["workflow"]["10"]["inputs"]["prompt"] == "harbour"
        assert seen["workflow"]["20"]["inputs"]["seed"] == 7
