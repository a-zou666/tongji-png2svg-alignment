"""Offline contracts for VLM requests, responses and primitive ownership."""

import base64
import json
from copy import deepcopy
from dataclasses import replace
from functools import partial
from io import BytesIO
from unittest.mock import Mock, patch

import httpx
import numpy as np
import pytest
from PIL import Image

from png2svg import semantics
from png2svg.contracts import (
    ArcPrimitive,
    CirclePrimitive,
    DrawingContext,
    IntranetVLMConfig,
    LinePrimitive,
    TextPrimitive,
)
from png2svg.vlm_adapter import IntranetVLMClient


BASE = "http://127.0.0.1:8000/v1"


@pytest.fixture(autouse=True)
def block_real_http(monkeypatch):
    def reject_request(transport, request):
        pytest.fail("VLM tests must not use the network")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", reject_request)


@pytest.fixture
def context():
    return DrawingContext("synthetic", 320, 240, allowed_semantics=("wall", "glass", "drain"))


def _completion(content):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def _exchange(context, response, *, candidates=None, image=None, config=None):
    if config is None:
        config = IntranetVLMConfig(enabled=True, api_base=BASE)
    if candidates is None:
        candidates = [{"index": 7, "kind": "line"}]
    handler = Mock(side_effect=[response])
    client = IntranetVLMClient(config, transport=httpx.MockTransport(handler))
    result = client.refine_semantics(image, context, candidates)
    handler.assert_called_once()
    return result, handler.call_args.args[0]


def test_intranet_config_defaults_are_opt_in():
    config = IntranetVLMConfig()
    assert config.enabled is False
    assert config.api_base == ""
    assert not config.api_key
    assert config.model_name == "qwen2.5-vl-72b-instruct"
    assert config.timeout_sec == 15.0
    assert config.max_patches == 6


@pytest.mark.parametrize(
    "config",
    [
        IntranetVLMConfig(),
        IntranetVLMConfig(enabled=False, api_base=BASE),
        IntranetVLMConfig(enabled=True),
        IntranetVLMConfig(enabled=True, api_base="  \t "),
    ],
    ids=["default", "disabled-with-url", "missing-url", "blank-url"],
)
def test_unavailable_client_never_opens_http(config, context):
    with patch.object(httpx, "Client") as http_client:
        client = IntranetVLMClient(config)
        assert not client.is_available()
        assert client.refine_semantics(None, context, [{"index": 7}]) == {}
    http_client.assert_not_called()


@pytest.mark.parametrize("candidates", [[], [{}, {"index": None}, {"index": "bad"}]])
def test_no_usable_candidates_skips_http(context, candidates):
    client = IntranetVLMClient(IntranetVLMConfig(enabled=True, api_base=BASE))
    assert client.is_available()
    with patch.object(httpx, "Client") as http_client:
        assert client.refine_semantics(None, context, candidates) == {}
    http_client.assert_not_called()


@pytest.mark.parametrize("base", [f" {BASE}/// ", f"{BASE}/chat/completions/"])
def test_intranet_request_honors_config_without_environment_proxies(context, base):
    config = IntranetVLMConfig(
        enabled=True, api_base=base, model_name="local-vision", timeout_sec=2.5, api_key="  "
    )
    with patch.object(httpx, "Client", wraps=httpx.Client) as http_client:
        result, request = _exchange(context, _completion({"7": "wall"}), config=config)
    assert result == {7: "wall"}
    assert http_client.call_args.kwargs["trust_env"] is False
    assert http_client.call_args.kwargs["timeout"] == 2.5
    assert request.method == "POST"
    assert str(request.url) == f"{BASE}/chat/completions"
    assert "Authorization" not in request.headers
    payload = json.loads(request.content)
    assert payload["model"] == "local-vision"
    assert payload["temperature"] == 0
    assert [message["role"] for message in payload["messages"]] == ["system", "user"]
    content = payload["messages"][1]["content"]
    assert [part["type"] for part in content] == ["text"]
    assert context.discipline in content[0]["text"]
    assert "320x240" in content[0]["text"]


def test_configured_authorization_is_trimmed_and_kept_out_of_body(context):
    config = IntranetVLMConfig(enabled=True, api_base=BASE, api_key=f"  {context.problem_id}  ")
    result, request = _exchange(context, _completion({"7": "wall"}), config=config)
    assert result == {7: "wall"}
    assert request.headers["Authorization"] == f"Bearer {context.problem_id}"
    assert context.problem_id not in request.content.decode()


@pytest.mark.parametrize(
    "content",
    [
        {"7": "wall"},
        '  {"7": "wall"}  ',
        'ignore {noise}\n```JSON\n{"7": "wall"}\n```',
        'Result: {"7": "wall"} (verified)',
        [{"type": "text", "text": '{"7":'}, {"type": "image_url"}, '"wall"}'],
    ],
    ids=["object", "json", "fenced", "prose", "multipart"],
)
def test_chat_content_variants(context, content):
    result, _ = _exchange(context, _completion(content))
    assert result == {7: "wall"}


@pytest.mark.parametrize("wrapper", ["assignments", "semantics", "predictions", "results"])
def test_wrapped_predictions_with_metadata(context, wrapper):
    result, _ = _exchange(context, _completion({wrapper: {"7": "glass"}, "count": 1}))
    assert result == {7: "glass"}


def test_only_requested_indices_and_valid_allowed_labels_survive(context):
    context = replace(context, allowed_semantics=("wall", "invented"))
    candidates = [{"index": index} for index in range(1, 8)]
    content = {
        "1": " wall ",
        "2": "annotation",
        "3": "glass",
        "4": "invented",
        "5": None,
        "6": ["wall"],
        "7": "Wall",
        "8": "wall",
        "not-an-index": "wall",
    }
    result, _ = _exchange(context, _completion(content), candidates=candidates)
    assert result == {1: "wall", 2: "annotation"}


def test_empty_allowlist_still_accepts_annotation_for_valid_candidates(context):
    context = replace(context, allowed_semantics=())
    candidates = [{"index": "discard-me"}, {"index": 3}, {"index": "5"}]
    response = _completion({"3": "wall", "5": "annotation", "6": "annotation"})
    result, request = _exchange(context, response, candidates=candidates)
    assert result == {5: "annotation"}
    assert b"discard-me" not in request.content


@pytest.mark.parametrize(
    "response",
    [
        httpx.ReadTimeout("simulated timeout"),
        httpx.Response(503, json={"choices": [{"message": {"content": {"7": "wall"}}}]}),
        httpx.Response(200, text="not JSON"),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"choices": [{"message": {}}]}),
        httpx.Response(200, json={"choices": [{"message": None}]}),
        _completion("```json\n{broken}\n```"),
        _completion(None),
        _completion("   "),
        _completion([{"type": "image_url"}]),
    ],
    ids=[
        "timeout", "http-error", "bad-body", "empty-choices", "no-content", "bad-message",
        "bad-json", "null", "blank", "no-text",
    ],
)
def test_transport_and_response_failures_give_no_assignments(context, response):
    result, _ = _exchange(context, response)
    assert result == {}


@pytest.mark.parametrize(
    "shape,limit",
    [((20, 20, 3), 0), ((20, 20, 3), -1), ((20,), 1), ((0, 20, 3), 1), ((20, 20, 2), 1)],
    ids=["zero-budget", "negative-budget", "one-dimensional", "empty", "two-channels"],
)
def test_disabled_or_unusable_images_still_allow_text_only_refinement(context, shape, limit):
    config = IntranetVLMConfig(enabled=True, api_base=BASE, max_patches=limit)
    result, request = _exchange(
        context,
        _completion({"7": "glass"}),
        candidates=[{"index": 7, "bbox": [2, 2, 10, 10]}],
        image=np.zeros(shape, dtype=np.uint8),
        config=config,
    )
    assert result == {7: "glass"}
    content = json.loads(request.content)["messages"][1]["content"]
    assert [part["type"] for part in content] == ["text"]


def test_only_valid_crops_spend_patch_budget_and_png_is_bounded(context):
    image = np.full((200, 400), 300, dtype=np.int16)
    image[:, :200] = -20
    candidates = [
        {"index": 0, "bbox": [1, 2]},
        {"index": 1, "bbox": [0, "bad", 8, 8]},
        {"index": 2, "bbox": [500, 500, 520, 520]},
        {"index": 3, "bbox": [-5, -5, 410, 210]},
        {"index": 4, "bbox": [0, 0, 10, 10]},
    ]
    config = IntranetVLMConfig(enabled=True, api_base=BASE, max_patches=1)
    result, request = _exchange(
        context, _completion({"3": "wall"}), candidates=candidates, image=image, config=config
    )
    assert result == {3: "wall"}
    content = json.loads(request.content)["messages"][1]["content"]
    assert [part["type"] for part in content] == ["text", "image_url"]
    prefix, encoded = content[1]["image_url"]["url"].split(",", 1)
    assert prefix == "data:image/png;base64"
    with Image.open(BytesIO(base64.b64decode(encoded, validate=True))) as crop:
        assert (crop.format, crop.mode, crop.size) == ("PNG", "RGB", (320, 160))
        assert crop.getpixel((0, 0)) == (0, 0, 0)
        assert crop.getpixel((319, 159)) == (255, 255, 255)


def test_refinement_preserves_image_context_and_nested_candidates(context):
    candidates = [{"index": "7", "kind": "line", "bbox": [5, 7, 18, 30], "nearby_texts": ["A"]}]
    image = np.arange(48 * 64 * 3, dtype=np.uint8).reshape(48, 64, 3)
    original = image.copy()
    snapshot = deepcopy((context, candidates))
    result, request = _exchange(
        context, _completion({"7": "wall"}), candidates=candidates, image=image
    )
    assert result == {7: "wall"}
    assert b"data:image/png;base64," in request.content
    assert (context, candidates) == snapshot
    np.testing.assert_array_equal(image, original)


def test_classification_maps_global_indices_onto_copies_only(context, monkeypatch):
    inputs = (
        [LinePrimitive(35, 40, 80, 58, semantic="grid", confidence=0.6)],
        [ArcPrimitive(145, 100, 15, 15, 0, 1, 130, 115, 130, 100)],
        [CirclePrimitive(215, 135, 7)],
        [TextPrimitive(40, 35, "A", 8)],
    )
    originals = deepcopy(inputs)
    handler = Mock(return_value=_completion({"0": "wall", "1": "glass", "2": "drain"}))
    factory = partial(IntranetVLMClient, transport=httpx.MockTransport(handler))
    monkeypatch.setattr(semantics, "IntranetVLMClient", factory)
    config = IntranetVLMConfig(enabled=True, api_base=BASE)
    output = semantics.classify_semantics(
        *inputs, context, vlm_config=config, enable_primitive_ml=False
    )
    handler.assert_called_once()
    assert inputs == originals
    for source, classified, label in zip(inputs[:3], output, ("wall", "glass", "drain"), strict=True):
        assert classified == [replace(source[0], semantic=label)]
        assert classified[0] is not source[0]
