"""A server that answers is checked; one that does not says how to start it."""

import subprocess
from pathlib import Path

import httpx
import pytest

from speech_basis.servers import PARAKEET, ServerUnavailable, check, models_dir, silero_model

ROOT = Path(__file__).resolve().parents[1]


def client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_a_healthy_server_returns_what_it_says_about_itself():
    def handler(request):
        assert request.url == "http://127.0.0.1:8734/health"
        return httpx.Response(200, json={"status": "ok", "model": "parakeet-tdt-0.6b-v2"})

    async with client(handler) as http:
        assert (await check(PARAKEET, http))["model"] == "parakeet-tdt-0.6b-v2"


async def test_a_missing_server_names_the_command_that_starts_it():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    async with client(handler) as http:
        with pytest.raises(ServerUnavailable, match="Parakeet is not running .* setups/local.sh start"):
            await check(PARAKEET, http)


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(500),
        httpx.Response(200, text="<html>"),
        httpx.Response(200, json={"status": "loading"}),
    ],
)
async def test_an_unhealthy_answer_is_not_taken_for_a_running_server(reply):
    async with client(lambda request: reply) as http:
        with pytest.raises(ServerUnavailable, match="Parakeet at"):
            await check(PARAKEET, http)


def test_models_live_where_the_setup_scripts_put_them(monkeypatch, tmp_path):
    monkeypatch.setenv("SPEECH_BASIS_MODELS_DIR", str(tmp_path))
    assert models_dir() == tmp_path
    with pytest.raises(FileNotFoundError, match="setups/local.sh setup"):
        silero_model()
    model = tmp_path / "silero-vad" / "model" / "silero_vad.onnx"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"onnx")
    assert silero_model() == model


@pytest.mark.parametrize("script", sorted((ROOT / "setups").glob("*.sh")), ids=lambda path: path.name)
def test_setup_scripts_parse_and_explain_themselves(script):
    assert subprocess.run(["bash", "-n", script], capture_output=True).returncode == 0
    usage = subprocess.run(["bash", script], capture_output=True, text=True)
    assert usage.returncode == 2
    assert "setups/" in usage.stdout


async def test_a_server_names_its_own_start_command():
    from speech_basis.servers import Server

    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    model = Server("The language model", "http://127.0.0.1:8740", start="setups/llm.sh start")
    async with client(handler) as http:
        with pytest.raises(ServerUnavailable, match="Start it with: setups/llm.sh start"):
            await check(model, http)
