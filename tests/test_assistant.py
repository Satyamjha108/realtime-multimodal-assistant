import asyncio

import numpy as np
from fastapi.testclient import TestClient

from src.api import app
from src.frame_sampler import SmartFrameSampler
from src.orchestrator import MultimodalOrchestrator
from src.vad import EnergyVAD

client = TestClient(app)


def test_vad_detects_speech_start_and_stop() -> None:
    vad = EnergyVAD(energy_threshold=0.05, hangover_frames=2)
    loud = (np.ones(320, dtype=np.int16) * 8000).tobytes()
    silence = np.zeros(320, dtype=np.int16).tobytes()

    d1 = vad.process_pcm16(loud)
    assert d1.speech_started is True
    assert d1.is_speech is True

    vad.process_pcm16(silence)
    d3 = vad.process_pcm16(silence)
    assert d3.speech_ended is True
    assert d3.is_speech is False


def test_smart_frame_sampler_drops_duplicate_frames() -> None:
    sampler = SmartFrameSampler(diff_threshold=0.05)
    f1 = np.full((64, 64), 100, dtype=np.uint8)
    f2 = np.full((64, 64), 100, dtype=np.uint8)
    f3 = np.full((64, 64), 220, dtype=np.uint8)

    assert sampler.consider(f1).accepted is True
    assert sampler.consider(f2).accepted is False
    assert sampler.consider(f3).accepted is True


def test_barge_in_cancels_under_100ms() -> None:
    async def _run() -> float:
        orch = MultimodalOrchestrator()
        tokens: list[str] = []
        stream_task = asyncio.create_task(
            orch.stream_response("Long answer", on_token=tokens.append, token_delay_sec=0.05)
        )
        await asyncio.sleep(0.02)
        barge_ms = await orch.cancel_active_response()
        await stream_task
        return barge_ms

    ms = asyncio.run(_run())
    assert ms < 100.0


def test_websocket_and_health_endpoints() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"

    with client.websocket_connect("/ws/assistant") as ws:
        ws.send_json({"type": "query", "prompt": "Check desk"})
        data = ws.receive_json()
        assert data["type"] == "response"
        assert "Check desk" in data["text"]
