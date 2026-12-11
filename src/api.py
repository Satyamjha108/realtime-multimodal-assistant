"""FastAPI WebSocket server for real-time voice + vision streaming."""

from __future__ import annotations

import base64
import json

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from src.orchestrator import MultimodalOrchestrator

app = FastAPI(
    title="Real-Time Multimodal Assistant",
    version="0.1.0",
    description="Low-latency voice & vision WebSocket assistant with asyncio barge-in.",
)

_orchestrator = MultimodalOrchestrator()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "stt_backend": _orchestrator.stt.backend}


@app.websocket("/ws/assistant")
async def websocket_assistant(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            kind = msg.get("type")

            if kind == "barge_in":
                barge_ms = await _orchestrator.cancel_active_response()
                await websocket.send_json({"type": "barge_in_ack", "latency_ms": barge_ms})
            elif kind == "audio_chunk":
                pcm = base64.b64decode(msg.get("pcm_b64", ""))
                vad_res = _orchestrator.vad.process_pcm16(pcm)
                if vad_res.speech_started:
                    await _orchestrator.cancel_active_response()
                transcript = _orchestrator.stt.transcribe_pcm16(pcm) if vad_res.speech_ended else None
                await websocket.send_json(
                    {
                        "type": "vad_state",
                        "is_speech": vad_res.is_speech,
                        "transcript": transcript.text if transcript else None,
                    }
                )
            elif kind == "query":
                tokens: list[str] = []
                await _orchestrator.stream_response(
                    str(msg.get("prompt", "")),
                    on_token=tokens.append,
                    token_delay_sec=0.001,
                )
                await websocket.send_json({"type": "response", "text": "".join(tokens).strip()})
    except WebSocketDisconnect:
        await _orchestrator.cancel_active_response()
