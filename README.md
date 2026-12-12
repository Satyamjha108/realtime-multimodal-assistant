# Real-Time Multimodal Assistant

A low-latency **Voice & Vision WebSocket Assistant** engineered for **Apple Silicon (16GB RAM)** featuring RMS **Voice Activity Detection**, **faster-whisper** STT, **Smart 1 FPS Frame Sampling** (histogram L1 dedup), and an `asyncio` **Barge-In Interruption Engine** (`<100ms` cancellation) paired with a **React 19 + TypeScript** WebRTC/WebSocket frontend.

---

## System Architecture

```mermaid
flowchart LR
    M[Mic PCM16 Stream] --> V[EnergyVAD]
    C[Webcam 1 FPS] --> F[SmartFrameSampler]
    V -- Speech Start --> B[asyncio Barge-In Cancel]
    V -- Speech End --> S[WhisperSTT]
    S --> O[MultimodalOrchestrator]
    F -- Keyframe Delta >= Threshold --> O
    O --> W[FastAPI WebSocket /ws/assistant]
    W --> R[React 19 + MediaDevices UI]
```

---

## Quickstart

```bash
make setup
make test
make benchmark
make run
```

To start the React 19 + MediaDevices frontend:

```bash
cd frontend && npm install && npm run dev
```

---

## Latency & RAM Profiling (`benchmarks/latency_profiler.py`)

Measured locally on Apple Silicon (`benchmarks/results.json`):

| Stage / Metric | Measured Result |
| :--- | :---: |
| **VAD → STT Pipeline Latency** | 0.034 ms |
| **Smart Frame Histogram Sampling** | 0.192 ms |
| **Orchestrator TTFT** | 0.054 ms |
| **Barge-In Cancellation Latency** | 0.044 ms |
| **Peak Process RAM (RSS)** | 33.8 MB |

---

## Project Structure

```text
├── .github/workflows/ci.yml
├── benchmarks/
│   ├── latency_profiler.py
│   └── results.json
├── docs/
│   └── architecture.md
├── frontend/                  # React 19 + TypeScript + Vite UI
├── src/
│   ├── api.py                 # FastAPI WebSocket /ws/assistant
│   ├── frame_sampler.py       # Histogram L1 keyframe sampler
│   ├── orchestrator.py        # asyncio barge-in cancellation engine
│   ├── stt.py                 # faster-whisper STT + fallback
│   └── vad.py                 # EnergyVAD speech boundary detector
├── tests/
│   └── test_assistant.py
├── Dockerfile
├── Makefile
├── docker-compose.yml
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

---

Crafted by **Satyam Kumar** ([@Satyamjha108](https://github.com/Satyamjha108)) · Released under the MIT License.

---

## Visual Architecture & Reproducible Benchmarks

![Architecture Diagram](assets/architecture.svg)

![Benchmark Output](assets/demo_output.svg)

```bash
python scripts/benchmark.py   # regenerates benchmarks/results.json
```
