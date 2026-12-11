# Real-Time Multimodal Assistant Architecture

1. **Audio Stream & VAD (`src/vad.py`):** RMS energy VAD detects speech start/stop with hangover smoothing.
2. **STT (`src/stt.py`):** `faster-whisper` (`tiny.en`/`base.en`) transcribes speech segments with a zero-weight fallback.
3. **Smart Frame Sampler (`src/frame_sampler.py`):** Computes 16-bin histogram L1 deltas at 1 FPS to drop static duplicate frames.
4. **Barge-In Orchestrator (`src/orchestrator.py`):** Uses `asyncio.Task` cancellation to halt active generation in `<100ms` when speech starts.
