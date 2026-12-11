import { useRef, useState } from 'react';

export default function App() {
  const [status, setStatus] = useState('Disconnected');
  const [messages, setMessages] = useState<string[]>([]);
  const [prompt, setPrompt] = useState('Describe what you see on my desk.');
  const wsRef = useRef<WebSocket | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  async function connect() {
    const ws = new WebSocket('ws://127.0.0.1:8000/ws/assistant');
    ws.onopen = () => setStatus('Connected');
    ws.onclose = () => setStatus('Disconnected');
    ws.onmessage = (ev) => setMessages((prev) => [...prev, ev.data]);
    wsRef.current = ws;

    if (navigator.mediaDevices?.getUserMedia) {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
      if (videoRef.current) videoRef.current.srcObject = stream;
    }
  }

  function sendQuery() {
    wsRef.current?.send(JSON.stringify({ type: 'query', prompt }));
  }

  function sendBargeIn() {
    wsRef.current?.send(JSON.stringify({ type: 'barge_in' }));
  }

  return (
    <main style={{ maxWidth: 840, margin: '2rem auto', fontFamily: 'system-ui, sans-serif', padding: '0 1rem' }}>
      <h1>Real-Time Multimodal Assistant</h1>
      <p>Status: <strong>{status}</strong></p>
      <div style={{ display: 'flex', gap: 12, marginBottom: 12 }}>
        <button onClick={connect}>Connect Mic + Cam + WS</button>
        <button onClick={sendBargeIn}>Barge-In Interrupt</button>
      </div>
      <video ref={videoRef} autoPlay muted style={{ width: 320, borderRadius: 8, background: '#111' }} />
      <div style={{ display: 'flex', gap: 8, marginTop: 12 }}>
        <input style={{ flex: 1, padding: 8 }} value={prompt} onChange={(e) => setPrompt(e.target.value)} />
        <button onClick={sendQuery}>Send Query</button>
      </div>
      <ul>
        {messages.map((m, i) => <li key={i}><code>{m}</code></li>)}
      </ul>
    </main>
  );
}
