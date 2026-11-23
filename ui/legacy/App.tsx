import React, { useState, useEffect } from 'react';
import { Shield, Download, Sliders, Server, RefreshCw } from 'lucide-react';
import { MetricCards } from './components/MetricCards';
import { VideoPlayer } from './components/VideoPlayer';
import { ClaimInspector, ClaimData } from './components/ClaimInspector';
import { TemporalWaveform, HistoryPoint } from './components/TemporalWaveform';

export default function App() {
  const [isStreaming, setIsStreaming] = useState<boolean>(true);
  const [mode, setMode] = useState<'balanced' | 'safe'>('balanced');
  const [caption, setCaption] = useState<string>('');
  const [claims, setClaims] = useState<ClaimData[]>([]);
  const [trustScore, setTrustScore] = useState<number>(0.85);
  const [adaptiveThreshold, setAdaptiveThreshold] = useState<number>(0.28);
  const [tfpr, setTfpr] = useState<number>(0.0);
  const [frameStatus, setFrameStatus] = useState<string>('TRUSTED');
  const [device, setDevice] = useState<string>('MPS Acceleration');
  const [history, setHistory] = useState<HistoryPoint[]>([]);
  const [fullLogs, setFullLogs] = useState<any[]>([]);

  useEffect(() => {
    if (!isStreaming) return;

    const eventSource = new EventSource(
      `http://localhost:8000/api/v1/stream?mode=${mode}&fps=24`
    );

    eventSource.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (!data || data.status === 'SKIPPED') return;

        setCaption(data.generated_caption || '');
        setClaims(data.claims || []);
        setTrustScore(data.global_trust_score || 0.0);
        setAdaptiveThreshold(data.adaptive_threshold || 0.25);
        setTfpr(data.tfpr || 0.0);
        setFrameStatus(data.frame_status || 'TRUSTED');

        const newPoint: HistoryPoint = {
          time: data.timestamp_sec || Date.now(),
          trustScore: data.global_trust_score || 0.0,
          threshold: data.adaptive_threshold || 0.25,
          tfpr: data.tfpr || 0.0,
        };

        setHistory((prev) => [...prev.slice(-40), newPoint]);
        setFullLogs((prev) => [...prev, data]);
      } catch (err) {
        console.error('Error parsing SSE packet:', err);
      }
    };

    eventSource.onerror = (err) => {
      console.warn('SSE connection waiting for server:', err);
      eventSource.close();
    };

    return () => {
      eventSource.close();
    };
  }, [isStreaming, mode]);

  const handleExportJSON = () => {
    const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(fullLogs, null, 2));
    const downloadAnchor = document.createElement('a');
    downloadAnchor.setAttribute("href", dataStr);
    downloadAnchor.setAttribute("download", `vigil_forensic_audit_${Date.now()}.json`);
    document.body.appendChild(downloadAnchor);
    downloadAnchor.click();
    downloadAnchor.remove();
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 p-4 md:p-8 font-sans">
      {/* Top Header */}
      <header className="flex flex-wrap items-center justify-between gap-4 mb-8 border-b border-slate-800 pb-5">
        <div className="flex items-center space-x-3">
          <div className="p-2.5 bg-cyan-500/10 border border-cyan-500/30 rounded-xl">
            <Shield className="w-7 h-7 text-cyan-400" />
          </div>
          <div>
            <h1 className="text-2xl font-extrabold tracking-tight bg-gradient-to-r from-cyan-400 via-teal-300 to-emerald-400 bg-clip-text text-transparent">
              VIGIL v2 Architecture
            </h1>
            <p className="text-xs text-slate-400 font-mono">
              Explainable Edge Hallucination Verifier for 24 FPS Video Streams
            </p>
          </div>
        </div>

        {/* Controls */}
        <div className="flex items-center space-x-4">
          <div className="flex items-center space-x-2 glass-panel p-1.5 rounded-lg text-xs font-mono">
            <Sliders className="w-4 h-4 text-slate-400" />
            <button
              onClick={() => setMode('balanced')}
              className={`px-3 py-1 rounded transition-all ${
                mode === 'balanced'
                  ? 'bg-cyan-500/20 text-cyan-300 font-semibold border border-cyan-500/40'
                  : 'text-slate-400 hover:text-white'
              }`}
            >
              Balanced (α=0.5)
            </button>
            <button
              onClick={() => setMode('safe')}
              className={`px-3 py-1 rounded transition-all ${
                mode === 'safe'
                  ? 'bg-emerald-500/20 text-emerald-300 font-semibold border border-emerald-500/40'
                  : 'text-slate-400 hover:text-white'
              }`}
            >
              Safe CCTV (α=0.2)
            </button>
          </div>

          <button
            onClick={handleExportJSON}
            className="flex items-center space-x-2 px-3.5 py-2 bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 rounded-lg text-xs font-semibold uppercase tracking-wider transition-all"
          >
            <Download className="w-4 h-4 text-cyan-400" />
            <span>Export Forensic JSON</span>
          </button>
        </div>
      </header>

      {/* Metric Cards Grid */}
      <MetricCards
        trustScore={trustScore}
        adaptiveThreshold={adaptiveThreshold}
        tfpr={tfpr}
        frameStatus={frameStatus}
        device={device}
      />

      {/* Main Grid: Video Player + Claim Inspector & Waveform */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-5">
          <VideoPlayer
            isStreaming={isStreaming}
            onToggleStream={() => setIsStreaming(!isStreaming)}
            trustScore={trustScore}
            frameStatus={frameStatus}
          />
        </div>

        <div className="lg:col-span-7">
          <ClaimInspector caption={caption} claims={claims} />
          <TemporalWaveform history={history} />
        </div>
      </div>
    </div>
  );
}
