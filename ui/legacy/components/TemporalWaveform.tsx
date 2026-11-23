import React from 'react';

export interface HistoryPoint {
  time: number;
  trustScore: number;
  threshold: number;
  tfpr: number;
}

interface TemporalWaveformProps {
  history: HistoryPoint[];
}

export const TemporalWaveform: React.FC<TemporalWaveformProps> = ({ history }) => {
  if (!history || history.length === 0) {
    return (
      <div className="glass-panel p-5 rounded-xl text-center text-slate-500 text-sm">
        Awaiting temporal window data...
      </div>
    );
  }

  const width = 600;
  const height = 140;
  const maxPoints = 30;
  const data = history.slice(-maxPoints);

  const getX = (idx: number) => (idx / (maxPoints - 1 || 1)) * width;
  const getY = (val: number) => height - val * height;

  const pointsTrust = data.map((d, i) => `${getX(i)},${getY(d.trustScore)}`).join(' ');
  const pointsThresh = data.map((d, i) => `${getX(i)},${getY(d.threshold)}`).join(' ');

  return (
    <div className="glass-panel p-5 rounded-xl">
      <div className="flex items-center justify-between mb-3 border-b border-slate-800 pb-3">
        <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
          Temporal Confidence & Drift Waveform (24 FPS Window)
        </h3>
        <div className="flex items-center space-x-4 text-xs">
          <div className="flex items-center space-x-1.5">
            <span className="w-3 h-0.5 bg-emerald-400 inline-block"></span>
            <span className="text-slate-400">Trust Score G(I_t)</span>
          </div>
          <div className="flex items-center space-x-1.5">
            <span className="w-3 h-0.5 bg-cyan-400 inline-block"></span>
            <span className="text-slate-400">Adaptive Cutoff (T_c)</span>
          </div>
        </div>
      </div>

      <div className="relative w-full overflow-hidden">
        <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-36 overflow-visible">
          {/* Grid lines */}
          <line x1="0" y1={height * 0.25} x2={width} y2={height * 0.25} stroke="#1e293b" strokeDasharray="4 4" />
          <line x1="0" y1={height * 0.5} x2={width} y2={height * 0.5} stroke="#1e293b" strokeDasharray="4 4" />
          <line x1="0" y1={height * 0.75} x2={width} y2={height * 0.75} stroke="#1e293b" strokeDasharray="4 4" />

          {/* Adaptive Cutoff Line (Cyan) */}
          <polyline
            fill="none"
            stroke="#06b6d4"
            strokeWidth="2"
            strokeDasharray="3 3"
            points={pointsThresh}
          />

          {/* Trust Score Line (Emerald) */}
          <polyline
            fill="none"
            stroke="#10b981"
            strokeWidth="3"
            points={pointsTrust}
          />

          {/* Points */}
          {data.map((d, i) => (
            <circle
              key={i}
              cx={getX(i)}
              cy={getY(d.trustScore)}
              r="3.5"
              fill={d.trustScore >= d.threshold ? '#10b981' : '#f43f5e'}
            />
          ))}
        </svg>
      </div>
    </div>
  );
};
