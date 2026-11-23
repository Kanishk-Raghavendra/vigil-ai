import React from 'react';
import { ShieldCheck, AlertTriangle, Activity, Cpu } from 'lucide-react';

interface MetricCardsProps {
  trustScore: number;
  adaptiveThreshold: number;
  tfpr: number;
  frameStatus: string;
  device: string;
}

export const MetricCards: React.FC<MetricCardsProps> = ({
  trustScore,
  adaptiveThreshold,
  tfpr,
  frameStatus,
  device,
}) => {
  const isTrusted = frameStatus === 'TRUSTED';

  return (
    <div className="grid grid-cols-1 md:grid-cols-4 gap-4 mb-6">
      {/* Global Trust Score Card */}
      <div className="glass-panel p-4 rounded-xl relative overflow-hidden">
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">
            Global Frame Trust G(I_t)
          </span>
          <ShieldCheck className={`w-5 h-5 ${isTrusted ? 'text-emerald-400' : 'text-rose-400'}`} />
        </div>
        <div className="text-3xl font-extrabold tracking-tight font-mono mb-1">
          {(trustScore * 100).toFixed(1)}%
        </div>
        <div className="flex items-center space-x-2">
          <span
            className={`px-2 py-0.5 rounded text-xs font-semibold uppercase ${
              isTrusted ? 'bg-emerald-500/20 text-emerald-300' : 'bg-rose-500/20 text-rose-300'
            }`}
          >
            {frameStatus}
          </span>
          <span className="text-xs text-slate-400">24 fps window</span>
        </div>
      </div>

      {/* Adaptive Cutoff Tc */}
      <div className="glass-panel p-4 rounded-xl">
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">
            Adaptive Cutoff (T_c)
          </span>
          <Activity className="w-5 h-5 text-cyan-400" />
        </div>
        <div className="text-3xl font-extrabold tracking-tight font-mono mb-1">
          {adaptiveThreshold.toFixed(4)}
        </div>
        <p className="text-xs text-slate-400">Dynamic Scene Calibrated</p>
      </div>

      {/* Temporal Hallucination Rate (TFPR) */}
      <div className="glass-panel p-4 rounded-xl">
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">
            Temporal FPR (TFPR_t)
          </span>
          <AlertTriangle className="w-5 h-5 text-amber-400" />
        </div>
        <div className="text-3xl font-extrabold tracking-tight font-mono mb-1 text-amber-300">
          {(tfpr * 100).toFixed(1)}%
        </div>
        <p className="text-xs text-slate-400">Transient Drift Rate</p>
      </div>

      {/* Compute Engine & Device */}
      <div className="glass-panel p-4 rounded-xl">
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">
            Edge Compute Hardware
          </span>
          <Cpu className="w-5 h-5 text-indigo-400" />
        </div>
        <div className="text-2xl font-bold tracking-tight font-mono mb-1 text-indigo-300 uppercase">
          {device}
        </div>
        <p className="text-xs text-slate-400">MobileVLM-3B + MobileCLIP-S2</p>
      </div>
    </div>
  );
};
