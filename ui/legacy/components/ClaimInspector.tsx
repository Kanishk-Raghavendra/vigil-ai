import React from 'react';
import { CheckCircle2, AlertOctagon, RefreshCw } from 'lucide-react';

export interface ClaimData {
  claim_id: str;
  text: str;
  type: str;
  static_score: number;
  temporal_support: number;
  is_hallucination: boolean;
  reason: string;
}

interface ClaimInspectorProps {
  caption: string;
  claims: ClaimData[];
}

export const ClaimInspector: React.FC<ClaimInspectorProps> = ({ caption, claims }) => {
  return (
    <div className="glass-panel p-5 rounded-xl mb-6">
      <div className="flex items-center justify-between mb-3 border-b border-slate-800 pb-3">
        <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
          Atomic Claim Inspector
        </h3>
        <span className="text-xs font-mono px-2 py-0.5 bg-slate-800 rounded text-slate-400">
          {claims.length} Claims Extracted
        </span>
      </div>

      {/* Anchor Keyframe Caption */}
      <div className="mb-4 bg-slate-900/80 p-3 rounded-lg border border-slate-800 font-mono text-sm text-cyan-200">
        <span className="text-xs text-slate-500 font-sans block mb-1 uppercase tracking-wider">
          Anchor Keyframe Hypothesis Caption:
        </span>
        "{caption || 'Waiting for stream ingestion...'}"
      </div>

      {/* Claim Pill Tags */}
      <div className="space-y-2">
        {claims.map((claim) => {
          let badgeBg = 'bg-emerald-500/10 border-emerald-500/30 text-emerald-300';
          let icon = <CheckCircle2 className="w-4 h-4 text-emerald-400" />;
          let statusLabel = 'GROUNDED';

          if (claim.is_hallucination) {
            if (claim.reason === 'TRANSIENT_HALLUCINATION') {
              badgeBg = 'bg-amber-500/10 border-amber-500/30 text-amber-300';
              icon = <RefreshCw className="w-4 h-4 text-amber-400 animate-spin-slow" />;
              statusLabel = 'TRANSIENT HALLUCINATION';
            } else {
              badgeBg = 'bg-rose-500/10 border-rose-500/30 text-rose-300';
              icon = <AlertOctagon className="w-4 h-4 text-rose-400" />;
              statusLabel = 'VISUAL HALLUCINATION';
            }
          }

          return (
            <div
              key={claim.claim_id}
              className={`p-3 rounded-lg border flex flex-wrap items-center justify-between gap-2 transition-all ${badgeBg}`}
            >
              <div className="flex items-center space-x-2">
                {icon}
                <span className="font-semibold text-sm">{claim.text}</span>
                <span className="text-xs font-mono px-1.5 py-0.5 bg-slate-900/60 rounded text-slate-400 uppercase">
                  {claim.type}
                </span>
              </div>

              <div className="flex items-center space-x-3 text-xs font-mono">
                <span>Score: {claim.static_score.toFixed(3)}</span>
                <span>Temporal: {(claim.temporal_support * 100).toFixed(0)}%</span>
                <span className="font-bold tracking-wider px-2 py-0.5 rounded bg-slate-900/80">
                  {statusLabel}
                </span>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
