import React, { useRef, useEffect } from 'react';
import { Play, Pause, Video } from 'lucide-react';

interface VideoPlayerProps {
  isStreaming: boolean;
  onToggleStream: () => void;
  trustScore: number;
  frameStatus: string;
}

export const VideoPlayer: React.FC<VideoPlayerProps> = ({
  isStreaming,
  onToggleStream,
  trustScore,
  frameStatus,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let animationFrameId: number;
    let step = 0;

    const renderHUD = () => {
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      // Background grid / video simulation
      ctx.fillStyle = '#0f172a';
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      // Draw simulated camera feed box
      const boxX = (step * 3) % (canvas.width - 120);
      const boxY = 80;

      // Simulated detection box
      ctx.strokeStyle = trustScore >= 0.6 ? '#10b981' : '#f43f5e';
      ctx.lineWidth = 2;
      ctx.strokeRect(boxX, boxY, 120, 160);

      ctx.fillStyle = trustScore >= 0.6 ? 'rgba(16, 185, 129, 0.2)' : 'rgba(244, 63, 94, 0.2)';
      ctx.fillRect(boxX, boxY, 120, 160);

      // Tag label
      ctx.fillStyle = '#ffffff';
      ctx.font = 'bold 12px Inter, sans-serif';
      ctx.fillText(`Person (24 fps)`, boxX + 8, boxY + 20);

      // Top status overlay
      ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
      ctx.fillRect(0, 0, canvas.width, 36);

      ctx.fillStyle = frameStatus === 'TRUSTED' ? '#34d399' : '#f87171';
      ctx.font = 'bold 13px JetBrains Mono, monospace';
      ctx.fillText(`LIVE 24 FPS STREAM | ${frameStatus} | G(I_t): ${(trustScore * 100).toFixed(1)}%`, 16, 23);

      step++;
      if (isStreaming) {
        animationFrameId = requestAnimationFrame(renderHUD);
      }
    };

    renderHUD();

    return () => {
      cancelAnimationFrame(animationFrameId);
    };
  }, [isStreaming, trustScore, frameStatus]);

  return (
    <div className="glass-panel p-4 rounded-xl mb-6 relative">
      <div className="flex items-center justify-between mb-3 border-b border-slate-800 pb-2">
        <div className="flex items-center space-x-2">
          <Video className="w-5 h-5 text-cyan-400" />
          <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
            24 FPS Video Ingestion & HUD Overlay
          </h3>
        </div>
        <button
          onClick={onToggleStream}
          className={`flex items-center space-x-2 px-3 py-1.5 rounded-lg text-xs font-semibold uppercase transition-all ${
            isStreaming
              ? 'bg-rose-500/20 text-rose-300 border border-rose-500/40 hover:bg-rose-500/30'
              : 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40 hover:bg-emerald-500/30'
          }`}
        >
          {isStreaming ? (
            <>
              <Pause className="w-4 h-4" />
              <span>Pause Stream</span>
            </>
          ) : (
            <>
              <Play className="w-4 h-4" />
              <span>Start 24 FPS Ingestion</span>
            </>
          )}
        </button>
      </div>

      <div className="relative aspect-video bg-slate-950 rounded-lg overflow-hidden border border-slate-800">
        <canvas ref={canvasRef} width={640} height={360} className="w-full h-full object-cover" />
      </div>
    </div>
  );
};
