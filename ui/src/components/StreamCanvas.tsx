import { useEffect, useRef } from 'react';
import type { Box } from '../api';

export interface DrawBox {
  box: Box;
  label: string;
  color: string;
  dashed?: boolean;
}

/** Draws a JPEG frame (data URL) with normalized boxes on a responsive canvas. */
export function StreamCanvas({ image, boxes, placeholder }: { image?: string; boxes: DrawBox[]; placeholder?: string }) {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas || !image) return;
    const img = new Image();
    img.onload = () => {
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.drawImage(img, 0, 0);
      const W = canvas.width;
      const H = canvas.height;
      const font = Math.max(11, Math.round(W / 85));
      ctx.font = `600 ${font}px Inter, sans-serif`;
      for (const b of boxes) {
        const [x1, y1, x2, y2] = [b.box[0] * W, b.box[1] * H, b.box[2] * W, b.box[3] * H];
        ctx.strokeStyle = b.color;
        ctx.lineWidth = Math.max(2, W / 480);
        ctx.setLineDash(b.dashed ? [6, 4] : []);
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        ctx.setLineDash([]);
        const tw = ctx.measureText(b.label).width + 8;
        const th = font + 6;
        const ty = y1 - th < 0 ? y1 : y1 - th;
        ctx.fillStyle = b.color;
        ctx.globalAlpha = b.dashed ? 0.75 : 0.95;
        ctx.fillRect(x1, ty, tw, th);
        ctx.globalAlpha = 1;
        ctx.fillStyle = '#fff';
        ctx.fillText(b.label, x1 + 4, ty + font);
      }
    };
    img.src = image;
  }, [image, boxes]);

  return (
    <div className="relative aspect-video w-full overflow-hidden rounded-xl bg-slate-950">
      {image ? (
        <canvas ref={ref} className="h-full w-full object-contain" />
      ) : (
        <div className="flex h-full items-center justify-center px-6 text-center text-sm text-slate-500">
          {placeholder ?? 'Press Start to stream'}
        </div>
      )}
    </div>
  );
}
