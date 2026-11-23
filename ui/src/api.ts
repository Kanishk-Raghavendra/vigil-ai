export type Box = [number, number, number, number]; // normalized x1, y1, x2, y2

export interface YoloDet {
  box: Box;
  name: string;
  conf: number;
}

export interface UaevDet extends YoloDet {
  trust: number;
  kept: boolean;
  reasons: string[];
}

export interface FrameQuality {
  lap_var: number;
  noise: number;
  brightness: number;
  contrast: number;
  blockiness: number;
}

export interface FramePayload {
  frame: number;
  time: number;
  image: string;
  yolo: YoloDet[];
  uaev: UaevDet[];
  quality: FrameQuality;
  detector_ms: number;
  wrapper_ms: number;
  totals: { yolo: number; uaev: number; frames: number };
  gate?: string;
}

export interface GateOption {
  id: string;
  label: string;
  use: string;
  name: string;
  features: number;
  physics: boolean;
}

export interface StudyMethod {
  tp: number;
  fp: number;
  recall: number;
  precision: number;
  fp_per_frame: number;
  auroc: number;
  fp_change_vs_tuned_conf?: number;
  fp_change_ci95?: [number, number];
  recall_change_vs_tuned_conf?: number;
}

export interface StudyLoio {
  n_test_frames: number;
  n_gt: number;
  methods: Record<string, StudyMethod>;
  best_gate: string;
  per_site: { site: string; frames: number; fp_conf: number; fp_best: number; tp_conf: number; tp_best: number }[];
}

export interface Study {
  source: string | null;
  E1?: { total_yolo_false_alarms: number; by_type: Record<string, Record<string, number>> };
  E2?: Record<string, { fp_change: number; fp_change_matched: number; auroc_gate: number; auroc_conf: number }>;
  E3?: {
    yolo: { fp: number; recall: number };
    auroc_conf: number;
    gates: Record<string, { auroc: number; fp_change_at_yolo_recall: number; fp_change_deployed: number; recall_change_deployed: number }>;
  };
  E4?: StudyLoio;
  E5?: StudyLoio;
  E6?: StudyLoio;
}

export interface VideoInfo {
  id: string;
  name: string;
  frames: number;
  fps: number;
  width: number;
  height: number;
  duration_s: number | null;
  size_mb: number;
  uploaded: boolean;
}

export interface Summary {
  tp: number;
  fp: number;
  num_gt: number;
  frames: number;
  precision: number;
  recall: number;
  f1: number;
  fp_per_frame: number;
}

export interface Results {
  operating_points: Record<string, Record<string, Summary>>;
  ranking: Record<string, { auroc: number; ap_true_det: number }>;
  ece_physics_full?: number;
  latency_ms: Record<string, number>;
  info: {
    videos: number;
    frames_per_cond: number;
    n_corr: number;
    severities: number[];
    n_dets: number;
    n_tp: number;
    n_fp: number;
    n_ign: number;
  };
  per_condition: Array<Record<string, number | string>>;
  unseen: Array<Record<string, number | string>>;
  source: string;
}

export interface GateInfo {
  name: string;
  threshold: number;
  physics: boolean;
  z_clip: number;
  weights: { feature: string; label: string; weight: number }[];
}

export interface RealSummary {
  tp: number;
  fp: number;
  recall: number;
  precision: number;
  fp_per_frame: number;
}

export interface RealRun {
  name: string;
  setup: {
    format: string;
    sequences: string[];
    frames: number;
    gt_boxes: number;
    video_context: boolean;
    corruption: string;
    severity: number;
    gate: string;
    gate_threshold: number;
    tags: Record<string, string>;
  };
  'stock_yolo_conf_0.25': RealSummary;
  gate_deployed_threshold: RealSummary;
  yolo_conf_matched_to_gate_recall: RealSummary & { threshold: number };
  ranking: { yolo_conf: { auroc: number; ap_true_det: number }; gate_trust: { auroc: number; ap_true_det: number } } | null;
  implausible_classes: { stock_yolo_alerts: number; gate_kept: number; by_class: Record<string, number> };
  per_sequence: Array<{
    sequence: string;
    frames: number;
    gt: number;
    brightness: number;
    yolo_fp_per_frame: number;
    gate_fp_per_frame: number;
    yolo_recall: number;
    gate_recall: number;
  }>;
}

export interface PaperMethod {
  recall: number;
  precision: number;
  fp_per_frame: number;
  auroc: number;
  fp_change?: number;
  fp_change_ci95?: [number, number];
  fp_change_equal_tp?: number;
  recall_change?: number;
}

export interface PaperStudy {
  source: string | null;
  runs: Record<string, {
    dataset: string;
    detector: string;
    error_anatomy: Record<string, number>;
    logo: Record<string, Record<string, PaperMethod> & { _n?: unknown }>;
  }>;
  transfer?: Record<string, Record<string, PaperMethod>>;
}

export const METHOD_LABELS: Record<string, string> = {
  yolo_conf: 'Stock YOLO11n (conf ≥ 0.25)',
  rule_quality: 'Quality rule ("suppress if degraded")',
  learned_conf_geom: 'Learned · confidence + geometry',
  learned_quality: 'Learned · + image quality',
  learned_temporal: 'Learned · + temporal persistence',
  learned_full: 'Learned · all cues (unconstrained)',
  learned_full_no_class: 'Learned · all cues, no class prior',
  physics_full: 'Physics-constrained gate (deployed)',
};

export const CORRUPTION_LABELS: Record<string, string> = {
  clean: 'Clean',
  low_light: 'Low light',
  gaussian_noise: 'Sensor noise',
  motion_blur: 'Motion blur',
  defocus_blur: 'Defocus',
  jpeg: 'Compression',
  rain: 'Rain',
  fog: 'Fog',
};

async function getJSON<T>(url: string): Promise<T> {
  const r = await fetch(url);
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try {
      msg = (await r.json()).detail ?? msg;
    } catch {
      /* not json */
    }
    throw new Error(msg);
  }
  return r.json() as Promise<T>;
}

export const api = {
  health: () => getJSON<{ status: string; weights: string; device: string | null; gate_name: string | null; weights_present: boolean; gate_present: boolean }>('/api/health'),
  videos: () => getJSON<{ videos: VideoInfo[] }>('/api/videos'),
  corruptions: () => getJSON<{ corruptions: string[]; severities: number[] }>('/api/corruptions'),
  results: () => getJSON<Results>('/api/results'),
  gate: (g = 'synthetic') => getJSON<GateInfo>(`/api/gate?gate=${g}`),
  gates: () => getJSON<{ gates: GateOption[]; auto: string }>('/api/gates'),
  study: () => getJSON<Study>('/api/results/study'),
  paper: () => getJSON<PaperStudy>('/api/results/paper'),
  real: () => getJSON<{ source: string | null; runs: RealRun[] }>('/api/results/real'),
  thumbnail: (video: string, frame = 0) => `/api/videos/thumbnail?video=${encodeURIComponent(video)}&frame=${frame}`,
  async upload(file: File): Promise<{ id: string }> {
    const fd = new FormData();
    fd.append('file', file);
    const r = await fetch('/api/videos', { method: 'POST', body: fd });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail ?? 'upload failed');
    return r.json();
  },
  streamUrl: (p: { video: string; corruption: string; severity: number; start: number; frames: number; gate: string }) =>
    `/api/stream?video=${encodeURIComponent(p.video)}&corruption=${p.corruption}&severity=${p.severity}&start=${p.start}&frames=${p.frames}&gate=${p.gate}`,
};

export const pct = (x: number, d = 1) => `${(100 * x).toFixed(d)}%`;
