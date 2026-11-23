import { useEffect, useMemo, useRef, useState } from 'react';
import { Area, AreaChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Pause, Play, Upload } from 'lucide-react';
import { api, CORRUPTION_LABELS, FramePayload, GateOption, VideoInfo } from '../api';
import { Card, ErrorBox, Meter, Pill, Segmented, Stat } from '../components/ui';
import { DrawBox, StreamCanvas } from '../components/StreamCanvas';

const RED = '#f43f5e';
const GREEN = '#10b981';

interface HistPoint {
  t: number;
  yolo: number;
  uaev: number;
}

export function LiveDemo() {
  const [videos, setVideos] = useState<VideoInfo[]>([]);
  const [video, setVideo] = useState('');
  const [corruption, setCorruption] = useState('rain');
  const [severity, setSeverity] = useState(3);
  const [start, setStart] = useState(300);
  const [running, setRunning] = useState(false);
  const [frame, setFrame] = useState<FramePayload | null>(null);
  const [hist, setHist] = useState<HistPoint[]>([]);
  const [reasons, setReasons] = useState<Record<string, number>>({});
  const [error, setError] = useState('');
  const [uploading, setUploading] = useState(false);
  const [gate, setGate] = useState('auto');
  const [gates, setGates] = useState<GateOption[]>([]);
  const esRef = useRef<EventSource | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const loadVideos = (select?: string) =>
    api.videos().then((r) => {
      setVideos(r.videos);
      const preferred = select ?? r.videos.find((v) => v.name.startsWith('VIRAT_S_0502'))?.id ?? r.videos[0]?.id ?? '';
      setVideo((cur) => (select ? select : cur || preferred));
    }).catch((e) => setError(`Backend not reachable: ${e.message}. Start it with: python -m uaev.api`));

  useEffect(() => {
    loadVideos();
    api.gates().then((r) => setGates(r.gates)).catch(() => undefined);
    return () => esRef.current?.close();
  }, []);

  const effectiveGate = gate === 'auto' ? (corruption !== 'clean' ? 'synthetic' : 'real') : gate;
  const gateInfo = gates.find((g) => g.id === (frame?.gate ?? effectiveGate));

  const current = videos.find((v) => v.id === video);

  const stop = () => {
    esRef.current?.close();
    esRef.current = null;
    setRunning(false);
  };

  const startStream = () => {
    if (!video) return;
    stop();
    setError('');
    setHist([]);
    setReasons({});
    setFrame(null);
    const es = new EventSource(api.streamUrl({ video, corruption, severity, start, frames: 300, gate }));
    esRef.current = es;
    setRunning(true);
    es.onmessage = (ev) => {
      const d: FramePayload = JSON.parse(ev.data);
      setFrame(d);
      setHist((h) => [...h.slice(-80), { t: d.time, yolo: d.yolo.length, uaev: d.uaev.filter((x) => x.kept).length }]);
      const sup = d.uaev.filter((x) => !x.kept);
      if (sup.length) {
        setReasons((r) => {
          const n = { ...r };
          for (const s of sup) {
            const k = s.reasons[0] ?? 'low overall trust';
            n[k] = (n[k] ?? 0) + 1;
          }
          return n;
        });
      }
    };
    es.addEventListener('end', () => stop());
    es.onerror = () => {
      if (esRef.current) setError('Stream interrupted. Is the backend still running?');
      stop();
    };
  };

  const onUpload = async (f: File | undefined) => {
    if (!f) return;
    setUploading(true);
    setError('');
    try {
      const { id } = await api.upload(f);
      await loadVideos(id);
      setStart(0);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setUploading(false);
    }
  };

  const yoloBoxes: DrawBox[] = useMemo(
    () => (frame?.yolo ?? []).map((d) => ({ box: d.box, color: RED, label: `${d.name} ${d.conf.toFixed(2)}` })),
    [frame],
  );
  const uaevBoxes: DrawBox[] = useMemo(
    () =>
      (frame?.uaev ?? []).map((d) =>
        d.kept
          ? { box: d.box, color: GREEN, label: `${d.name} · trust ${d.trust.toFixed(2)}` }
          : { box: d.box, color: RED, dashed: true, label: `✕ ${d.name}` },
      ),
    [frame],
  );

  const totals = frame?.totals ?? { yolo: 0, uaev: 0, frames: 0 };
  const change = totals.yolo ? totals.uaev / totals.yolo - 1 : 0;
  const keptNow = frame?.uaev.filter((d) => d.kept).length ?? 0;
  const suppressedNow = frame?.uaev.filter((d) => !d.kept) ?? [];
  const reasonList = Object.entries(reasons).sort((a, b) => b[1] - a[1]);
  const reasonMax = reasonList[0]?.[1] ?? 1;

  const sevOptions = [1, 2, 3, 4, 5].map((s) => ({ value: String(s), label: `Level ${s}` }));

  return (
    <div className="space-y-5">
      {error && <ErrorBox error={error} />}

      <Card
        title="Scenario"
        subtitle="Pick real CCTV footage, add a degradation, and compare what each system would alert on."
        right={
          <button
            type="button"
            onClick={running ? stop : startStream}
            disabled={!video}
            className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-semibold transition disabled:opacity-40 ${
              running ? 'bg-slate-700 text-slate-100 hover:bg-slate-600' : 'bg-sky-500 text-slate-950 hover:bg-sky-400'
            }`}
          >
            {running ? <Pause size={16} /> : <Play size={16} />} {running ? 'Stop' : 'Start'}
          </button>
        }
      >
        <div className="grid gap-5 lg:grid-cols-[320px_1fr]">
          <div className="space-y-3">
            <label className="block text-xs font-medium text-slate-400">Video</label>
            <select
              value={video}
              onChange={(e) => setVideo(e.target.value)}
              disabled={running}
              className="w-full rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-sm text-slate-100"
            >
              {videos.map((v) => (
                <option key={v.id} value={v.id}>
                  {v.uploaded ? '⬆ ' : ''}
                  {v.name} · {v.duration_s ?? '?'}s
                </option>
              ))}
            </select>
            {current && (
              <img src={api.thumbnail(current.id, Math.min(start, current.frames - 1))} alt="" className="w-full rounded-lg border border-slate-800" />
            )}
            <div className="flex items-center gap-2">
              <input ref={fileRef} type="file" accept="video/*" hidden onChange={(e) => onUpload(e.target.files?.[0])} />
              <button
                type="button"
                onClick={() => fileRef.current?.click()}
                disabled={uploading || running}
                className="inline-flex items-center gap-2 rounded-lg border border-slate-700 px-3 py-1.5 text-xs text-slate-300 hover:border-slate-500 disabled:opacity-50"
              >
                <Upload size={14} /> {uploading ? 'Uploading…' : 'Upload your own clip'}
              </button>
              {current && <span className="text-xs text-slate-500">{current.width}×{current.height} · {current.fps} fps</span>}
            </div>
          </div>

          <div className="space-y-4">
            <div>
              <div className="mb-2 text-xs font-medium text-slate-400">Degradation</div>
              <Segmented
                options={Object.entries(CORRUPTION_LABELS).map(([value, label]) => ({ value, label }))}
                value={corruption}
                onChange={setCorruption}
                disabled={running}
              />
            </div>
            <div>
              <div className="mb-2 text-xs font-medium text-slate-400">Severity</div>
              <Segmented options={sevOptions} value={String(severity)} onChange={(v) => setSeverity(Number(v))} disabled={running || corruption === 'clean'} />
            </div>
            <div>
              <div className="mb-2 text-xs font-medium text-slate-400">Trust gate</div>
              <Segmented
                options={[
                  { value: 'auto', label: 'Auto' },
                  ...gates.map((g) => ({ value: g.id, label: g.id === 'real' ? 'Real-weather trained' : 'Synthetic trained' })),
                ]}
                value={gate}
                onChange={setGate}
                disabled={running}
              />
              {gateInfo && (
                <p className="mt-1.5 text-xs text-slate-500">
                  {gate === 'auto' && <span className="text-slate-400">Auto → </span>}
                  <span className="text-slate-300">{gateInfo.label}.</span> {gateInfo.use}
                </p>
              )}
            </div>
            <div className="max-w-md">
              <div className="mb-2 flex justify-between text-xs">
                <span className="font-medium text-slate-400">Start position</span>
                <span className="font-mono text-slate-300">
                  frame {start}
                  {current?.fps ? ` · ${(start / current.fps).toFixed(1)}s` : ''}
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={Math.max(0, (current?.frames ?? 1) - 100)}
                step={10}
                value={start}
                disabled={running}
                onChange={(e) => setStart(Number(e.target.value))}
                className="w-full accent-sky-500"
              />
            </div>
            <p className="text-xs leading-relaxed text-slate-500">
              Streams 300 frames at 10 fps (every 3rd frame, matching training). Left: every YOLO detection with confidence ≥ 0.25, i.e. what
              raises an alarm today. Right: the wrapper keeps trusted detections (green) and suppresses the rest with a reason (red dashed).
            </p>
          </div>
        </div>
      </Card>

      <div className="grid gap-5 xl:grid-cols-2">
        <Card title="Stock YOLO11n" right={<Pill tone="bad">{frame?.yolo.length ?? 0} alerts this frame</Pill>}>
          <StreamCanvas image={frame?.image} boxes={yoloBoxes} />
        </Card>
        <Card
          title={`With uncertainty-aware wrapper${frame?.gate ? ` · ${frame.gate === 'real' ? 'real-weather gate' : 'synthetic gate'}` : ''}`}
          right={
            <div className="flex gap-2">
              <Pill tone="good">{keptNow} alerts</Pill>
              <Pill>{suppressedNow.length} suppressed</Pill>
            </div>
          }
        >
          <StreamCanvas image={frame?.image} boxes={uaevBoxes} />
        </Card>
      </div>

      <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
        <Stat label="Alerts · stock YOLO" value={totals.yolo} tone="bad" hint={`${totals.frames} frames`} />
        <Stat label="Alerts · wrapper" value={totals.uaev} tone="good" />
        <Stat
          label="Alerts vs stock YOLO"
          value={totals.yolo ? `${change > 0 ? '+' : ''}${(100 * change).toFixed(0)}%` : '—'}
          tone={change < 0 ? 'good' : change > 0 ? 'bad' : 'accent'}
          hint={change > 0 ? 'wrapper also keeps real low-confidence objects' : 'this clip, live'}
        />
        <Stat label="Detector" value={frame ? `${frame.detector_ms.toFixed(0)} ms` : '—'} hint="YOLO11n per frame" />
        <Stat label="Wrapper overhead" value={frame ? `${frame.wrapper_ms.toFixed(1)} ms` : '—'} hint="quality + temporal + gate" />
      </div>

      <div className="grid gap-5 lg:grid-cols-3">
        <Card title="Alerts per frame" subtitle="Red: stock YOLO · Green: wrapper" className="lg:col-span-2">
          <div className="h-56">
            <ResponsiveContainer>
              <AreaChart data={hist} margin={{ left: -20, right: 8, top: 4 }}>
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
                <XAxis dataKey="t" stroke="#64748b" fontSize={11} tickFormatter={(v) => `${Number(v).toFixed(0)}s`} />
                <YAxis stroke="#64748b" fontSize={11} allowDecimals={false} />
                <Tooltip contentStyle={{ background: '#0f172a', border: '1px solid #334155', fontSize: 12 }} labelFormatter={(v) => `t = ${v}s`} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Area type="monotone" dataKey="yolo" name="Stock YOLO" stroke={RED} fill={RED} fillOpacity={0.15} isAnimationActive={false} />
                <Area type="monotone" dataKey="uaev" name="Wrapper" stroke={GREEN} fill={GREEN} fillOpacity={0.2} isAnimationActive={false} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </Card>
        <Card title="Frame quality" subtitle="Measured live on the degraded frame">
          {frame ? (
            <div className="space-y-3">
              <Meter label="Sharpness (Laplacian var.)" value={frame.quality.lap_var} max={2500} fmt={(v) => v.toFixed(0)} />
              <Meter label="Sensor noise σ" value={frame.quality.noise} max={25} invert />
              <Meter label="Brightness" value={frame.quality.brightness} max={255} fmt={(v) => v.toFixed(0)} />
              <Meter label="Contrast" value={frame.quality.contrast} max={80} />
              <Meter label="Compression blockiness" value={Math.max(0, frame.quality.blockiness - 1)} max={1.5} fmt={() => frame.quality.blockiness.toFixed(2)} invert />
            </div>
          ) : (
            <p className="text-sm text-slate-500">Waiting for frames…</p>
          )}
        </Card>
      </div>

      <div className="grid gap-5 lg:grid-cols-2">
        <Card title="Why alerts were suppressed" subtitle="Main reason per suppressed detection, whole clip so far">
          {reasonList.length ? (
            <ul className="space-y-2.5">
              {reasonList.slice(0, 8).map(([r, n]) => (
                <li key={r}>
                  <div className="flex justify-between text-xs">
                    <span className="text-slate-300">{r}</span>
                    <span className="font-mono text-slate-400">{n}</span>
                  </div>
                  <div className="mt-1 h-1.5 rounded-full bg-slate-800">
                    <div className="h-1.5 rounded-full bg-rose-500/70" style={{ width: `${(100 * n) / reasonMax}%` }} />
                  </div>
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-sm text-slate-500">Nothing suppressed yet.</p>
          )}
        </Card>
        <Card title="Current frame decisions" subtitle="Every would-be alert and the wrapper's trust score">
          <div className="max-h-64 overflow-auto">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 bg-slate-900 text-slate-400">
                <tr>
                  <th className="py-1.5 font-medium">Object</th>
                  <th className="font-medium">YOLO conf</th>
                  <th className="font-medium">Trust</th>
                  <th className="font-medium">Decision</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800">
                {(frame?.uaev ?? []).slice().sort((a, b) => b.trust - a.trust).map((d, i) => (
                  <tr key={i}>
                    <td className="py-1.5 text-slate-200">{d.name}</td>
                    <td className="font-mono text-slate-400">{d.conf.toFixed(2)}</td>
                    <td>
                      <div className="flex items-center gap-2">
                        <div className="h-1.5 w-16 rounded-full bg-slate-800">
                          <div className={`h-1.5 rounded-full ${d.kept ? 'bg-emerald-500' : 'bg-rose-500'}`} style={{ width: `${d.trust * 100}%` }} />
                        </div>
                        <span className="font-mono text-slate-300">{d.trust.toFixed(2)}</span>
                      </div>
                    </td>
                    <td>{d.kept ? <span className="text-emerald-400">alert</span> : <span className="text-rose-300">suppressed · {d.reasons[0] ?? 'low trust'}</span>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {!frame?.uaev.length && <p className="py-3 text-sm text-slate-500">No candidate alerts in this frame.</p>}
          </div>
        </Card>
      </div>
    </div>
  );
}
