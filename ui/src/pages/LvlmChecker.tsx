import { useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, CheckCircle2, Cpu, Pause, Play } from 'lucide-react';
import { api, CORRUPTION_LABELS, EdgeProfileRow, LvlmFrame, LvlmSummary, lvlmApi, VideoInfo } from '../api';
import { Card, ErrorBox, Pill, Segmented, Stat } from '../components/ui';
import { DrawBox, StreamCanvas } from '../components/StreamCanvas';

const SKY = '#38bdf8';
const pct = (v?: number) => (v === undefined || v !== v ? '–' : `${(100 * v).toFixed(1)}%`);

function Caption({ a }: { a: NonNullable<LvlmFrame['vlm']> }) {
  const bad = new Set(a.verdicts.filter((v) => v.hallucination).map((v) => v.obj));
  const ok = new Set(a.verdicts.filter((v) => !v.hallucination).map((v) => v.obj));
  const parts: React.ReactNode[] = [];
  let pos = 0;
  a.spans.forEach((s, i) => {
    if (s.start > pos) parts.push(a.caption.slice(pos, s.start));
    const word = a.caption.slice(s.start, s.end);
    const cls = s.negated
      ? 'text-slate-400'
      : bad.has(s.obj)
        ? 'rounded bg-rose-500/20 px-1 text-rose-200 underline decoration-rose-400 decoration-wavy'
        : ok.has(s.obj)
          ? 'rounded bg-emerald-500/15 px-1 text-emerald-200'
          : 'text-slate-200';
    parts.push(
      <span key={i} className={cls} title={s.negated ? 'negated mention' : s.obj}>
        {word}
      </span>,
    );
    pos = s.end;
  });
  parts.push(a.caption.slice(pos));
  return <p className="text-base leading-relaxed text-slate-100">“{parts}”</p>;
}

export function LvlmChecker() {
  const [videos, setVideos] = useState<VideoInfo[]>([]);
  const [video, setVideo] = useState('');
  const [model, setModel] = useState('smolvlm-500m');
  const [models, setModels] = useState<{ id: string; checker: boolean }[]>([]);
  const [corruption, setCorruption] = useState('clean');
  const [severity, setSeverity] = useState(3);
  const [running, setRunning] = useState(false);
  const [frame, setFrame] = useState<LvlmFrame | null>(null);
  const [log, setLog] = useState<{ frame: number; obj: string; reason: string; caption: string }[]>([]);
  const [error, setError] = useState('');
  const [summary, setSummary] = useState<Record<string, LvlmSummary> | null>(null);
  const [edge, setEdge] = useState<EdgeProfileRow[] | null>(null);
  const esRef = useRef<EventSource | null>(null);
  const lastVlm = useRef(-1);

  useEffect(() => {
    api.videos().then((r) => {
      setVideos(r.videos);
      setVideo(r.videos.find((v) => v.id.includes('aau_rainsnow'))?.id ?? r.videos[0]?.id ?? '');
    }).catch((e) => setError(`Backend not reachable: ${e.message}. Start it with: python -m uaev.api`));
    lvlmApi.models().then((r) => setModels(r.models)).catch(() => setError('LVLM checker is not available on the backend (is transformers installed?).'));
    lvlmApi.results().then((r) => {
      setSummary(r.results);
      setEdge(r.edge);
    }).catch(() => undefined);
    return () => esRef.current?.close();
  }, []);

  const stop = () => {
    esRef.current?.close();
    esRef.current = null;
    setRunning(false);
  };

  const start = () => {
    if (!video) return;
    stop();
    setError('');
    setFrame(null);
    setLog([]);
    lastVlm.current = -1;
    const es = new EventSource(lvlmApi.streamUrl({ video, model, corruption, severity, start: 0, frames: 600 }));
    esRef.current = es;
    setRunning(true);
    es.onmessage = (ev) => {
      const d: LvlmFrame = JSON.parse(ev.data);
      setFrame(d);
      if (d.vlm && d.vlm.frame !== lastVlm.current) {
        lastVlm.current = d.vlm.frame;
        const bad = d.vlm.verdicts.filter((v) => v.hallucination);
        if (bad.length)
          setLog((l) => [...bad.map((b) => ({ frame: d.vlm!.frame, obj: b.obj, reason: b.reason, caption: d.vlm!.caption })), ...l].slice(0, 30));
      }
    };
    es.addEventListener('end', () => stop());
    es.onerror = () => {
      if (esRef.current) setError('Stream stopped. The checker needs its trained weights: run `python -m uaev.lvlm.bench report`.');
      stop();
    };
  };

  const boxes: DrawBox[] = useMemo(
    () => (frame?.dets ?? []).map((d) => ({ box: d.box, color: SKY, label: `${d.name} ${d.conf.toFixed(2)}` })),
    [frame],
  );
  const a = frame?.vlm ?? null;
  const st = frame?.stats;
  const m = summary?.[model];
  const edgeRows = (edge ?? []).filter((r) => r.model === model);

  return (
    <div className="space-y-5">
      {error && <ErrorBox error={error} />}
      <Card
        title="Edge VLM hallucination checker"
        subtitle="A real on-device vision-language model (SmolVLM) describes the camera feed. Every object it claims is checked against the edge detector's evidence from the last few frames."
        right={
          <button
            type="button"
            onClick={running ? stop : start}
            disabled={!video}
            className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-semibold transition disabled:opacity-40 ${
              running ? 'bg-slate-700 text-slate-100 hover:bg-slate-600' : 'bg-sky-500 text-slate-950 hover:bg-sky-400'
            }`}
          >
            {running ? <Pause size={16} /> : <Play size={16} />} {running ? 'Stop' : 'Start'}
          </button>
        }
      >
        <div className="grid gap-4 md:grid-cols-[minmax(0,320px)_1fr]">
          <div className="space-y-2">
            <label className="block text-xs font-medium text-slate-400">Video</label>
            <select
              value={video}
              onChange={(e) => setVideo(e.target.value)}
              disabled={running}
              className="w-full rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-sm text-slate-100"
            >
              {videos.map((v) => (
                <option key={v.id} value={v.id}>
                  {v.name} · {v.duration_s ?? '?'}s
                </option>
              ))}
            </select>
          </div>
          <div className="space-y-3">
            <div>
              <div className="mb-2 text-xs font-medium text-slate-400">Edge VLM</div>
              <Segmented
                options={(models.length ? models : [{ id: 'smolvlm-500m', checker: true }]).map((x) => ({
                  value: x.id,
                  label: `${x.id.replace('smolvlm-', 'SmolVLM ').toUpperCase()}${x.checker ? '' : ' (untrained)'}`,
                }))}
                value={model}
                onChange={setModel}
                disabled={running}
              />
            </div>
            <div>
              <div className="mb-2 text-xs font-medium text-slate-400">Extra degradation (on top of the real footage)</div>
              <Segmented
                options={Object.entries(CORRUPTION_LABELS).map(([value, label]) => ({ value, label }))}
                value={corruption}
                onChange={setCorruption}
                disabled={running}
              />
            </div>
            {corruption !== 'clean' && (
              <Segmented
                options={[1, 3, 5].map((s) => ({ value: String(s), label: `Level ${s}` }))}
                value={String(severity)}
                onChange={(v) => setSeverity(Number(v))}
                disabled={running}
              />
            )}
          </div>
        </div>
      </Card>

      <div className="grid gap-5 xl:grid-cols-[1.2fr_1fr]">
        <Card title="Camera + edge detector (every frame)" subtitle="Blue boxes: YOLO11n evidence the checker uses" right={frame ? <Pill>{frame.detector_ms.toFixed(0)} ms / frame</Pill> : undefined}>
          <StreamCanvas image={frame?.image} boxes={boxes} placeholder="Press Start. The VLM loads on first use (a few seconds)." />
        </Card>

        <Card
          title="What the VLM says, checked"
          subtitle={a ? `Analysed frame ${a.frame} · ${frame?.vlm_age_frames ?? 0} frames ago · caption ${a.caption_ms.toFixed(0)} ms · probes ${a.probe_ms.toFixed(0)} ms · check ${a.check_ms.toFixed(1)} ms` : 'Waiting for the first VLM result…'}
          right={frame?.vlm_busy ? <Pill tone="warn">VLM thinking…</Pill> : undefined}
        >
          {a ? (
            <div className="space-y-4">
              <Caption a={a} />
              <div className="space-y-2">
                {a.verdicts.length === 0 && <p className="text-sm text-slate-400">No checkable object claims in this answer.</p>}
                {a.verdicts.map((v) => (
                  <div
                    key={v.obj}
                    className={`flex items-start gap-3 rounded-xl border px-3 py-2 ${
                      v.hallucination ? 'border-rose-500/40 bg-rose-500/10' : 'border-emerald-500/30 bg-emerald-500/5'
                    }`}
                  >
                    {v.hallucination ? <AlertTriangle size={18} className="mt-0.5 shrink-0 text-rose-400" /> : <CheckCircle2 size={18} className={`mt-0.5 shrink-0 ${v.det_max >= 0.1 ? 'text-emerald-400' : 'text-amber-400'}`} />}
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2 text-sm">
                        <span className="font-semibold text-slate-100">{v.obj}</span>
                        <span className="text-xs text-slate-400">from {v.source}</span>
                        <span className={`text-xs font-semibold ${v.hallucination ? 'text-rose-300' : v.det_max >= 0.1 ? 'text-emerald-300' : 'text-amber-300'}`}>
                          {v.hallucination ? 'HALLUCINATION' : v.det_max >= 0.1 ? 'grounded' : 'unconfirmed'}
                        </span>
                      </div>
                      <div className="text-xs text-slate-400">{v.reason}</div>
                    </div>
                    <div className="text-right font-mono text-[11px] text-slate-400">
                      <div>VLM {v.p_yes.toFixed(2)}</div>
                      <div>real {v.p_real.toFixed(2)}</div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <p className="text-sm text-slate-400">The detector runs on every frame; the VLM is slower and answers every few frames.</p>
          )}
        </Card>
      </div>

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Stat label="Frames streamed" value={st?.frames ?? 0} />
        <Stat label="VLM answers" value={st?.vlm_runs ?? 0} tone="accent" />
        <Stat label="Object claims checked" value={st?.claims ?? 0} />
        <Stat label="Hallucinations flagged" value={st?.hallucinations ?? 0} tone={st?.hallucinations ? 'bad' : 'default'} />
      </div>

      <div className="grid gap-5 xl:grid-cols-2">
        <Card title="Hallucination alerts" subtitle="Most recent first">
          {log.length ? (
            <ul className="max-h-72 space-y-2 overflow-auto text-sm">
              {log.map((l, i) => (
                <li key={i} className="rounded-lg border border-slate-800 bg-slate-900/60 px-3 py-2">
                  <span className="font-mono text-xs text-slate-500">frame {l.frame}</span>{' '}
                  <span className="font-semibold text-rose-300">{l.obj}</span> <span className="text-slate-400">· {l.reason}</span>
                  <div className="truncate text-xs text-slate-500">“{l.caption}”</div>
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-sm text-slate-400">No hallucinations flagged yet.</p>
          )}
        </Card>

        <Card title="Edge-device budget" subtitle="Measured on this laptop under each board's compute class (emulated). Run `python -m uaev.lvlm.edge` on the board for real numbers." right={<Cpu size={16} className="text-slate-400" />}>
          {edgeRows.length ? (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="text-slate-400">
                  <tr>
                    <th className="py-1 pr-2">Board</th>
                    <th className="py-1 pr-2">Memory</th>
                    <th className="py-1 pr-2">Detector + check</th>
                    <th className="py-1 pr-2">VLM answer</th>
                    <th className="py-1">VLM every</th>
                  </tr>
                </thead>
                <tbody className="font-mono text-slate-200">
                  {edgeRows.map((r) =>
                    r.skipped ? null : (
                      <tr key={r.profile} className="border-t border-slate-800">
                        <td className="py-1.5 pr-2 font-sans">{r.board}</td>
                        <td className={`py-1.5 pr-2 ${r.fits_memory ? 'text-emerald-300' : 'text-rose-300'}`}>
                          {Math.round(r.footprint_mb ?? 0)} / {Math.round(r.ram_budget_mb ?? 0)} MB
                        </td>
                        <td className={`py-1.5 pr-2 ${r.keeps_up_at_10fps ? 'text-emerald-300' : 'text-amber-300'}`}>{r.detector_plus_checker_ms} ms</td>
                        <td className="py-1.5 pr-2">{r.claim_latency_s} s</td>
                        <td className="py-1.5">{r.vlm_caption_every_n_frames} fr</td>
                      </tr>
                    ),
                  )}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="text-sm text-slate-400">No edge measurements yet: run `python -m uaev.lvlm.edge`.</p>
          )}
        </Card>
      </div>

      {m && (
        <Card title={`Benchmark on real labels: ${model}`} subtitle={`AAU RainSnow, ${m.frames} frames × 7 conditions, human labels, leave-one-intersection-out checker`}>
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <Stat label="VLM says 'yes' to absent road object" value={pct(m.pope.all?.hallucination_rate_road)} tone="bad" />
            <Stat label="Caption hallucination (CHAIR_i)" value={pct(m.chair.all?.CHAIR_i)} tone="bad" />
            <Stat label="Hallucinated claims caught" value={pct(m.checker.all.false_claims_caught)} tone="good" hint={`true claims wrongly flagged ${pct(m.checker.all.true_claims_flagged)}`} />
            <Stat
              label="Hallucinated share of claims"
              value={`${pct(m.checker.all.hallucination_share_before)} → ${pct(m.checker.all.hallucination_share_after)}`}
              tone="accent"
              hint={`AUROC checker ${m.checker.auroc_checker.toFixed(3)} vs VLM ${m.checker.auroc_vlm_p_yes.toFixed(3)}`}
            />
          </div>
        </Card>
      )}
    </div>
  );
}
