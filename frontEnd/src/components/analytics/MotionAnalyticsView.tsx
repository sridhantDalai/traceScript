import React, { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowLeft, Compass, Gauge, Loader2, Pause, Play, RotateCcw, Timer, Waypoints } from 'lucide-react';
import { getTrajectory } from '../../api/client';
import type { AnalysisJob, TrajectorySample } from '../../types/analysis';
import { formatDurationPrecise } from '../../utils/formatters';

interface MotionAnalyticsViewProps {
  job: AnalysisJob;
  onBackToResults: () => void;
  onAnalyzeAnother: () => void;
}

interface Pt {
  i: number;
  t: number; // ms from start
  x: number; // 0..100 canvas units
  y: number;
  speed: number;
  dir: number | null;
  status: TrajectorySample['tracking_status'];
}

const CANVAS_W = 100;
const CANVAS_H = 70;

export const MotionAnalyticsView: React.FC<MotionAnalyticsViewProps> = ({ job, onBackToResults, onAnalyzeAnother }) => {
  const res = job.result!;
  const an = res.analytics;
  const seg = res.segmentation;
  const [samples, setSamples] = useState<TrajectorySample[] | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  useEffect(() => {
    getTrajectory(job.analysis_id)
      .then((r) => setSamples(r.samples))
      .catch((e) => setLoadError(e instanceof Error ? e.message : String(e)));
  }, [job.analysis_id]);

  const t0 = samples?.[0]?.timestamp_ms ?? 0;
  const totalMs = samples && samples.length > 1 ? samples[samples.length - 1].timestamp_ms - t0 : an.total_duration_ms;

  // Fit smoothed, camera-stabilised coordinates into the canvas, preserving aspect ratio.
  const points: Pt[] = useMemo(() => {
    if (!samples) return [];
    const v = samples.filter((s) => s.x_smooth != null && s.y_smooth != null);
    if (!v.length) return [];
    const xs = v.map((s) => s.x_smooth as number);
    const ys = v.map((s) => s.y_smooth as number);
    const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
    const scale = Math.min((CANVAS_W - 8) / Math.max(1e-6, maxX - minX), (CANVAS_H - 8) / Math.max(1e-6, maxY - minY));
    const ox = (CANVAS_W - (maxX - minX) * scale) / 2;
    const oy = (CANVAS_H - (maxY - minY) * scale) / 2;
    return samples.map((s, i) => ({
      i,
      t: s.timestamp_ms - t0,
      x: s.x_smooth == null ? NaN : ox + ((s.x_smooth as number) - minX) * scale,
      y: s.y_smooth == null ? NaN : oy + ((s.y_smooth as number) - minY) * scale,
      speed: s.speed ?? 0,
      dir: s.direction_deg,
      status: s.tracking_status,
    }));
  }, [samples, t0]);

  const [scrubberMs, setScrubberMs] = useState<number>(0);
  const [isReplaying, setIsReplaying] = useState(false);
  const [hoveredMs, setHoveredMs] = useState<number | null>(null);
  const [showPauses, setShowPauses] = useState(true);
  const [showTurns, setShowTurns] = useState(true);
  const rafRef = useRef<number | null>(null);
  const scrubRef = useRef(0);
  scrubRef.current = scrubberMs;

  useEffect(() => setScrubberMs(totalMs), [totalMs]);

  useEffect(() => {
    if (!isReplaying) return;
    const startClock = performance.now();
    const startOffset = scrubRef.current >= totalMs ? 0 : scrubRef.current;
    const tick = (now: number) => {
      const next = Math.min(totalMs, startOffset + (now - startClock));
      setScrubberMs(next);
      if (next < totalMs) rafRef.current = requestAnimationFrame(tick);
      else setIsReplaying(false);
    };
    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, [isReplaying, totalMs]);

  const activeMs = hoveredMs ?? scrubberMs;
  const visible = points.filter((p) => p.t <= activeMs);

  // Path pieces: solid for detected, dashed where the motion model bridged a short gap; breaks at lost frames.
  const paths = useMemo(() => {
    const solid: string[] = [];
    const dashed: string[] = [];
    for (let k = 1; k < visible.length; k++) {
      const a = visible[k - 1], b = visible[k];
      if (!Number.isFinite(a.x) || !Number.isFinite(b.x)) continue;
      const d = `M ${a.x.toFixed(2)} ${a.y.toFixed(2)} L ${b.x.toFixed(2)} ${b.y.toFixed(2)}`;
      (a.status === 'predicted' || b.status === 'predicted' ? dashed : solid).push(d);
    }
    return { solid: solid.join(' '), dashed: dashed.join(' ') };
  }, [visible]);

  const current = [...visible].reverse().find((p) => Number.isFinite(p.x));
  const cursor = useMemo(() => {
    if (!points.length) return null;
    let best = points[0];
    for (const p of points) if (Math.abs(p.t - activeMs) < Math.abs(best.t - activeMs)) best = p;
    return best;
  }, [points, activeMs]);

  // speed chart
  const chartW = 680, chartH = 210, padL = 48, padR = 16, padT = 16, padB = 28;
  const plotW = chartW - padL - padR, plotH = chartH - padT - padB;
  const maxSpeed = Math.max(50, Math.ceil((an.peak_speed_px_s * 1.1) / 25) * 25);
  const speedLine = useMemo(() => {
    let d = '';
    let pen = false;
    for (const p of points) {
      if (!Number.isFinite(p.x)) {
        pen = false;
        continue;
      }
      const x = padL + (p.t / Math.max(1, totalMs)) * plotW;
      const y = padT + plotH - (Math.min(maxSpeed, p.speed) / maxSpeed) * plotH;
      d += `${pen ? 'L' : 'M'} ${x.toFixed(1)} ${y.toFixed(1)} `;
      pen = true;
    }
    return d;
  }, [points, totalMs, plotW, plotH, maxSpeed]);
  const tx = (ms: number) => padL + (ms / Math.max(1, totalMs)) * plotW;
  const segT = (ms: number) => ms - t0;

  const pauses = seg.segments.filter((s) => s.kind === 'pause');
  const gaps = seg.segments.filter((s) => s.kind === 'tracking_gap');
  const maxShare = Math.max(15, ...an.direction_bins.map((b) => b.share_percent));
  const turnSet = new Set(an.direction_change_indices);

  const onChartMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const rel = ((e.clientX - r.left) / r.width) * chartW;
    setHoveredMs(Math.round(((Math.max(padL, Math.min(padL + plotW, rel)) - padL) / plotW) * totalMs));
  };

  return (
    <section className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-4">
        <div>
          <span className="inline-flex items-center rounded-full bg-[#e6f3fe] text-[#0075de] px-3 py-1 text-[12px] font-medium mb-2">
            Measured motion analytics · {res.tracking.assessment.tracked_point === 'pen_tip' ? 'pen tip' : 'pen upper end'}
          </span>
          <h2 className="text-[28px] sm:text-[36px] font-semibold tracking-[-0.03em] leading-[1.12] text-black">
            How the pen actually moved
          </h2>
          <p className="font-editorial text-[17px] leading-[1.56] text-[#615d59] mt-1 max-w-3xl">
            Positions are camera-stabilised image pixels of the tracked point. Pen-on-paper contact is not observable here, so
            the path is not split into strokes and lifts; pauses are low-speed intervals, not assumed letter boundaries.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button type="button" onClick={onBackToResults} className="inline-flex items-center gap-1.5 rounded-[8px] bg-[#e6f3fe] hover:bg-[#d5eafd] text-[#0075de] text-[14px] font-medium px-[14px] py-[7px] cursor-pointer">
            <ArrowLeft className="w-4 h-4" />
            <span>Back to Results</span>
          </button>
          <button type="button" onClick={onAnalyzeAnother} className="inline-flex items-center gap-1.5 rounded-[8px] bg-[#0075de] hover:bg-[#097fe8] text-white text-[14px] font-medium px-[15px] py-[7px] cursor-pointer">
            New Video
          </button>
        </div>
      </div>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="paper-card p-5">
          <div className="flex items-center justify-between text-[#757575]"><span className="text-[12px] font-medium">Duration</span><Timer className="w-4 h-4 text-[#0075de]" /></div>
          <p className="text-[28px] font-bold tracking-[-0.03em] text-black tabular-nums mt-2">{formatDurationPrecise(an.total_duration_ms)}</p>
          <p className="text-[12px] text-[#615d59] mt-1 tabular-nums">
            {formatDurationPrecise(an.moving_duration_ms)} moving · {formatDurationPrecise(an.pause_duration_ms)} paused
            {an.gap_duration_ms > 0 ? ` · ${formatDurationPrecise(an.gap_duration_ms)} untracked` : ''}
          </p>
        </div>
        <div className="paper-card p-5">
          <div className="flex items-center justify-between text-[#757575]"><span className="text-[12px] font-medium">Speed (tracked point)</span><Gauge className="w-4 h-4 text-[#097fe8]" /></div>
          <p className="text-[28px] font-bold tracking-[-0.03em] text-black tabular-nums mt-2">{an.median_speed_px_s} <span className="text-[15px] font-medium text-[#757575]">px/s</span></p>
          <p className="text-[12px] text-[#615d59] mt-1 tabular-nums">median · p99 {an.peak_speed_px_s} px/s · noise floor {seg.noise_floor_speed} px/s</p>
        </div>
        <div className="paper-card p-5">
          <div className="flex items-center justify-between text-[#757575]"><span className="text-[12px] font-medium">Direction changes</span><Compass className="w-4 h-4 text-[#f64932]" /></div>
          <p className="text-[28px] font-bold tracking-[-0.03em] text-black tabular-nums mt-2">{an.direction_change_count}</p>
          <p className="text-[12px] text-[#615d59] mt-1">turns ≥ {an.direction_change_threshold_deg}° while moving</p>
        </div>
        <div className="paper-card p-5">
          <div className="flex items-center justify-between text-[#757575]"><span className="text-[12px] font-medium">Pauses / segments</span><Waypoints className="w-4 h-4 text-[#ffb110]" /></div>
          <p className="text-[28px] font-bold tracking-[-0.03em] text-black tabular-nums mt-2">{an.pause_count}</p>
          <p className="text-[12px] text-[#615d59] mt-1 tabular-nums">
            {an.movement_segment_count} movement segments · {seg.candidate_boundaries.length} candidate boundaries
          </p>
        </div>
      </div>

      <div className="paper-card p-6 space-y-4">
        <div className="flex flex-col md:flex-row md:items-center md:justify-between gap-3">
          <div>
            <h3 className="text-[22px] font-bold tracking-[-0.242px] text-black">Tracked point trajectory</h3>
            <p className="text-[14px] text-[#615d59] mt-0.5">Smoothed path; dashed where a short tracking gap was bridged; breaks where tracking was lost.</p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button type="button" onClick={() => setShowPauses((v) => !v)} className={`rounded-full px-3 py-1 text-[12px] font-medium border cursor-pointer ${showPauses ? 'bg-[#ffb110] text-black border-[#ffb110]' : 'bg-white text-black/70 border-black/15'}`}>
              Pauses ({pauses.length})
            </button>
            <button type="button" onClick={() => setShowTurns((v) => !v)} className={`rounded-full px-3 py-1 text-[12px] font-medium border cursor-pointer ${showTurns ? 'bg-[#f64932] text-white border-[#f64932]' : 'bg-white text-black/70 border-black/15'}`}>
              Direction changes ({an.direction_change_count})
            </button>
          </div>
        </div>

        <div className="rounded-[12px] border border-black/[0.08] notebook-grid-bg p-3 sm:p-4 min-h-[260px] flex items-center justify-center">
          {loadError ? (
            <p className="text-[13px] text-[#e32d14]">Could not load trajectory: {loadError}</p>
          ) : !samples ? (
            <Loader2 className="w-5 h-5 animate-spin text-[#0075de]" />
          ) : (
            <svg viewBox={`0 0 ${CANVAS_W} ${CANVAS_H}`} className="w-full h-[280px] sm:h-[340px]" role="img" aria-label="Measured pen trajectory">
              <path
                d={points.filter((p) => Number.isFinite(p.x)).map((p, k) => `${k ? 'L' : 'M'} ${p.x.toFixed(2)} ${p.y.toFixed(2)}`).join(' ')}
                fill="none" stroke="rgba(0,0,0,0.08)" strokeWidth="0.45"
              />
              <path d={paths.solid} fill="none" stroke="#0075de" strokeWidth="0.75" strokeLinecap="round" />
              <path d={paths.dashed} fill="none" stroke="#62aef0" strokeWidth="0.6" strokeDasharray="1 1" />
              {showTurns &&
                visible.filter((p) => turnSet.has(p.i) && Number.isFinite(p.x)).map((p) => (
                  <circle key={`turn-${p.i}`} cx={p.x} cy={p.y} r="0.7" fill="#f64932" />
                ))}
              {showPauses &&
                pauses.filter((s) => segT(s.start_ms) <= activeMs).map((s) => {
                  const p = points[Math.round((s.start_index + s.end_index) / 2)];
                  if (!p || !Number.isFinite(p.x)) return null;
                  return (
                    <g key={`pause-${s.id}`} transform={`translate(${p.x}, ${p.y})`}>
                      <circle r="1.8" fill="#ffb110" fillOpacity={0.28} stroke="#ffb110" strokeWidth="0.4" />
                    </g>
                  );
                })}
              {current && (
                <g transform={`translate(${current.x}, ${current.y})`}>
                  <circle r="2" fill="none" stroke="#111" strokeWidth="0.4" />
                  <circle r="0.9" fill={current.status === 'predicted' ? '#62aef0' : '#0075de'} />
                </g>
              )}
            </svg>
          )}
        </div>

        <div className="rounded-[10px] bg-[#f6f5f4] border border-black/[0.08] px-4 py-3 flex flex-col sm:flex-row sm:items-center gap-3">
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => {
                if (!isReplaying && scrubberMs >= totalMs) setScrubberMs(0);
                setIsReplaying((r) => !r);
              }}
              className="inline-flex items-center gap-1.5 rounded-[8px] bg-[#0075de] hover:bg-[#097fe8] text-white text-[13px] font-medium px-3.5 py-1.5 cursor-pointer"
            >
              {isReplaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              <span>{isReplaying ? 'Pause' : 'Replay motion'}</span>
            </button>
            <button type="button" onClick={() => { setIsReplaying(false); setScrubberMs(totalMs); }} className="inline-flex items-center gap-1 rounded-[8px] bg-white border border-black/[0.08] px-2.5 py-1.5 text-[12px] font-medium cursor-pointer">
              <RotateCcw className="w-3 h-3" />
              <span>Full path</span>
            </button>
          </div>
          <div className="flex-1 flex items-center gap-3">
            <span className="text-[12px] font-medium tabular-nums w-12">{formatDurationPrecise(activeMs)}</span>
            <input
              type="range" aria-label="Trajectory time scrubber" min={0} max={Math.max(1, totalMs)} step={10} value={scrubberMs}
              onChange={(e) => { setIsReplaying(false); setScrubberMs(Number(e.target.value)); }}
              className="studio-scrubber w-full"
            />
            <span className="text-[12px] text-[#757575] tabular-nums w-12 text-right">{formatDurationPrecise(totalMs)}</span>
          </div>
        </div>
      </div>

      <div className="paper-card p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <h3 className="text-[22px] font-bold tracking-[-0.242px] text-black">Speed over time</h3>
            <p className="text-[14px] text-[#615d59] mt-0.5">Yellow: pauses (below {seg.speed_threshold_low} px/s). Red: tracking lost.</p>
          </div>
          {cursor && (
            <div className="rounded-[8px] bg-[#f6f5f4] border border-black/[0.08] px-3 py-1.5 text-[12px] tabular-nums flex flex-wrap gap-3">
              <span>t = <strong>{formatDurationPrecise(cursor.t)}</strong></span>
              <span>speed <strong className="text-[#0075de]">{cursor.speed.toFixed(0)} px/s</strong></span>
              <span>heading <strong>{cursor.dir == null ? '—' : `${cursor.dir.toFixed(0)}°`}</strong></span>
              <span>status <strong>{cursor.status}</strong></span>
            </div>
          )}
        </div>
        <svg viewBox={`0 0 ${chartW} ${chartH}`} onMouseMove={onChartMove} onMouseLeave={() => setHoveredMs(null)} className="w-full h-auto select-none cursor-crosshair" role="img" aria-label="Speed over time">
          {[0, 0.25, 0.5, 0.75, 1].map((f) => {
            const y = padT + plotH * (1 - f);
            return (
              <g key={f}>
                <line x1={padL} y1={y} x2={padL + plotW} y2={y} stroke="rgba(0,0,0,0.07)" />
                <text x={padL - 8} y={y + 4} textAnchor="end" fontSize="10" fill="#757575">{Math.round(maxSpeed * f)}</text>
              </g>
            );
          })}
          {pauses.map((s) => (
            <rect key={`pb-${s.id}`} x={tx(segT(s.start_ms))} y={padT} width={Math.max(2, tx(segT(s.end_ms)) - tx(segT(s.start_ms)))} height={plotH} fill="#ffb110" fillOpacity={0.2} />
          ))}
          {gaps.map((s) => (
            <rect key={`gb-${s.id}`} x={tx(segT(s.start_ms))} y={padT} width={Math.max(2, tx(segT(s.end_ms)) - tx(segT(s.start_ms)))} height={plotH} fill="#f64932" fillOpacity={0.15} />
          ))}
          <path d={speedLine} fill="none" stroke="#0075de" strokeWidth="1.6" strokeLinejoin="round" />
          {[0, 0.25, 0.5, 0.75, 1].map((f) => (
            <text key={`t${f}`} x={padL + plotW * f} y={chartH - 6} textAnchor="middle" fontSize="10" fill="#757575">{((totalMs * f) / 1000).toFixed(1)}s</text>
          ))}
          {cursor && <line x1={tx(cursor.t)} y1={padT} x2={tx(cursor.t)} y2={padT + plotH} stroke="#111" strokeDasharray="3 3" />}
        </svg>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-5 paper-card p-6 space-y-4">
          <div>
            <h3 className="text-[22px] font-bold tracking-[-0.242px] text-black">Movement direction</h3>
            <p className="text-[14px] text-[#615d59] mt-0.5">Distance-weighted share of movement in 8 image-plane directions.</p>
          </div>
          <svg viewBox="0 0 200 200" className="w-full max-w-[200px] mx-auto">
            {[24, 48, 72].map((r) => <circle key={r} cx="100" cy="100" r={r} fill="none" stroke="rgba(0,0,0,0.08)" />)}
            {an.direction_bins.map((b, idx) => {
              const rad = (-b.angle_center_deg * Math.PI) / 180, sp = (20 * Math.PI) / 180;
              const r = 10 + (b.share_percent / maxShare) * 64;
              return (
                <path key={b.label}
                  d={`M 100 100 L ${(100 + r * Math.cos(rad - sp)).toFixed(1)} ${(100 + r * Math.sin(rad - sp)).toFixed(1)} A ${r} ${r} 0 0 1 ${(100 + r * Math.cos(rad + sp)).toFixed(1)} ${(100 + r * Math.sin(rad + sp)).toFixed(1)} Z`}
                  fill={idx % 2 ? '#62aef0' : '#0075de'} fillOpacity={0.85} stroke="#fff" />
              );
            })}
            <text x="184" y="103" fontSize="9" fill="#615d59">E</text>
            <text x="97" y="14" fontSize="9" fill="#615d59">N</text>
            <text x="8" y="103" fontSize="9" fill="#615d59">W</text>
            <text x="97" y="194" fontSize="9" fill="#615d59">S</text>
          </svg>
        </div>

        <div className="lg:col-span-7 paper-card p-6 space-y-4">
          <div>
            <h3 className="text-[22px] font-bold tracking-[-0.242px] text-black">Segments</h3>
            <p className="text-[14px] text-[#615d59] mt-0.5">Movement / pause / tracking-gap segmentation from speed with hysteresis.</p>
          </div>
          <div className="h-8 w-full rounded-[8px] overflow-hidden flex border border-black/[0.08]">
            {seg.segments.map((s) => (
              <div key={s.id} title={`${s.kind} ${formatDurationPrecise(s.duration_ms)}`}
                className={s.kind === 'movement' ? 'bg-[#0075de]' : s.kind === 'pause' ? 'bg-[#ffb110]' : 'bg-[#f64932]'}
                style={{ width: `${(s.duration_ms / Math.max(1, totalMs)) * 100}%`, borderRight: '1px solid rgba(255,255,255,0.4)' }} />
            ))}
          </div>
          <div className="max-h-[220px] overflow-auto">
            <table className="w-full text-[12px] tabular-nums">
              <thead className="text-[#757575] text-left">
                <tr><th className="py-1">#</th><th>kind</th><th>start</th><th>duration</th><th>path px</th><th>mean px/s</th></tr>
              </thead>
              <tbody>
                {seg.segments.map((s) => (
                  <tr key={s.id} className="border-t border-black/[0.06]">
                    <td className="py-1">{s.id}</td>
                    <td>{s.kind}</td>
                    <td>{formatDurationPrecise(segT(s.start_ms))}</td>
                    <td>{formatDurationPrecise(s.duration_ms)}</td>
                    <td>{s.kind === 'tracking_gap' ? '—' : s.path_length_px.toFixed(1)}</td>
                    <td>{s.mean_speed == null ? '—' : s.mean_speed.toFixed(0)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  );
};
