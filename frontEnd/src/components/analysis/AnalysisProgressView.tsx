import React, { useCallback, useEffect, useRef, useState } from 'react';
import { AlertCircle, ArrowLeft, CheckCircle2, Circle, Cpu, Loader2, RotateCcw, XCircle } from 'lucide-react';
import { ApiError, getAnalysis, submitAnalysis } from '../../api/client';
import type { AnalysisJob, StageStatus } from '../../types/analysis';
import type { VideoAsset } from '../../types/video';
import { formatBytes } from '../../utils/formatters';

interface AnalysisProgressViewProps {
  video: VideoAsset;
  onComplete: (job: AnalysisJob) => void;
  onBackToPreview: () => void;
}

type Phase = 'configure' | 'uploading' | 'processing' | 'failed';

const POLL_MS = 700;

export const AnalysisProgressView: React.FC<AnalysisProgressViewProps> = ({ video, onComplete, onBackToPreview }) => {
  const [phase, setPhase] = useState<Phase>('configure');
  const [penEnd, setPenEnd] = useState<'upper' | 'tip'>('upper');
  const [lexicon, setLexicon] = useState('');
  const [uploadFrac, setUploadFrac] = useState(0);
  const [job, setJob] = useState<AnalysisJob | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [startedAt, setStartedAt] = useState<number | null>(null);
  const [now, setNow] = useState(Date.now());
  const cancelled = useRef(false);
  const onCompleteRef = useRef(onComplete);
  onCompleteRef.current = onComplete;

  useEffect(() => {
    // reset on (re)mount: React StrictMode mounts, unmounts and remounts components in development
    cancelled.current = false;
    return () => {
      cancelled.current = true;
    };
  }, []);

  useEffect(() => {
    if (phase !== 'uploading' && phase !== 'processing') return;
    const t = window.setInterval(() => setNow(Date.now()), 250);
    return () => window.clearInterval(t);
  }, [phase]);

  const poll = useCallback(async (id: string) => {
    while (!cancelled.current) {
      try {
        const j = await getAnalysis(id);
        if (cancelled.current) return;
        setJob(j);
        if (j.status === 'completed') {
          onCompleteRef.current(j);
          return;
        }
        if (j.status === 'failed') {
          setError(j.error ? `${j.error.message} (${j.error.code})` : 'Analysis failed.');
          setPhase('failed');
          return;
        }
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
        setPhase('failed');
        return;
      }
      await new Promise((r) => setTimeout(r, POLL_MS));
    }
  }, []);

  const start = useCallback(async () => {
    setError(null);
    setJob(null);
    setUploadFrac(0);
    setStartedAt(Date.now());
    setPhase('uploading');
    try {
      const blob = await fetch(video.objectUrl).then((r) => r.blob());
      const j = await submitAnalysis(blob, video.fileName, { visiblePenEnd: penEnd, lexicon }, setUploadFrac);
      if (cancelled.current) return;
      setJob(j);
      setPhase('processing');
      void poll(j.analysis_id);
    } catch (e) {
      setError(e instanceof ApiError || e instanceof Error ? e.message : String(e));
      setPhase('failed');
    }
  }, [video.objectUrl, video.fileName, penEnd, lexicon, poll]);

  const elapsed = startedAt ? ((now - startedAt) / 1000).toFixed(1) : '0.0';
  const progressPct = phase === 'uploading' ? Math.round(uploadFrac * 100) : Math.round((job?.progress ?? 0) * 100);

  return (
    <section className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end sm:justify-between gap-3">
        <div>
          <div className="inline-flex items-center gap-2 rounded-full bg-[#e6f3fe] text-[#0075de] px-3 py-1 text-[12px] font-medium mb-2">
            <Cpu className="w-3.5 h-3.5" />
            <span>Backend analysis · real processing</span>
          </div>
          <h2 className="text-[28px] sm:text-[36px] font-semibold tracking-[-0.03em] leading-[1.15] text-black">
            {phase === 'configure' && 'Configure analysis'}
            {phase === 'uploading' && 'Uploading video…'}
            {phase === 'processing' && 'Analyzing pen movement…'}
            {phase === 'failed' && 'Analysis failed'}
          </h2>
        </div>
        <button
          type="button"
          onClick={onBackToPreview}
          disabled={phase === 'uploading' || phase === 'processing'}
          className="inline-flex items-center gap-1.5 rounded-[8px] bg-[#e6f3fe] hover:bg-[#d5eafd] text-[#0075de] text-[14px] font-medium px-[14px] py-[7px] cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed self-start sm:self-auto"
        >
          <ArrowLeft className="w-4 h-4" />
          <span>Back to Preview</span>
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-5 paper-card p-4 space-y-3">
          <video src={video.objectUrl} className="w-full rounded-[10px] bg-black" muted playsInline controls />
          <p className="text-[13px] text-[#615d59] truncate">
            {video.fileName} · {formatBytes(video.fileSizeBytes)}
            {video.width && video.height ? ` · ${video.width}×${video.height}` : ''}
          </p>
        </div>

        <div className="lg:col-span-7 paper-card p-6 space-y-5">
          {phase === 'configure' ? (
            <div className="space-y-5">
              <fieldset className="space-y-2">
                <legend className="text-[14px] font-semibold text-black mb-1">Which end of the pen is visible?</legend>
                {(
                  [
                    ['upper', 'Upper (non-writing) end', 'Camera beside or behind the hand; the writing tip is hidden. Trajectory and analytics only — no text recognition.'],
                    ['tip', 'Writing tip', 'Camera sees the tip moving (e.g. top-down). Recognition is attempted if a trained model is available.'],
                  ] as const
                ).map(([val, label, help]) => (
                  <label
                    key={val}
                    className={`flex items-start gap-3 rounded-[10px] border p-3 cursor-pointer ${
                      penEnd === val ? 'border-[#0075de] bg-[#e6f3fe]/50' : 'border-black/[0.1] hover:bg-[#f6f5f4]'
                    }`}
                  >
                    <input
                      type="radio"
                      name="pen-end"
                      className="mt-1"
                      checked={penEnd === val}
                      onChange={() => setPenEnd(val)}
                    />
                    <span>
                      <span className="block text-[14px] font-medium text-black">{label}</span>
                      <span className="block text-[12px] text-[#615d59] mt-0.5">{help}</span>
                    </span>
                  </label>
                ))}
              </fieldset>
              <label className="block space-y-1">
                <span className="text-[14px] font-semibold text-black">Optional word list</span>
                <span className="block text-[12px] text-[#615d59]">
                  Ranked separately from the trajectory-only reading; it never replaces it.
                </span>
                <input
                  value={lexicon}
                  onChange={(e) => setLexicon(e.target.value)}
                  placeholder="e.g. hello, world, paper"
                  className="w-full rounded-[8px] border border-black/15 px-3 py-2 text-[14px]"
                />
              </label>
              <button
                type="button"
                onClick={() => void start()}
                className="inline-flex items-center gap-2 rounded-[8px] bg-[#0075de] hover:bg-[#097fe8] text-white text-[15px] font-medium px-[18px] py-[9px] cursor-pointer"
              >
                Start analysis
              </button>
            </div>
          ) : (
            <>
              <div>
                <div className="flex justify-between text-[13px] mb-1.5 tabular-nums">
                  <span className="font-medium text-black">
                    {phase === 'uploading' ? 'Uploading to backend' : job?.message || 'Queued'}
                  </span>
                  <span className="text-[#615d59]">
                    {progressPct}% · {elapsed}s
                  </span>
                </div>
                <div className="h-2 w-full rounded-full bg-black/[0.08] overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-300 ${phase === 'failed' ? 'bg-[#f64932]' : 'bg-[#0075de]'}`}
                    style={{ width: `${progressPct}%` }}
                  />
                </div>
              </div>

              <ol className="space-y-2">
                {(job?.stages ?? []).map((st: StageStatus) => (
                  <li key={st.id} className="flex items-start gap-3">
                    {st.status === 'completed' && <CheckCircle2 className="w-4 h-4 text-[#2a9d5c] mt-0.5 shrink-0" />}
                    {st.status === 'running' && <Loader2 className="w-4 h-4 text-[#0075de] mt-0.5 shrink-0 animate-spin" />}
                    {st.status === 'failed' && <XCircle className="w-4 h-4 text-[#f64932] mt-0.5 shrink-0" />}
                    {(st.status === 'pending' || st.status === 'skipped') && (
                      <Circle className="w-4 h-4 text-black/25 mt-0.5 shrink-0" />
                    )}
                    <div>
                      <p className={`text-[14px] ${st.status === 'pending' ? 'text-black/50' : 'text-black font-medium'}`}>
                        {st.title}
                        {st.started_at && st.finished_at && (
                          <span className="text-[12px] text-[#757575] font-normal tabular-nums">
                            {' '}
                            · {(st.finished_at - st.started_at).toFixed(1)}s
                          </span>
                        )}
                      </p>
                      <p className="text-[12px] text-[#615d59]">{st.detail}</p>
                    </div>
                  </li>
                ))}
                {phase === 'uploading' && (
                  <li className="text-[13px] text-[#615d59]">Waiting for upload to finish…</li>
                )}
              </ol>

              {phase === 'failed' && error && (
                <div role="alert" className="rounded-[12px] border border-[#f64932]/40 bg-[#f64932]/[0.06] p-4 flex items-start gap-3">
                  <AlertCircle className="w-5 h-5 text-[#e32d14] shrink-0 mt-0.5" />
                  <div className="space-y-2">
                    <p className="text-[14px] text-black">{error}</p>
                    <button
                      type="button"
                      onClick={() => setPhase('configure')}
                      className="inline-flex items-center gap-1.5 rounded-[8px] bg-white border border-black/15 px-3 py-1.5 text-[13px] font-medium cursor-pointer"
                    >
                      <RotateCcw className="w-3.5 h-3.5" />
                      Try again
                    </button>
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </section>
  );
};
