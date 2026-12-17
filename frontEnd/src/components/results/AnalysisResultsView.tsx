import React, { useEffect, useState } from 'react';
import { AlertTriangle, ArrowRight, BarChart3, Download, FileText, Info, RefreshCw } from 'lucide-react';
import { absoluteUrl, listArtifacts, trajectoryCsvUrl } from '../../api/client';
import type { AnalysisJob, ArtifactInfo } from '../../types/analysis';
import type { VideoAsset } from '../../types/video';
import { formatDurationPrecise } from '../../utils/formatters';

interface AnalysisResultsViewProps {
  video: VideoAsset;
  job: AnalysisJob;
  onExploreAnalytics: () => void;
  onAnalyzeAnother: () => void;
}

const pct = (v: number | null | undefined) => (v == null ? '—' : `${(v * 100).toFixed(1)}%`);

export const AnalysisResultsView: React.FC<AnalysisResultsViewProps> = ({ video, job, onExploreAnalytics, onAnalyzeAnother }) => {
  const res = job.result!;
  const rec = res.recognition;
  const a = res.tracking.assessment;
  const [artifacts, setArtifacts] = useState<ArtifactInfo[]>([]);
  const [artifactError, setArtifactError] = useState<string | null>(null);

  useEffect(() => {
    listArtifacts(job.analysis_id)
      .then(setArtifacts)
      .catch((e) => setArtifactError(e instanceof Error ? e.message : String(e)));
  }, [job.analysis_id]);

  const downloadJson = () => {
    const blob = new Blob([JSON.stringify(job, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${video.fileName.replace(/\.[^.]+$/, '')}-analysis-${job.analysis_id}.json`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const recognized = rec.status === 'recognized' && rec.predicted_text;

  return (
    <section className="space-y-6">
      {/* Recognition outcome */}
      <div className="paper-card p-6 sm:p-8 space-y-4">
        <p className="text-[12px] font-medium uppercase tracking-[0.04em] text-[#757575]">Handwriting recognition</p>
        {recognized ? (
          <>
            <p className="font-editorial text-[34px] sm:text-[42px] leading-[1.15] text-black">“{rec.predicted_text}”</p>
            <p className="text-[14px] text-[#615d59]">
              Confidence {pct(rec.confidence)} · decoded from the pen trajectory only ({rec.evidence_basis}).
            </p>
          </>
        ) : (
          <>
            <p className="text-[22px] sm:text-[26px] font-semibold tracking-[-0.02em] text-black">
              Trajectory extracted successfully. Handwriting recognition is not yet available for this recording.
            </p>
            {rec.reason && <p className="text-[15px] text-[#615d59] max-w-3xl leading-[1.55]">{rec.reason}</p>}
          </>
        )}
        {rec.candidates.length > 0 && (
          <div className="space-y-1.5">
            <p className="text-[13px] font-medium text-black">
              {recognized ? 'Alternative trajectory-only hypotheses' : 'Low-confidence hypotheses (not a reading)'}
            </p>
            <div className="flex flex-wrap gap-2">
              {rec.candidates.map((c) => (
                <span key={c.text} className="rounded-full border border-black/10 bg-[#f6f5f4] px-3 py-1 text-[13px] tabular-nums">
                  {c.text || '∅'} · {(c.share * 100).toFixed(0)}%
                </span>
              ))}
            </div>
          </div>
        )}
        {rec.lexicon_candidates.length > 0 && (
          <div className="space-y-1.5">
            <p className="text-[13px] font-medium text-black">Word-list ranking (linguistic prior, separate from the visual evidence)</p>
            <div className="flex flex-wrap gap-2">
              {rec.lexicon_candidates.map((c) => (
                <span key={c.text} className="rounded-full border border-[#ffb110]/50 bg-[#ffb110]/10 px-3 py-1 text-[13px] tabular-nums">
                  {c.text} · {(c.share * 100).toFixed(0)}%
                </span>
              ))}
            </div>
          </div>
        )}
        <p className="text-[12px] text-[#757575]">
          Model: {rec.model.state === 'ready' ? `${rec.model.checkpoint} on ${rec.model.device}` : rec.model.detail}
        </p>
      </div>

      {/* Warnings */}
      {res.warnings.length > 0 && (
        <div className="rounded-[12px] bg-[#ffb110]/15 border border-[#ffb110]/50 p-4 space-y-1.5">
          {res.warnings.map((w) => (
            <p key={w} className="flex items-start gap-2 text-[13px] text-black">
              <AlertTriangle className="w-4 h-4 text-[#b77900] shrink-0 mt-0.5" />
              <span>{w}</span>
            </p>
          ))}
        </div>
      )}

      {/* Tracking KPIs */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        {[
          ['Frames with pen estimate', pct(a.usable_fraction), `${a.frames_detected} detected · ${a.frames_predicted} bridged · ${a.frames_lost} lost`],
          ['Tracked point', a.tracked_point === 'pen_tip' ? 'Pen tip' : 'Pen upper end', a.tracked_point_description],
          ['Median tracking confidence', a.median_confidence.toFixed(2), `${a.outliers_rejected} outlier(s) rejected`],
          ['Camera motion compensated', `${a.camera_shift_px_max_abs.toFixed(1)} px`, 'max background shift vs. first frame'],
        ].map(([label, value, sub]) => (
          <div key={label} className="paper-card p-5">
            <p className="text-[12px] font-medium text-[#757575]">{label}</p>
            <p className="text-[24px] font-bold tracking-[-0.03em] text-black tabular-nums mt-1.5">{value}</p>
            <p className="text-[12px] text-[#615d59] mt-1">{sub}</p>
          </div>
        ))}
      </div>

      {/* Video + processing details */}
      <div className="paper-card p-6 grid grid-cols-1 md:grid-cols-3 gap-4 text-[13px]">
        <div>
          <p className="font-semibold text-black mb-1">Video</p>
          <p className="text-[#615d59]">
            {res.video.width}×{res.video.height} · {res.video.fps_measured.toFixed(2)} fps · {res.video.frames_decoded} frames ·{' '}
            {formatDurationPrecise(res.video.duration_s_measured * 1000)} · {res.video.codec}
          </p>
        </div>
        <div>
          <p className="font-semibold text-black mb-1">Trajectory</p>
          <p className="text-[#615d59]">
            extent {a.trajectory_extent_px[0]}×{a.trajectory_extent_px[1]} px · path {res.analytics.path_length_px} px · jitter{' '}
            {a.jitter_px_median_second_difference ?? '—'} px
          </p>
        </div>
        <div>
          <p className="font-semibold text-black mb-1">Processing</p>
          <p className="text-[#615d59]">
            {res.processing.timings_s.total_s}s total · {res.processing.ms_per_frame} ms/frame at {res.processing.process_resolution.join('×')}
          </p>
        </div>
      </div>

      {/* Plots */}
      <div className="paper-card p-6 space-y-4">
        <div className="flex items-start gap-2">
          <Info className="w-4 h-4 text-[#0075de] mt-1 shrink-0" />
          <p className="text-[14px] text-[#615d59]">
            Generated by the backend from the measured trajectory. Reconstructions show how the tracked pen point moved — they are
            not the written text.
          </p>
        </div>
        {artifactError && <p className="text-[13px] text-[#e32d14]">Could not load visualizations: {artifactError}</p>}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {artifacts
            .filter((x) => x.kind === 'plot')
            .map((x) => (
              <figure key={x.name} className="rounded-[10px] border border-black/[0.08] overflow-hidden bg-white">
                <a href={absoluteUrl(x.url)} target="_blank" rel="noreferrer">
                  <img src={absoluteUrl(x.url)} alt={x.description} className="w-full" loading="lazy" />
                </a>
                <figcaption className="px-3 py-2 text-[12px] text-[#615d59]">{x.description}</figcaption>
              </figure>
            ))}
        </div>
      </div>

      {/* Actions */}
      <div className="flex flex-wrap gap-2">
        <button
          type="button"
          onClick={onExploreAnalytics}
          className="inline-flex items-center gap-1.5 rounded-[8px] bg-[#0075de] hover:bg-[#097fe8] text-white text-[14px] font-medium px-[15px] py-[8px] cursor-pointer"
        >
          <BarChart3 className="w-4 h-4" /> Explore motion analytics <ArrowRight className="w-4 h-4" />
        </button>
        <button
          type="button"
          onClick={downloadJson}
          className="inline-flex items-center gap-1.5 rounded-[8px] bg-white border border-black/15 text-[14px] font-medium px-[14px] py-[8px] cursor-pointer"
        >
          <FileText className="w-4 h-4" /> Download result JSON
        </button>
        <a
          href={trajectoryCsvUrl(job.analysis_id)}
          className="inline-flex items-center gap-1.5 rounded-[8px] bg-white border border-black/15 text-[14px] font-medium px-[14px] py-[8px] cursor-pointer"
        >
          <Download className="w-4 h-4" /> Trajectory CSV
        </a>
        <button
          type="button"
          onClick={onAnalyzeAnother}
          className="inline-flex items-center gap-1.5 rounded-[8px] bg-[#e6f3fe] text-[#0075de] text-[14px] font-medium px-[14px] py-[8px] cursor-pointer"
        >
          <RefreshCw className="w-4 h-4" /> Analyze another video
        </button>
      </div>
    </section>
  );
};
