import React, { useMemo, useState } from 'react';
import {
  ArrowRight,
  BarChart3,
  Check,
  Copy,
  Download,
  FileText,
  Info,
  RefreshCw,
} from 'lucide-react';
import { SAMPLE_SCENARIO_SUMMARIES } from '../../data/mockPredictions';
import type { MockPredictionScenario } from '../../types/prediction';
import type { VideoAsset } from '../../types/video';
import {
  copyTextToClipboard,
  downloadPredictionAsJson,
  downloadPredictionAsTxt,
} from '../../utils/downloadResults';
import { formatDurationPrecise } from '../../utils/formatters';

interface PredictionResultsViewProps {
  video: VideoAsset;
  scenario: MockPredictionScenario;
  onSelectScenarioOverride: (scenarioId: string) => void;
  onExploreAnalytics: () => void;
  onAnalyzeAnother: () => void;
}

export const PredictionResultsView: React.FC<PredictionResultsViewProps> = ({
  video,
  scenario,
  onSelectScenarioOverride,
  onExploreAnalytics,
  onAnalyzeAnother,
}) => {
  const [selectedWordIdx, setSelectedWordIdx] = useState<number>(0);
  const [copiedPrimary, setCopiedPrimary] = useState<boolean>(false);
  const [copyFallbackText, setCopyFallbackText] = useState<string | null>(null);
  const [copiedAltId, setCopiedAltId] = useState<string | null>(null);

  const selectedWord =
    scenario.wordPredictions[selectedWordIdx] || scenario.wordPredictions[0];

  const handleCopyPrimary = async () => {
    setCopyFallbackText(null);
    const ok = await copyTextToClipboard(scenario.predictedText);
    if (ok) {
      setCopiedPrimary(true);
      setTimeout(() => setCopiedPrimary(false), 2000);
    } else {
      setCopyFallbackText(scenario.predictedText);
    }
  };

  const handleCopyAlt = async (id: string, text: string) => {
    setCopyFallbackText(null);
    const ok = await copyTextToClipboard(text);
    if (ok) {
      setCopiedAltId(id);
      setTimeout(() => setCopiedAltId(null), 1800);
    } else {
      setCopyFallbackText(text);
    }
  };

  // Precompute SVG stroke paths per word so clicking a word highlights its exact path
  const wordStrokeHighlight = useMemo(() => {
    const pts = scenario.analytics.trajectoryPoints;
    const allDown: string[] = [];
    const selectedDown: string[] = [];

    let curAll = '';
    let curSel = '';

    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      if (p.penDown) {
        const prev = i > 0 ? pts[i - 1] : null;
        if (!prev || !prev.penDown) {
          if (curAll) allDown.push(curAll);
          curAll = `M ${p.x} ${p.y}`;
        } else {
          curAll += ` L ${p.x} ${p.y}`;
        }

        if (p.wordIndex === selectedWordIdx) {
          if (!prev || !prev.penDown || prev.wordIndex !== selectedWordIdx) {
            if (curSel) selectedDown.push(curSel);
            curSel = `M ${p.x} ${p.y}`;
          } else {
            curSel += ` L ${p.x} ${p.y}`;
          }
        }
      }
    }
    if (curAll) allDown.push(curAll);
    if (curSel) selectedDown.push(curSel);

    return { allDown, selectedDown };
  }, [scenario.analytics.trajectoryPoints, selectedWordIdx]);

  return (
    <section className="space-y-6">
      {/* Transparent Mock Output Banner */}
      <div className="rounded-[12px] bg-[#ffb110] px-5 py-3.5 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div className="flex items-start sm:items-center gap-2.5">
          <Info className="w-4 h-4 text-black shrink-0 mt-0.5 sm:mt-0" />
          <p className="text-[13px] font-medium text-black">
            <strong>Simulated Mock Prediction:</strong> Sample output below illustrates the
            handwriting prediction UI using pre-authored mock data — not real AI recognition.
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <label htmlFor="mock-preset-select" className="text-[12px] font-medium text-black/80">
            Sample preset:
          </label>
          <select
            id="mock-preset-select"
            value={scenario.id}
            onChange={(e) => {
              setSelectedWordIdx(0);
              onSelectScenarioOverride(e.target.value);
            }}
            className="rounded-[8px] bg-white border border-black/15 px-2.5 py-1 text-[12px] font-medium text-black cursor-pointer"
          >
            {SAMPLE_SCENARIO_SUMMARIES.map((s) => (
              <option key={s.id} value={s.id}>
                {s.writingStyleLabel}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* Primary Predicted Text Card */}
      <div className="paper-card p-6 sm:p-8 space-y-6">
        <div className="flex flex-col lg:flex-row lg:items-start lg:justify-between gap-6">
          <div className="space-y-3 max-w-3xl">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center rounded-full bg-[#e6f3fe] text-[#0075de] px-3 py-1 text-[12px] font-medium">
                Sample Output · {scenario.writingStyleLabel}
              </span>
              <span className="text-[12px] text-[#757575]">
                Source: {video.fileName} ({formatDurationPrecise((video.durationSeconds || 5) * 1000)})
              </span>
            </div>

            <h2 className="text-[14px] font-medium uppercase tracking-[0.04em] text-[#757575]">
              Predicted Handwriting Text
            </h2>

            <p className="font-editorial text-[30px] sm:text-[40px] leading-[1.2] text-black">
              “{scenario.predictedText}”
            </p>
          </div>

          {/* Overall Confidence Cardlet */}
          <div className="rounded-[12px] bg-[#f6f5f4] border border-black/[0.08] p-5 min-w-[220px] shrink-0">
            <p className="text-[12px] font-medium text-[#757575]">Simulated Match Confidence</p>
            <div className="mt-1 flex items-baseline gap-1.5">
              <span className="text-[36px] font-bold tracking-[-0.03em] leading-none text-black tabular-nums">
                {scenario.overallConfidence.toFixed(1)}%
              </span>
            </div>
            <div className="mt-3 h-2 w-full rounded-full bg-black/[0.08] overflow-hidden">
              <div
                className="h-full bg-[#0075de] rounded-full"
                style={{ width: `${scenario.overallConfidence}%` }}
              />
            </div>
            <p className="text-[12px] text-[#615d59] mt-2">
              {scenario.wordPredictions.length} words · {scenario.analytics.strokeCount} simulated strokes
            </p>
          </div>
        </div>

        {/* Action Buttons Row */}
        <div className="pt-4 border-t border-black/[0.08] flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => void handleCopyPrimary()}
              className="inline-flex items-center gap-1.5 rounded-[8px] bg-[#e6f3fe] hover:bg-[#d5eafd] text-[#0075de] text-[14px] font-medium px-[15px] py-[7px] cursor-pointer"
            >
              {copiedPrimary ? <Check className="w-4 h-4" /> : <Copy className="w-4 h-4" />}
              <span>{copiedPrimary ? 'Copied Text' : 'Copy Predicted Text'}</span>
            </button>

            <button
              type="button"
              onClick={() => downloadPredictionAsJson(scenario, video)}
              className="inline-flex items-center gap-1.5 rounded-[4px] border border-black/20 hover:border-black/60 bg-white text-black/90 text-[13px] font-medium px-3 py-1.5 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Download JSON</span>
            </button>

            <button
              type="button"
              onClick={() => downloadPredictionAsTxt(scenario, video)}
              className="inline-flex items-center gap-1.5 rounded-[4px] border border-black/20 hover:border-black/60 bg-white text-black/90 text-[13px] font-medium px-3 py-1.5 cursor-pointer"
            >
              <FileText className="w-3.5 h-3.5" />
              <span>Download TXT</span>
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={onAnalyzeAnother}
              className="inline-flex items-center gap-1.5 rounded-[8px] px-3 py-2 text-[14px] font-medium text-black/80 hover:bg-black/[0.05] cursor-pointer"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              <span>Analyze Another Video</span>
            </button>

            <button
              type="button"
              onClick={onExploreAnalytics}
              className="inline-flex items-center gap-2 rounded-[8px] bg-[#0075de] hover:bg-[#097fe8] text-white text-[14px] font-medium px-[16px] py-[8px] cursor-pointer"
            >
              <BarChart3 className="w-4 h-4" />
              <span>Explore Motion Analytics</span>
              <ArrowRight className="w-4 h-4" />
            </button>
          </div>
        </div>

        {copyFallbackText && (
          <div className="rounded-[8px] border border-[#0075de]/30 bg-[#e6f3fe] px-4 py-2.5 flex flex-wrap items-center justify-between gap-3">
            <span className="text-[13px] text-black">
              Clipboard access was blocked by the browser. Select and copy manually:
            </span>
            <input
              type="text"
              readOnly
              value={copyFallbackText}
              onFocus={(e) => e.currentTarget.select()}
              className="rounded-[6px] bg-white border border-black/15 px-2.5 py-1 text-[13px] font-medium text-black min-w-[220px]"
            />
          </div>
        )}
      </div>

      {/* Two-Column Breakdown: Word-Level Visualization + Alternatives */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Word-Level Prediction Visualization */}
        <div className="lg:col-span-7 paper-card p-6 space-y-5">
          <div>
            <h3 className="text-[22px] font-bold tracking-[-0.242px] text-black">
              Word-level prediction breakdown
            </h3>
            <p className="text-[14px] text-[#615d59] mt-1">
              Click any token to inspect its simulated time window, candidate alternatives, and
              stroke segment.
            </p>
          </div>

          {/* Clickable Word Pills */}
          <div className="flex flex-wrap gap-2">
            {scenario.wordPredictions.map((wp, idx) => {
              const isSelected = idx === selectedWordIdx;
              const isModerate = wp.confidence < 88;
              return (
                <button
                  key={wp.id}
                  type="button"
                  onClick={() => setSelectedWordIdx(idx)}
                  className={`rounded-[8px] px-3.5 py-2 text-left border cursor-pointer ${
                    isSelected
                      ? 'bg-[#0075de] text-white border-[#0075de]'
                      : isModerate
                        ? 'bg-[#ffb110]/15 text-black border-[#ffb110]/50 hover:bg-[#ffb110]/25'
                        : 'bg-[#f6f5f4] text-black border-black/[0.08] hover:border-black/25'
                  }`}
                >
                  <div className="text-[16px] font-semibold leading-tight">{wp.word}</div>
                  <div
                    className={`text-[11px] font-medium tabular-nums mt-0.5 ${
                      isSelected ? 'text-white/85' : 'text-[#615d59]'
                    }`}
                  >
                    {wp.confidence.toFixed(1)}%
                  </div>
                </button>
              );
            })}
          </div>

          {/* Selected Word Detail Inspector + Mini Trajectory Highlight */}
          {selectedWord && (
            <div className="rounded-[12px] border border-black/[0.08] bg-[#f6f5f4] p-4 sm:p-5 grid grid-cols-1 sm:grid-cols-12 gap-4 items-center">
              <div className="sm:col-span-7 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[12px] font-medium text-[#757575]">
                    Token #{selectedWordIdx + 1} · {formatDurationPrecise(selectedWord.startTimeMs)}{' '}
                    – {formatDurationPrecise(selectedWord.endTimeMs)}
                  </span>
                  <span className="rounded-full bg-white border border-black/[0.08] px-2.5 py-0.5 text-[11px] font-medium text-black tabular-nums">
                    {selectedWord.strokeCount} strokes · {selectedWord.directionChanges} turns
                  </span>
                </div>

                <div className="space-y-2">
                  <p className="text-[12px] font-medium text-[#615d59]">
                    Top word-level candidates (simulated)
                  </p>
                  {selectedWord.candidates.map((cand, cIdx) => (
                    <div key={cand.text} className="space-y-1">
                      <div className="flex justify-between text-[13px]">
                        <span className={cIdx === 0 ? 'font-semibold text-black' : 'text-[#615d59]'}>
                          {cand.text}
                        </span>
                        <span className="tabular-nums text-[12px] font-medium text-black/80">
                          {cand.confidence.toFixed(1)}%
                        </span>
                      </div>
                      <div className="h-1.5 w-full rounded-full bg-black/[0.08] overflow-hidden">
                        <div
                          className={`h-full rounded-full ${
                            cIdx === 0 ? 'bg-[#0075de]' : 'bg-black/25'
                          }`}
                          style={{ width: `${cand.confidence}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Mini Stroke Spotlight */}
              <div className="sm:col-span-5 rounded-[8px] bg-white border border-black/[0.08] p-3">
                <p className="text-[11px] font-medium text-[#757575] mb-1">
                  Isolated Stroke Segment
                </p>
                <svg viewBox="0 0 100 100" className="w-full h-28 notebook-grid-bg rounded-[4px]">
                  {wordStrokeHighlight.allDown.map((d, i) => (
                    <path
                      key={`all-${i}`}
                      d={d}
                      fill="none"
                      stroke="rgba(0,0,0,0.16)"
                      strokeWidth="1.2"
                      strokeLinecap="round"
                    />
                  ))}
                  {wordStrokeHighlight.selectedDown.map((d, i) => (
                    <path
                      key={`sel-${i}`}
                      d={d}
                      fill="none"
                      stroke="#0075de"
                      strokeWidth="2.4"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  ))}
                </svg>
              </div>
            </div>
          )}
        </div>

        {/* Alternative Possible Predictions */}
        <div className="lg:col-span-5 paper-card p-6 space-y-4">
          <div>
            <h3 className="text-[22px] font-bold tracking-[-0.242px] text-black">
              Alternative hypotheses
            </h3>
            <p className="text-[14px] text-[#615d59] mt-1">
              Plausible mock variants where stroke curvature or pauses overlap.
            </p>
          </div>

          <div className="space-y-3">
            {scenario.alternatives.map((alt) => {
              const words = alt.text.split(' ');
              const isCopied = copiedAltId === alt.id;
              return (
                <div
                  key={alt.id}
                  className="rounded-[10px] border border-black/[0.08] bg-[#f6f5f4]/60 p-4 space-y-2"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="inline-flex items-center rounded-full bg-white border border-black/[0.08] px-2.5 py-0.5 text-[11px] font-semibold text-black tabular-nums">
                      Hypothesis #{alt.rank} · {alt.confidence.toFixed(1)}%
                    </span>
                    <button
                      type="button"
                      onClick={() => void handleCopyAlt(alt.id, alt.text)}
                      className="inline-flex items-center gap-1 rounded-[4px] px-2 py-1 text-[12px] font-medium text-black/70 hover:text-black hover:bg-black/[0.05] cursor-pointer"
                    >
                      {isCopied ? <Check className="w-3 h-3 text-[#0075de]" /> : <Copy className="w-3 h-3" />}
                      <span>{isCopied ? 'Copied' : 'Copy'}</span>
                    </button>
                  </div>

                  <p className="text-[16px] font-medium text-black leading-[1.4]">
                    {words.map((w, i) => {
                      const changed = alt.changedWordIndices.includes(i);
                      return (
                        <React.Fragment key={`${alt.id}-${i}`}>
                          <span
                            className={
                              changed
                                ? 'rounded-[4px] bg-[#ffb110]/35 px-1 py-0.5 font-semibold'
                                : ''
                            }
                          >
                            {w}
                          </span>
                          {i < words.length - 1 ? ' ' : ''}
                        </React.Fragment>
                      );
                    })}
                  </p>

                  <p className="text-[12px] text-[#615d59]">{alt.note}</p>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </section>
  );
};
