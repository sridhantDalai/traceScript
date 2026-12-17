import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  Cpu,
  Loader2,
  RotateCcw,
} from 'lucide-react';
import type { AnalysisStageItem, MockPredictionScenario } from '../../types/prediction';
import type { VideoAsset } from '../../types/video';
import { formatDurationPrecise } from '../../utils/formatters';

interface SimulatedAnalysisViewProps {
  video: VideoAsset;
  scenario: MockPredictionScenario;
  alreadyCompleted: boolean;
  onAnalysisComplete: () => void;
  onBackToPreview: () => void;
  onGoToResults: () => void;
}

const PIPELINE_BLUEPRINT: Array<Omit<AnalysisStageItem, 'status'>> = [
  {
    id: 'init',
    title: 'Initializing video analysis',
    detail: 'Preparing local frame sampling timeline',
    startPercent: 0,
    endPercent: 12,
  },
  {
    id: 'frames',
    title: 'Extracting video frames',
    detail: 'Sampling keyframe intervals from local stream',
    startPercent: 12,
    endPercent: 30,
  },
  {
    id: 'roi',
    title: 'Identifying writing region',
    detail: 'Locking simulated paper workspace bounding box',
    startPercent: 30,
    endPercent: 48,
  },
  {
    id: 'tracking',
    title: 'Tracking pen movement',
    detail: 'Tracing animated pen-tip XY coordinates',
    startPercent: 48,
    endPercent: 74,
  },
  {
    id: 'patterns',
    title: 'Analyzing movement patterns',
    detail: 'Segmenting strokes, pauses, and direction turns',
    startPercent: 74,
    endPercent: 90,
  },
  {
    id: 'predict',
    title: 'Generating handwriting prediction',
    detail: 'Assembling sample text & word confidence scores',
    startPercent: 90,
    endPercent: 100,
  },
];

const SIMULATION_DURATION_MS = 6400;

export const SimulatedAnalysisView: React.FC<SimulatedAnalysisViewProps> = ({
  video,
  scenario,
  alreadyCompleted,
  onAnalysisComplete,
  onBackToPreview,
  onGoToResults,
}) => {
  const previewVideoRef = useRef<HTMLVideoElement | null>(null);
  const rafRef = useRef<number | null>(null);
  const completeTimerRef = useRef<number | null>(null);
  const onCompleteRef = useRef(onAnalysisComplete);
  onCompleteRef.current = onAnalysisComplete;

  const [progress, setProgress] = useState<number>(alreadyCompleted ? 100 : 0);
  const [isDone, setIsDone] = useState<boolean>(alreadyCompleted);
  const [runSeed, setRunSeed] = useState<number>(0);

  // Start or replay the deterministic frontend simulation
  useEffect(() => {
    if (alreadyCompleted && runSeed === 0) {
      setProgress(100);
      setIsDone(true);
      return;
    }

    setIsDone(false);
    setProgress(0);
    const startTime = performance.now();

    const vid = previewVideoRef.current;
    if (vid) {
      vid.currentTime = 0;
      vid.muted = true;
      void vid.play().catch(() => {});
    }

    const step = (now: number) => {
      const elapsed = now - startTime;
      const linearT = Math.min(1, elapsed / SIMULATION_DURATION_MS);
      const nextProgress = Math.min(100, Math.round(linearT * 100));
      setProgress(nextProgress);

      if (linearT < 1) {
        rafRef.current = requestAnimationFrame(step);
      } else {
        setIsDone(true);
        if (previewVideoRef.current) {
          previewVideoRef.current.pause();
        }
        completeTimerRef.current = window.setTimeout(() => {
          onCompleteRef.current();
        }, 850);
      }
    };

    rafRef.current = requestAnimationFrame(step);

    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      if (completeTimerRef.current !== null) window.clearTimeout(completeTimerRef.current);
    };
  }, [runSeed, alreadyCompleted]);

  // Compute current pipeline stages from progress
  const stages = useMemo<AnalysisStageItem[]>(() => {
    return PIPELINE_BLUEPRINT.map((st) => {
      const status =
        progress >= st.endPercent
          ? 'completed'
          : progress >= st.startPercent
            ? 'running'
            : 'pending';
      return { ...st, status };
    });
  }, [progress]);

  const activeStage = stages.find((s) => s.status === 'running') || stages[stages.length - 1];

  // Trajectory animation sync: starts smoothly once ROI stage unlocks (~30% -> 98%)
  const trajectoryRevealRatio = useMemo(() => {
    if (progress <= 22) return 0;
    if (progress >= 96) return 1;
    return (progress - 22) / (96 - 22);
  }, [progress]);

  const points = scenario.analytics.trajectoryPoints;
  const visibleCount = Math.max(
    1,
    Math.round(trajectoryRevealRatio * points.length)
  );
  const visiblePoints = points.slice(0, visibleCount);
  const currentTip = visiblePoints[visiblePoints.length - 1] || points[0];

  // Build clean SVG path segments grouped by penDown vs lift
  const strokePaths = useMemo(() => {
    if (trajectoryRevealRatio <= 0 || visiblePoints.length < 2) {
      return { downPaths: [] as string[], liftPaths: [] as string[] };
    }
    const downPaths: string[] = [];
    const liftPaths: string[] = [];
    let currentD = '';
    let currentDown = visiblePoints[0].penDown;

    for (let i = 0; i < visiblePoints.length; i++) {
      const pt = visiblePoints[i];
      if (i === 0) {
        currentD = `M ${pt.x} ${pt.y}`;
        continue;
      }
      if (pt.penDown !== currentDown) {
        currentD += ` L ${pt.x} ${pt.y}`;
        if (currentDown) downPaths.push(currentD);
        else liftPaths.push(currentD);

        currentDown = pt.penDown;
        currentD = `M ${pt.x} ${pt.y}`;
      } else {
        currentD += ` L ${pt.x} ${pt.y}`;
      }
    }

    if (currentD) {
      if (currentDown) downPaths.push(currentD);
      else liftPaths.push(currentD);
    }

    return { downPaths, liftPaths };
  }, [trajectoryRevealRatio, visiblePoints]);

  // Simulated frame numbers
  const fps = 30;
  const totalFrames = Math.max(60, Math.round((video.durationSeconds || 5) * fps));
  const currentFrame = Math.min(totalFrames, Math.max(1, Math.round((progress / 100) * totalFrames)));

  // Rolling status log updates driven by progress thresholds
  const statusLog = useMemo(() => {
    const entries: Array<{ time: string; message: string; active: boolean }> = [];
    if (progress >= 2) {
      entries.push({
        time: '0.2s',
        message: `Loaded "${video.fileName}" (${video.formatLabel}, ${formatDurationPrecise((video.durationSeconds || 4) * 1000)})`,
        active: progress < 12,
      });
    }
    if (progress >= 14) {
      entries.push({
        time: '1.0s',
        message: `Sampled ${totalFrames} sequential video frames at ${fps} fps`,
        active: progress >= 12 && progress < 30,
      });
    }
    if (progress >= 32) {
      entries.push({
        time: '2.1s',
        message: 'Locked simulated paper ROI bounds (82% × 68% center window)',
        active: progress >= 30 && progress < 48,
      });
    }
    if (progress >= 50) {
      entries.push({
        time: '3.4s',
        message: `Tracking simulated pen tip · ${visibleCount} trajectory vectors sampled`,
        active: progress >= 48 && progress < 74,
      });
    }
    if (progress >= 76) {
      entries.push({
        time: '4.9s',
        message: `Identified ${scenario.analytics.directionChangeCount} sharp directional turns & ${scenario.analytics.pauseCount} writing pauses`,
        active: progress >= 74 && progress < 90,
      });
    }
    if (progress >= 92) {
      entries.push({
        time: '6.0s',
        message: `Compiled ${scenario.wordPredictions.length} sample word predictions & confidence scores`,
        active: progress >= 90 && progress < 100,
      });
    }
    if (progress >= 100) {
      entries.push({
        time: '6.4s',
        message: 'Simulation finished — sample prediction ready.',
        active: false,
      });
    }
    return entries;
  }, [progress, video.fileName, video.formatLabel, video.durationSeconds, totalFrames, visibleCount, scenario]);

  const handleReplaySimulation = () => {
    if (completeTimerRef.current !== null) window.clearTimeout(completeTimerRef.current);
    setRunSeed((n) => n + 1);
  };

  return (
    <section className="space-y-6">
      {/* Transparent Simulation Notice Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div>
          <div className="inline-flex items-center gap-2 rounded-full bg-[#e6f3fe] text-[#0075de] px-3 py-1 text-[12px] font-medium mb-2">
            <Cpu className="w-3.5 h-3.5" />
            <span>Simulated Analysis Pipeline · Mock Telemetry Only</span>
          </div>
          <h2 className="text-[28px] sm:text-[36px] font-semibold tracking-[-0.03em] leading-[1.15] text-black">
            {isDone ? 'Simulated pen tracking complete' : 'Analyzing pen movement trajectory…'}
          </h2>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={onBackToPreview}
            className="inline-flex items-center gap-1.5 rounded-[8px] px-3 py-2 text-[14px] font-medium text-black/80 hover:bg-black/[0.05] cursor-pointer"
          >
            <ArrowLeft className="w-4 h-4" />
            <span>Back to Preview</span>
          </button>

          {isDone && (
            <>
              <button
                type="button"
                onClick={handleReplaySimulation}
                className="inline-flex items-center gap-1.5 rounded-[8px] bg-[#e6f3fe] hover:bg-[#d5eafd] text-[#0075de] text-[14px] font-medium px-[14px] py-[7px] cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Replay</span>
              </button>
              <button
                type="button"
                onClick={onGoToResults}
                className="inline-flex items-center gap-1.5 rounded-[8px] bg-[#0075de] hover:bg-[#097fe8] text-white text-[14px] font-medium px-[15px] py-[7px] cursor-pointer"
              >
                <span>View Results</span>
                <ArrowRight className="w-4 h-4" />
              </button>
            </>
          )}
        </div>
      </div>

      {/* Main 2-Column Studio Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left: Dark Island Optical Tracking Stage (#02093a per DESIGN.md) */}
        <div className="lg:col-span-7 dark-island-card p-5 sm:p-6 space-y-4 studio-mockup-elevation">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <span
                className={`w-2 h-2 rounded-full ${
                  isDone ? 'bg-[#62aef0]' : 'bg-[#ffb110] animate-pulse-dot'
                }`}
              />
              <span className="text-[13px] font-medium text-white/90">
                Simulated Optical Pen Tracker
              </span>
            </div>
            <span className="text-[12px] text-white/70 tabular-nums">
              Frame {String(currentFrame).padStart(3, '0')} / {totalFrames} · {fps} fps
            </span>
          </div>

          {/* Video Viewport + SVG ROI & Trajectory Overlay */}
          <div className="relative rounded-[10px] overflow-hidden bg-black/50 border border-white/10 aspect-video">
            <video
              ref={previewVideoRef}
              src={video.objectUrl}
              loop
              muted
              playsInline
              className="w-full h-full object-contain opacity-65"
            />

            {/* Simulated ROI Lock Box (appears during Stage 3+) */}
            <div
              className={`pointer-events-none absolute inset-[10%] rounded-[6px] border transition-all duration-300 ${
                progress >= 30
                  ? 'border-[#62aef0]/80 opacity-100 scale-100'
                  : 'border-white/20 opacity-30 scale-95'
              }`}
            >
              {/* Corner Reticles */}
              <span className="absolute -top-0.5 -left-0.5 w-3 h-3 border-t-2 border-l-2 border-[#ffb110]" />
              <span className="absolute -top-0.5 -right-0.5 w-3 h-3 border-t-2 border-r-2 border-[#ffb110]" />
              <span className="absolute -bottom-0.5 -left-0.5 w-3 h-3 border-b-2 border-l-2 border-[#ffb110]" />
              <span className="absolute -bottom-0.5 -right-0.5 w-3 h-3 border-b-2 border-r-2 border-[#ffb110]" />

              <span className="absolute top-2 left-2.5 rounded-full bg-[#02093a]/90 text-[#62aef0] px-2.5 py-0.5 text-[11px] font-medium">
                {progress >= 30 ? 'Simulated Writing ROI Locked' : 'Scanning frame surface…'}
              </span>

              {/* Animated SVG Pen Trajectory inside ROI */}
              <svg
                viewBox="0 0 100 100"
                preserveAspectRatio="none"
                className="w-full h-full overflow-visible"
              >
                {/* Faint baseline preview grid */}
                <line x1="6" y1="35" x2="94" y2="35" stroke="rgba(255,255,255,0.08)" strokeWidth="0.4" />
                <line x1="6" y1="68" x2="94" y2="68" stroke="rgba(255,255,255,0.08)" strokeWidth="0.4" />

                {/* Airborne pen-lift paths */}
                {strokePaths.liftPaths.map((d, idx) => (
                  <path
                    key={`lift-${idx}`}
                    d={d}
                    fill="none"
                    stroke="#62aef0"
                    strokeWidth="0.65"
                    strokeDasharray="1.5 1.5"
                    strokeOpacity={0.7}
                  />
                ))}

                {/* Active pen-down inkless trajectory */}
                {strokePaths.downPaths.map((d, idx) => (
                  <path
                    key={`down-${idx}`}
                    d={d}
                    fill="none"
                    stroke="#ffb110"
                    strokeWidth="1.25"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                ))}

                {/* Active Pen Tip Crosshair */}
                {trajectoryRevealRatio > 0 && currentTip && (
                  <g transform={`translate(${currentTip.x}, ${currentTip.y})`}>
                    <circle r="3.2" fill="none" stroke="#f64932" strokeWidth="0.6" strokeOpacity="0.85" />
                    <circle r="1.35" fill="#f64932" />
                  </g>
                )}
              </svg>
            </div>
          </div>

          {/* Live Kinematic Telemetry Bar */}
          <div className="grid grid-cols-3 gap-3 pt-1">
            <div className="rounded-[8px] bg-white/[0.06] border border-white/10 px-3 py-2.5">
              <p className="text-[11px] text-white/60">Simulated Tip XY</p>
              <p className="text-[14px] font-semibold text-white tabular-nums mt-0.5">
                {trajectoryRevealRatio > 0 && currentTip
                  ? `${Math.round(currentTip.x * 7.2)}, ${Math.round(currentTip.y * 2.6)}`
                  : '— , —'}
              </p>
            </div>
            <div className="rounded-[8px] bg-white/[0.06] border border-white/10 px-3 py-2.5">
              <p className="text-[11px] text-white/60">Pen Velocity</p>
              <p className="text-[14px] font-semibold text-[#ffb110] tabular-nums mt-0.5">
                {trajectoryRevealRatio > 0 && currentTip
                  ? `${currentTip.speedPxPerSec} px/s`
                  : '0 px/s'}
              </p>
            </div>
            <div className="rounded-[8px] bg-white/[0.06] border border-white/10 px-3 py-2.5">
              <p className="text-[11px] text-white/60">Contact State</p>
              <p className="text-[14px] font-semibold text-[#62aef0] mt-0.5">
                {trajectoryRevealRatio <= 0
                  ? 'Standby'
                  : currentTip?.penDown
                    ? 'Pen Down'
                    : 'Hover Lift'}
              </p>
            </div>
          </div>
        </div>

        {/* Right: White Feature Card — Progress, Stages & Status Updates */}
        <div className="lg:col-span-5 paper-card p-6 space-y-6">
          {/* Overall Progress Header */}
          <div>
            <div className="flex items-end justify-between gap-2 mb-2">
              <div>
                <p className="text-[12px] font-medium uppercase tracking-[0.04em] text-[#757575]">
                  Overall Progress
                </p>
                <p className="text-[14px] font-medium text-black mt-0.5">
                  {isDone ? 'Simulation Complete' : activeStage.title}
                </p>
              </div>
              <span className="text-[32px] font-bold tracking-[-0.03em] leading-none text-black tabular-nums">
                {progress}%
              </span>
            </div>

            <div className="h-2.5 w-full rounded-full bg-[#f6f5f4] overflow-hidden border border-black/[0.06]">
              <div
                className="h-full bg-[#0075de] rounded-full transition-all duration-150"
                style={{ width: `${progress}%` }}
              />
            </div>
          </div>

          {/* 6 Processing Stage Indicators */}
          <div className="space-y-2.5">
            <p className="text-[12px] font-medium uppercase tracking-[0.04em] text-[#757575]">
              Simulated Processing Stages
            </p>
            <ul className="space-y-2">
              {stages.map((st, idx) => {
                const isRunning = st.status === 'running';
                const isCompleted = st.status === 'completed';

                return (
                  <li
                    key={st.id}
                    className={`rounded-[8px] border px-3.5 py-2.5 flex items-start gap-3 ${
                      isRunning
                        ? 'bg-[#e6f3fe] border-[#0075de]/30'
                        : isCompleted
                          ? 'bg-white border-black/[0.08]'
                          : 'bg-[#f6f5f4]/60 border-black/[0.05]'
                    }`}
                  >
                    <span className="mt-0.5 shrink-0">
                      {isCompleted ? (
                        <CheckCircle2 className="w-4 h-4 text-[#0075de]" />
                      ) : isRunning ? (
                        <Loader2 className="w-4 h-4 text-[#0075de] animate-spin" />
                      ) : (
                        <span className="w-4 h-4 rounded-full border border-black/20 flex items-center justify-center text-[10px] font-medium text-black/45 tabular-nums">
                          {idx + 1}
                        </span>
                      )}
                    </span>

                    <div className="min-w-0 flex-1">
                      <div className="flex items-center justify-between gap-2">
                        <p
                          className={`text-[14px] font-medium ${
                            st.status === 'pending' ? 'text-black/45' : 'text-black'
                          }`}
                        >
                          {st.title}
                        </p>
                        <span
                          className={`text-[11px] font-medium px-2 py-0.5 rounded-full shrink-0 ${
                            isCompleted
                              ? 'bg-[#f6f5f4] text-[#615d59]'
                              : isRunning
                                ? 'bg-[#0075de] text-white'
                                : 'text-black/40'
                          }`}
                        >
                          {isCompleted ? 'Done' : isRunning ? 'Active' : 'Queued'}
                        </span>
                      </div>
                      <p className="text-[12px] text-[#615d59] mt-0.5">{st.detail}</p>
                    </div>
                  </li>
                );
              })}
            </ul>
          </div>

          {/* Live Status Feed */}
          <div className="pt-2 border-t border-black/[0.08]">
            <div className="flex items-center gap-1.5 text-[12px] font-medium text-[#757575] mb-2">
              <Activity className="w-3.5 h-3.5" />
              <span>Simulation Log</span>
            </div>
            <div className="rounded-[8px] bg-[#f6f5f4] border border-black/[0.06] p-3 space-y-1.5 max-h-36 overflow-y-auto">
              {statusLog.map((entry, idx) => (
                <div key={idx} className="flex items-baseline gap-2 text-[12px]">
                  <span className="text-[#757575] tabular-nums shrink-0 font-medium">
                    [{entry.time}]
                  </span>
                  <span className={entry.active ? 'text-black font-medium' : 'text-[#615d59]'}>
                    {entry.message}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
