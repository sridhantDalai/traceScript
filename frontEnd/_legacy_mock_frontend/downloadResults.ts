import type { MockPredictionScenario } from '../types/prediction';
import type { VideoAsset } from '../types/video';
import { formatDuration } from './formatters';

export async function copyTextToClipboard(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Fall back to execCommand below
  }

  try {
    const textarea = document.createElement('textarea');
    textarea.value = text;
    textarea.setAttribute('readonly', '');
    textarea.style.position = 'fixed';
    textarea.style.left = '-9999px';
    textarea.style.top = '0';
    document.body.appendChild(textarea);
    textarea.focus({ preventScroll: true });
    textarea.select();
    textarea.setSelectionRange(0, text.length);
    const ok = document.execCommand('copy');
    document.body.removeChild(textarea);
    return ok;
  } catch {
    return false;
  }
}

function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function downloadPredictionAsJson(
  scenario: MockPredictionScenario,
  video: VideoAsset
): void {
  const payload = {
    notice: 'SIMULATED FRONTEND OUTPUT — Mock sample prediction, not real ML inference.',
    exportedAt: new Date().toISOString(),
    videoMetadata: {
      fileName: video.fileName,
      source: video.source,
      format: video.formatLabel,
      durationSeconds: Number(video.durationSeconds.toFixed(2)),
      fileSizeBytes: video.fileSizeBytes,
    },
    prediction: {
      predictedText: scenario.predictedText,
      overallConfidencePercent: scenario.overallConfidence,
      writingStyleLabel: scenario.writingStyleLabel,
      wordLevelPredictions: scenario.wordPredictions.map((w) => ({
        word: w.word,
        confidence: w.confidence,
        startTimeMs: w.startTimeMs,
        endTimeMs: w.endTimeMs,
        strokeCount: w.strokeCount,
        directionChanges: w.directionChanges,
        candidates: w.candidates,
      })),
      alternativePredictions: scenario.alternatives,
    },
    motionAnalyticsSummary: {
      totalDurationMs: scenario.analytics.totalDurationMs,
      activeWritingMs: scenario.analytics.activeWritingMs,
      pauseTotalMs: scenario.analytics.pauseTotalMs,
      meanSpeedPxPerSec: scenario.analytics.meanSpeedPxPerSec,
      peakSpeedPxPerSec: scenario.analytics.peakSpeedPxPerSec,
      directionChangeCount: scenario.analytics.directionChangeCount,
      pauseCount: scenario.analytics.pauseCount,
    },
  };

  const blob = new Blob([JSON.stringify(payload, null, 2)], {
    type: 'application/json',
  });
  const baseName = video.fileName.replace(/\.[^/.]+$/, '') || 'tracescript-prediction';
  triggerBlobDownload(blob, `${baseName}-simulated-results.json`);
}

export function downloadPredictionAsTxt(
  scenario: MockPredictionScenario,
  video: VideoAsset
): void {
  const lines = [
    'TraceScript — Simulated Handwriting Prediction Report',
    'NOTICE: This output is simulated mock data for frontend demonstration only.',
    '========================================================================',
    `Video File: ${video.fileName} (${video.formatLabel}, ${formatDuration(video.durationSeconds)})`,
    `Style Profile: ${scenario.writingStyleLabel}`,
    `Simulated Match Confidence: ${scenario.overallConfidence.toFixed(1)}%`,
    '',
    'PREDICTED TEXT:',
    scenario.predictedText,
    '',
    'WORD-LEVEL CONFIDENCES:',
    ...scenario.wordPredictions.map(
      (w, idx) =>
        `  ${idx + 1}. "${w.word}" — ${w.confidence.toFixed(1)}% (${w.strokeCount} strokes, ${w.directionChanges} turns)`
    ),
    '',
    'ALTERNATIVE HYPOTHESES:',
    ...scenario.alternatives.map(
      (a) => `  #${a.rank} (${a.confidence.toFixed(1)}%): "${a.text}" — ${a.note}`
    ),
    '',
    'MOTION ANALYTICS SUMMARY:',
    `  Active Writing: ${(scenario.analytics.activeWritingMs / 1000).toFixed(1)}s | Pauses: ${(scenario.analytics.pauseTotalMs / 1000).toFixed(1)}s (${scenario.analytics.pauseCount} stops)`,
    `  Mean Speed: ${scenario.analytics.meanSpeedPxPerSec} px/s | Peak Speed: ${scenario.analytics.peakSpeedPxPerSec} px/s`,
    `  Direction Changes: ${scenario.analytics.directionChangeCount}`,
  ];

  const blob = new Blob([lines.join('\n')], { type: 'text/plain;charset=utf-8' });
  const baseName = video.fileName.replace(/\.[^/.]+$/, '') || 'tracescript-prediction';
  triggerBlobDownload(blob, `${baseName}-simulated-results.txt`);
}
