export type AnalysisStageStatus = 'pending' | 'running' | 'completed';

export interface AnalysisStageItem {
  id: string;
  title: string;
  detail: string;
  status: AnalysisStageStatus;
  startPercent: number;
  endPercent: number;
  elapsedMs?: number;
}

export interface WordCandidate {
  text: string;
  confidence: number;
}

export interface WordPrediction {
  id: string;
  word: string;
  confidence: number;
  startTimeMs: number;
  endTimeMs: number;
  strokeCount: number;
  directionChanges: number;
  pauseAfterMs: number;
  dominantSlantDeg: number;
  candidates: WordCandidate[];
}

export interface SentenceAlternative {
  id: string;
  rank: number;
  text: string;
  confidence: number;
  note: string;
  changedWordIndices: number[];
}

export interface TrajectoryPoint {
  index: number;
  /** Normalized horizontal position 0..100 inside writing ROI */
  x: number;
  /** Normalized vertical position 0..100 inside writing ROI */
  y: number;
  timestampMs: number;
  /** Simulated velocity in px/s */
  speedPxPerSec: number;
  /** Instantaneous heading angle in degrees (-180..180) */
  angleDeg: number;
  /** Absolute angular turn delta from previous sample */
  turnDeltaDeg: number;
  /** True when pen tip is pressing on paper, false for airborne travel */
  penDown: boolean;
  /** Marks sharp directional reversal or cusp */
  isInflection: boolean;
  /** Index of the predicted word this sample belongs to, or -1 for inter-word pause */
  wordIndex: number;
}

export interface PauseSegment {
  id: string;
  startTimeMs: number;
  endTimeMs: number;
  durationMs: number;
  kind: 'word-gap' | 'letter-hesitation' | 'line-return';
  afterWord: string;
  x: number;
  y: number;
}

export interface DirectionBin {
  label: string;
  angleCenterDeg: number;
  count: number;
  sharePercent: number;
}

export interface MotionAnalyticsData {
  totalDurationMs: number;
  activeWritingMs: number;
  pauseTotalMs: number;
  meanSpeedPxPerSec: number;
  peakSpeedPxPerSec: number;
  directionChangeCount: number;
  pauseCount: number;
  strokeCount: number;
  trajectoryPoints: TrajectoryPoint[];
  pauses: PauseSegment[];
  directionBins: DirectionBin[];
  writingInsightSummary: string;
}

export interface MockPredictionScenario {
  id: string;
  title: string;
  writingStyleLabel: string;
  description: string;
  isSimulatedMock: true;
  predictedText: string;
  overallConfidence: number;
  wordPredictions: WordPrediction[];
  alternatives: SentenceAlternative[];
  analytics: MotionAnalyticsData;
}
