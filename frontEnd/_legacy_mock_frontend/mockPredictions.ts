import type { MockPredictionScenario, WordPrediction } from '../types/prediction';
import type { VideoAsset } from '../types/video';
import { generateHandwritingKinematics } from './trajectoryGenerator';

interface ScenarioBlueprint {
  id: string;
  title: string;
  writingStyleLabel: string;
  description: string;
  predictedText: string;
  overallConfidence: number;
  baseDurationMs: number;
  insightSummary: string;
  words: Array<{
    word: string;
    confidence: number;
    dominantSlantDeg: number;
    candidates: Array<{ text: string; confidence: number }>;
  }>;
  alternatives: Array<{
    id: string;
    rank: number;
    text: string;
    confidence: number;
    note: string;
    changedWordIndices: number[];
  }>;
}

const SCENARIO_BLUEPRINTS: ScenarioBlueprint[] = [
  {
    id: 'note-meeting',
    title: 'Quick Desk Note — "Meet in studio B at noon"',
    writingStyleLabel: 'Mixed Print & Cursive',
    description: 'Brisk horizontal notebook phrasing with clear word-gap pauses and vertical ascenders.',
    predictedText: 'Meet in studio B at noon',
    overallConfidence: 91.4,
    baseDurationMs: 7400,
    insightSummary:
      'Sharp vertical ascenders on "t" and "d" paired with crisp ~390 ms lift pauses between words match short memorandum handwriting rhythm.',
    words: [
      {
        word: 'Meet',
        confidence: 94.2,
        dominantSlantDeg: 9,
        candidates: [
          { text: 'Meet', confidence: 94.2 },
          { text: 'Wait', confidence: 4.1 },
          { text: 'Neat', confidence: 1.7 },
        ],
      },
      {
        word: 'in',
        confidence: 96.5,
        dominantSlantDeg: 7,
        candidates: [
          { text: 'in', confidence: 96.5 },
          { text: 'on', confidence: 2.6 },
          { text: 'is', confidence: 0.9 },
        ],
      },
      {
        word: 'studio',
        confidence: 89.8,
        dominantSlantDeg: 12,
        candidates: [
          { text: 'studio', confidence: 89.8 },
          { text: 'study', confidence: 7.4 },
          { text: 'station', confidence: 2.8 },
        ],
      },
      {
        word: 'B',
        confidence: 82.6,
        dominantSlantDeg: 4,
        candidates: [
          { text: 'B', confidence: 82.6 },
          { text: '8', confidence: 13.5 },
          { text: 'R', confidence: 3.9 },
        ],
      },
      {
        word: 'at',
        confidence: 95.1,
        dominantSlantDeg: 10,
        candidates: [
          { text: 'at', confidence: 95.1 },
          { text: 'by', confidence: 3.4 },
          { text: 'or', confidence: 1.5 },
        ],
      },
      {
        word: 'noon',
        confidence: 90.2,
        dominantSlantDeg: 11,
        candidates: [
          { text: 'noon', confidence: 90.2 },
          { text: 'soon', confidence: 6.9 },
          { text: 'moon', confidence: 2.9 },
        ],
      },
    ],
    alternatives: [
      {
        id: 'alt-1',
        rank: 2,
        text: 'Meet in studio 8 at noon',
        confidence: 84.1,
        note: 'Double-loop stroke on token #4 also resembles numeral "8".',
        changedWordIndices: [3],
      },
      {
        id: 'alt-2',
        rank: 3,
        text: 'Wait in studio B at noon',
        confidence: 73.6,
        note: 'Initial upstroke cadence on token #1 overlaps with "W-a-i-t".',
        changedWordIndices: [0],
      },
      {
        id: 'alt-3',
        rank: 4,
        text: 'Meet in study B at soon',
        confidence: 61.9,
        note: 'Lower-confidence suffix oscillation on tokens #3 and #6.',
        changedWordIndices: [2, 5],
      },
    ],
  },
  {
    id: 'cursive-signal',
    title: 'Cursive Phrase — "Motion reveals silent ink"',
    writingStyleLabel: 'Flowing Cursive',
    description: 'Continuous baseline ligatures with pronounced loops and fluid directional sweeps.',
    predictedText: 'Motion reveals silent ink',
    overallConfidence: 88.7,
    baseDurationMs: 6800,
    insightSummary:
      'Continuous low-lift transitions and smooth counter-clockwise loops highlight connected cursive script with predictable rhythmic inflection peaks.',
    words: [
      {
        word: 'Motion',
        confidence: 91.0,
        dominantSlantDeg: 14,
        candidates: [
          { text: 'Motion', confidence: 91.0 },
          { text: 'Notion', confidence: 6.8 },
          { text: 'Motive', confidence: 2.2 },
        ],
      },
      {
        word: 'reveals',
        confidence: 86.4,
        dominantSlantDeg: 13,
        candidates: [
          { text: 'reveals', confidence: 86.4 },
          { text: 'recalls', confidence: 9.2 },
          { text: 'repeats', confidence: 4.4 },
        ],
      },
      {
        word: 'silent',
        confidence: 84.9,
        dominantSlantDeg: 12,
        candidates: [
          { text: 'silent', confidence: 84.9 },
          { text: 'silver', confidence: 11.1 },
          { text: 'select', confidence: 4.0 },
        ],
      },
      {
        word: 'ink',
        confidence: 92.6,
        dominantSlantDeg: 10,
        candidates: [
          { text: 'ink', confidence: 92.6 },
          { text: 'link', confidence: 5.1 },
          { text: 'arc', confidence: 2.3 },
        ],
      },
    ],
    alternatives: [
      {
        id: 'alt-1',
        rank: 2,
        text: 'Motion reveals silver ink',
        confidence: 81.2,
        note: 'Terminal glide in token #3 shares velocity decay with "v-e-r".',
        changedWordIndices: [2],
      },
      {
        id: 'alt-2',
        rank: 3,
        text: 'Notion reveals silent ink',
        confidence: 76.5,
        note: 'Initial arch count on token #1 closely borders capital "N".',
        changedWordIndices: [0],
      },
      {
        id: 'alt-3',
        rank: 4,
        text: 'Motion recalls silent ink',
        confidence: 69.8,
        note: 'Mid-word double inflection on token #2 matches double-"l" bounce.',
        changedWordIndices: [1],
      },
    ],
  },
  {
    id: 'sketch-formula',
    title: 'Deliberate Equation — "Delta v equals alpha t"',
    writingStyleLabel: 'Deliberate Block Script',
    description: 'Segmented symbol strokes with longer hesitation pauses between terms.',
    predictedText: 'Delta v equals alpha t',
    overallConfidence: 86.2,
    baseDurationMs: 8200,
    insightSummary:
      'Longer inter-token hover pauses (~460 ms) and crisp angular vertices separate mathematical terms from flowing prose.',
    words: [
      {
        word: 'Delta',
        confidence: 88.9,
        dominantSlantDeg: 5,
        candidates: [
          { text: 'Delta', confidence: 88.9 },
          { text: 'Data', confidence: 8.1 },
          { text: 'Beta', confidence: 3.0 },
        ],
      },
      {
        word: 'v',
        confidence: 81.5,
        dominantSlantDeg: 3,
        candidates: [
          { text: 'v', confidence: 81.5 },
          { text: 'u', confidence: 13.8 },
          { text: 'r', confidence: 4.7 },
        ],
      },
      {
        word: 'equals',
        confidence: 90.4,
        dominantSlantDeg: 8,
        candidates: [
          { text: 'equals', confidence: 90.4 },
          { text: 'excess', confidence: 6.2 },
          { text: 'enters', confidence: 3.4 },
        ],
      },
      {
        word: 'alpha',
        confidence: 83.2,
        dominantSlantDeg: 9,
        candidates: [
          { text: 'alpha', confidence: 83.2 },
          { text: 'angle', confidence: 10.6 },
          { text: 'align', confidence: 6.2 },
        ],
      },
      {
        word: 't',
        confidence: 87.0,
        dominantSlantDeg: 4,
        candidates: [
          { text: 't', confidence: 87.0 },
          { text: 'x', confidence: 8.9 },
          { text: 'f', confidence: 4.1 },
        ],
      },
    ],
    alternatives: [
      {
        id: 'alt-1',
        rank: 2,
        text: 'Delta u equals alpha t',
        confidence: 78.4,
        note: 'Rounded bottom turn on token #2 makes "v" and "u" close.',
        changedWordIndices: [1],
      },
      {
        id: 'alt-2',
        rank: 3,
        text: 'Delta v equals angle t',
        confidence: 71.1,
        note: 'Descender tail on token #4 mirrors "g" curvature signature.',
        changedWordIndices: [3],
      },
      {
        id: 'alt-3',
        rank: 4,
        text: 'Data v equals alpha x',
        confidence: 62.5,
        note: 'Crossbar lift on token #5 shares stroke order with "x".',
        changedWordIndices: [0, 4],
      },
    ],
  },
];

export const SAMPLE_SCENARIO_SUMMARIES = SCENARIO_BLUEPRINTS.map((s) => ({
  id: s.id,
  title: s.title,
  writingStyleLabel: s.writingStyleLabel,
  description: s.description,
  predictedText: s.predictedText,
}));

function hashString(str: string): number {
  let h = 0;
  for (let i = 0; i < str.length; i++) {
    h = (h * 31 + str.charCodeAt(i)) >>> 0;
  }
  return h;
}

/**
 * Resolves a deterministic mock prediction payload for a video asset.
 * When a real backend replaces this module, swap this function with an API client call.
 */
export function buildMockPredictionForVideo(
  video: VideoAsset,
  overrideScenarioId?: string
): MockPredictionScenario {
  const chosenId = overrideScenarioId || video.sampleScenarioId;
  let blueprint = SCENARIO_BLUEPRINTS.find((b) => b.id === chosenId);

  if (!blueprint) {
    const idx = hashString(`${video.fileName}-${video.fileSizeBytes}`) % SCENARIO_BLUEPRINTS.length;
    blueprint = SCENARIO_BLUEPRINTS[idx];
  }

  const targetDurationMs =
    Number.isFinite(video.durationSeconds) && video.durationSeconds >= 1.5
      ? Math.min(30000, Math.round(video.durationSeconds * 1000))
      : blueprint.baseDurationMs;

  const initialWords: WordPrediction[] = blueprint.words.map((w, idx) => ({
    id: `${blueprint.id}-word-${idx}`,
    word: w.word,
    confidence: w.confidence,
    startTimeMs: 0,
    endTimeMs: 0,
    strokeCount: 0,
    directionChanges: 0,
    pauseAfterMs: 0,
    dominantSlantDeg: w.dominantSlantDeg,
    candidates: w.candidates,
  }));

  const seed = hashString(blueprint.id) % 7;
  const { wordsWithTiming, analytics } = generateHandwritingKinematics(
    initialWords,
    targetDurationMs,
    seed,
    blueprint.insightSummary
  );

  return {
    id: blueprint.id,
    title: blueprint.title,
    writingStyleLabel: blueprint.writingStyleLabel,
    description: blueprint.description,
    isSimulatedMock: true,
    predictedText: blueprint.predictedText,
    overallConfidence: blueprint.overallConfidence,
    wordPredictions: wordsWithTiming,
    alternatives: blueprint.alternatives,
    analytics,
  };
}
