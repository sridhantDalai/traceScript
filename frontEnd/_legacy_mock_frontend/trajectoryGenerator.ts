import type {
  DirectionBin,
  MotionAnalyticsData,
  PauseSegment,
  TrajectoryPoint,
  WordPrediction,
} from '../types/prediction';

interface GlyphShapeSeed {
  char: string;
  loops: number;
  hasAscender: boolean;
  hasDescender: boolean;
  hasCrossbar: boolean;
}

function classifyCharacter(ch: string): GlyphShapeSeed {
  const lower = ch.toLowerCase();
  const hasAscender = 'bdfhklt'.includes(lower) || (ch >= 'A' && ch <= 'Z');
  const hasDescender = 'gjpqy'.includes(lower);
  const hasCrossbar = 'ftxAeEfHt'.includes(ch);
  const loops = 'abdegopqBOPQR'.includes(ch) ? 2 : 'mwW'.includes(ch) ? 3 : 1;
  return { char: ch, loops, hasAscender, hasDescender, hasCrossbar };
}

/**
 * Generates physically plausible handwriting stroke coordinates, velocities,
 * directional turns, and inter-word pauses for a given sequence of word predictions.
 * Every analytic summary metric is derived directly from the generated points
 * so all charts remain internally consistent.
 */
export function generateHandwritingKinematics(
  words: WordPrediction[],
  targetDurationMs: number,
  seedOffset = 0,
  insightSummary = ''
): {
  wordsWithTiming: WordPrediction[];
  analytics: MotionAnalyticsData;
} {
  const points: TrajectoryPoint[] = [];
  const pauses: PauseSegment[] = [];

  // Distribute words across 1 or 2 ruled notebook lines cleanly
  const totalChars = words.reduce((acc, w) => acc + w.word.length + 1, 0);
  const useTwoLines = totalChars > 18 || words.length >= 5;
  const splitWordIdx = useTwoLines ? Math.ceil(words.length / 2) : words.length;

  const lineWords = useTwoLines
    ? [words.slice(0, splitWordIdx), words.slice(splitWordIdx)]
    : [words];

  // Allocate time budget cleanly across active words and inter-word pauses
  const safeDurationMs = Math.max(3000, Math.round(targetDurationMs));
  const pauseWeightTotal = words.reduce((acc, _w, idx) => {
    if (idx === words.length - 1) return acc;
    return acc + (idx === splitWordIdx - 1 ? 1.55 : 1.0);
  }, 0);

  const pauseBudgetMs = Math.min(safeDurationMs * 0.24, Math.max(900, pauseWeightTotal * 360));
  const activeBudgetMs = safeDurationMs - pauseBudgetMs;
  const totalCharWeight = words.reduce((acc, w) => acc + Math.max(2, w.word.length), 0);

  let cursorTimeMs = 180; // brief initial settle before first stroke
  const adjustedActiveBudgetMs = Math.max(1800, activeBudgetMs - 300);

  const updatedWords: WordPrediction[] = [];
  let globalWordIdx = 0;
  let pointIdx = 0;
  let strokeCount = 0;

  for (let lineIdx = 0; lineIdx < lineWords.length; lineIdx++) {
    const rowWords = lineWords[lineIdx];
    const baselineY = useTwoLines ? (lineIdx === 0 ? 35 : 68) : 52;
    const totalRowChars = rowWords.reduce((s, w) => s + w.word.length, 0) + (rowWords.length - 1) * 1.8;
    const usableWidth = 78; // x: 11 .. 89
    const charWidth = Math.min(4.6, usableWidth / Math.max(8, totalRowChars));
    const startX = 11 + Math.max(0, (usableWidth - totalRowChars * charWidth) / 2);

    let cursorX = startX;

    for (let wPos = 0; wPos < rowWords.length; wPos++) {
      const wordItem = rowWords[wPos];
      const wIdx = globalWordIdx++;
      const wordWeight = Math.max(2, wordItem.word.length);
      const wordDurationMs = Math.max(
        380,
        Math.round((wordWeight / totalCharWeight) * adjustedActiveBudgetMs)
      );
      const wordStartMs = Math.round(cursorTimeMs);

      const chars = wordItem.word.split('');
      const samplesPerChar = 11;
      const totalWordSamples = Math.max(16, chars.length * samplesPerChar);

      strokeCount += Math.max(1, Math.round(chars.length * 1.35));

      let wordDirChanges = 0;
      const wordStartX = cursorX;

      for (let s = 0; s < totalWordSamples; s++) {
        const progress = s / Math.max(1, totalWordSamples - 1);
        const charFloat = progress * chars.length;
        const charIndex = Math.min(chars.length - 1, Math.floor(charFloat));
        const localT = charFloat - charIndex; // 0..1 within char

        const glyph = classifyCharacter(chars[charIndex]);
        const slantX = Math.sin(localT * Math.PI * 2 * glyph.loops) * (charWidth * 0.24);
        const forwardX = wordStartX + (charIndex + localT) * charWidth + slantX;

        const baseAmp = 5.4;
        const ascBoost = glyph.hasAscender && localT < 0.45 ? -7.4 : 0;
        const descBoost = glyph.hasDescender && localT > 0.55 ? 6.8 : 0;
        const harmonic =
          Math.sin(localT * Math.PI * 2 * glyph.loops + seedOffset + wIdx * 0.7) * baseAmp +
          Math.cos(localT * Math.PI * 3.0 + charIndex * 1.1) * 1.9;

        const y = Math.max(12, Math.min(88, baselineY + harmonic + ascBoost + descBoost));
        const x = Math.max(6, Math.min(94, forwardX));
        const timestampMs = Math.round(wordStartMs + progress * wordDurationMs);

        points.push({
          index: pointIdx++,
          x: Number(x.toFixed(2)),
          y: Number(y.toFixed(2)),
          timestampMs,
          speedPxPerSec: 0,
          angleDeg: 0,
          turnDeltaDeg: 0,
          penDown: true,
          isInflection: false,
          wordIndex: wIdx,
        });

        // Add subtle crossbar micro-lift on letters like 't', 'f', 'A'
        if (glyph.hasCrossbar && Math.abs(localT - 0.72) < 0.05) {
          strokeCount += 1;
        }
      }

      const lastPoint = points[points.length - 1];
      cursorX = wordStartX + chars.length * charWidth + charWidth * 1.75;
      const wordEndMs = Math.round(wordStartMs + wordDurationMs);
      cursorTimeMs = wordEndMs;

      // Determine inter-word pause / airborne pen transition if not the final word
      let pauseAfterMs = 0;
      const isLastWord = wIdx === words.length - 1;
      if (!isLastWord) {
        const isLineBreak = wPos === rowWords.length - 1 && lineIdx < lineWords.length - 1;
        pauseAfterMs = Math.round(
          (pauseBudgetMs / Math.max(1, pauseWeightTotal)) * (isLineBreak ? 1.55 : 1.0)
        );
        const pauseStartMs = wordEndMs;
        const pauseEndMs = wordEndMs + pauseAfterMs;

        const nextLineY = isLineBreak ? (lineIdx === 0 ? 68 : 52) : baselineY;
        const nextLineStartX = isLineBreak ? 13 : cursorX;

        pauses.push({
          id: `pause-${wIdx}`,
          startTimeMs: pauseStartMs,
          endTimeMs: pauseEndMs,
          durationMs: pauseAfterMs,
          kind: isLineBreak ? 'line-return' : pauseAfterMs > 410 ? 'word-gap' : 'letter-hesitation',
          afterWord: wordItem.word,
          x: lastPoint.x,
          y: lastPoint.y,
        });

        // Sample airborne pen-lift points during the pause
        const liftSteps = isLineBreak ? 6 : 4;
        for (let ls = 1; ls <= liftSteps; ls++) {
          const lt = ls / (liftSteps + 1);
          // Dwell near end point for first 45% of pause, then glide swiftly to next word start
          const moveT = lt < 0.45 ? 0 : (lt - 0.45) / 0.55;
          const easeMove = moveT * moveT * (3 - 2 * moveT);
          const lx = lastPoint.x + (nextLineStartX - lastPoint.x) * easeMove;
          const ly =
            lastPoint.y +
            (nextLineY - lastPoint.y) * easeMove -
            Math.sin(moveT * Math.PI) * 3.5;

          points.push({
            index: pointIdx++,
            x: Number(lx.toFixed(2)),
            y: Number(ly.toFixed(2)),
            timestampMs: Math.round(pauseStartMs + lt * pauseAfterMs),
            speedPxPerSec: 0,
            angleDeg: 0,
            turnDeltaDeg: 0,
            penDown: false,
            isInflection: false,
            wordIndex: -1,
          });
        }

        cursorTimeMs = pauseEndMs;
      }

      updatedWords.push({
        ...wordItem,
        startTimeMs: wordStartMs,
        endTimeMs: wordEndMs,
        pauseAfterMs,
        strokeCount: Math.max(2, Math.round(chars.length * 1.4)),
        directionChanges: wordDirChanges, // populated after kinematics pass
      });
    }
  }

  // Second pass: compute true instantaneous speed, heading angle, and directional inflections
  const binCounts = new Array<number>(8).fill(0);
  const binLabels = ['0° (E)', '45° (NE)', '90° (N)', '135° (NW)', '180° (W)', '-135° (SW)', '-90° (S)', '-45° (SE)'];
  const binAngles = [0, 45, 90, 135, 180, -135, -90, -45];

  let speedSum = 0;
  let speedSamples = 0;
  let peakSpeed = 0;
  let totalDirectionChanges = 0;

  // Scale normalized 0..100 paper ROI to realistic video ROI pixels (~720 x 260 px)
  const scaleX = 7.2;
  const scaleY = 2.6;

  for (let i = 0; i < points.length; i++) {
    const curr = points[i];
    const prev = i > 0 ? points[i - 1] : curr;
    const dtSec = Math.max(0.012, (curr.timestampMs - prev.timestampMs) / 1000);
    const dxPx = (curr.x - prev.x) * scaleX;
    const dyPx = (curr.y - prev.y) * scaleY;
    const distPx = Math.hypot(dxPx, dyPx);

    // Note: screen y grows downward, so mathematical up-stroke has negative dyPx
    const angleDeg = i === 0 ? 0 : (Math.atan2(-dyPx, dxPx) * 180) / Math.PI;
    const rawSpeed = i === 0 ? 42 : distPx / dtSec;
    // Clamp ultra-brief airborne jumps while keeping realistic pen speed curve
    const clampedSpeed = curr.penDown ? Math.min(395, Math.max(18, rawSpeed)) : Math.min(280, rawSpeed * 0.55);

    let turnDeltaDeg = 0;
    if (i > 1) {
      let diff = Math.abs(angleDeg - prev.angleDeg);
      if (diff > 180) diff = 360 - diff;
      turnDeltaDeg = diff;
    }

    const isInflection = curr.penDown && i > 1 && turnDeltaDeg >= 44;
    if (isInflection) {
      totalDirectionChanges += 1;
      if (curr.wordIndex >= 0 && updatedWords[curr.wordIndex]) {
        updatedWords[curr.wordIndex].directionChanges += 1;
      }
    }

    curr.speedPxPerSec = Math.round(clampedSpeed);
    curr.angleDeg = Math.round(angleDeg);
    curr.turnDeltaDeg = Math.round(turnDeltaDeg);
    curr.isInflection = isInflection;

    if (curr.penDown) {
      speedSum += curr.speedPxPerSec;
      speedSamples += 1;
      if (curr.speedPxPerSec > peakSpeed) {
        peakSpeed = curr.speedPxPerSec;
      }

      // Quantize direction into 8 compass bins
      const normAngle = ((angleDeg + 360 + 22.5) % 360);
      const binIdx = Math.floor(normAngle / 45) % 8;
      // Map bin index so 0=0°, 1=45°, 2=90°, 3=135°, 4=180°, 5=-135°, 6=-90°, 7=-45°
      binCounts[binIdx] += 1;
    }
  }

  const totalPenSamples = Math.max(1, binCounts.reduce((a, b) => a + b, 0));
  const directionBins: DirectionBin[] = binLabels.map((label, idx) => ({
    label,
    angleCenterDeg: binAngles[idx],
    count: binCounts[idx],
    sharePercent: Math.round((binCounts[idx] / totalPenSamples) * 100),
  }));

  const totalDurationMs = Math.max(
    safeDurationMs,
    points.length > 0 ? points[points.length - 1].timestampMs + 150 : safeDurationMs
  );
  const pauseTotalMs = pauses.reduce((acc, p) => acc + p.durationMs, 0);
  const activeWritingMs = Math.max(500, totalDurationMs - pauseTotalMs);

  return {
    wordsWithTiming: updatedWords,
    analytics: {
      totalDurationMs,
      activeWritingMs,
      pauseTotalMs,
      meanSpeedPxPerSec: Math.round(speedSum / Math.max(1, speedSamples)),
      peakSpeedPxPerSec: Math.round(peakSpeed),
      directionChangeCount: totalDirectionChanges,
      pauseCount: pauses.length,
      strokeCount,
      trajectoryPoints: points,
      pauses,
      directionBins,
      writingInsightSummary:
        insightSummary ||
        'Alternating vertical loops and rightward baselines with distinct inter-word dwell pauses indicate multi-word cursive/print cadence.',
    },
  };
}
