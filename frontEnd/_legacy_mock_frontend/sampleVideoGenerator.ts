import { buildMockPredictionForVideo } from '../data/mockPredictions';
import type { VideoAsset } from '../types/video';

/**
 * Synthesizes an actual playable local WebM video clip using an offscreen HTML5 Canvas
 * depicting a pen tip moving over blank warm notebook paper (with no visible ink left behind,
 * matching the "invisible handwriting" domain). Lets users test Upload/Preview/Analysis
 * immediately even without a local video file or camera.
 */
export async function generateSampleHandwritingVideo(
  scenarioId: string,
  onProgress?: (percent: number) => void
): Promise<VideoAsset> {
  if (typeof MediaRecorder === 'undefined') {
    throw new Error('MediaRecorder is unavailable in this browser.');
  }

  const canvas = document.createElement('canvas');
  canvas.width = 720;
  canvas.height = 420;
  const ctx = canvas.getContext('2d');
  if (!ctx || typeof canvas.captureStream !== 'function') {
    throw new Error('Canvas stream capture is unavailable in this browser.');
  }

  // Generate underlying trajectory points so the pen moves naturally across the paper
  const stubAsset: VideoAsset = {
    id: `stub-${scenarioId}`,
    objectUrl: '',
    fileName: `${scenarioId}-sample.webm`,
    fileSizeBytes: 120000,
    mimeType: 'video/webm',
    formatLabel: 'WEBM',
    durationSeconds: 3.2,
    source: 'sample',
    createdAtIso: new Date().toISOString(),
    sampleScenarioId: scenarioId,
  };
  const scenario = buildMockPredictionForVideo(stubAsset, scenarioId);
  const points = scenario.analytics.trajectoryPoints;
  const clipDurationMs = 3200;

  const mimeCandidates = [
    'video/webm;codecs=vp9',
    'video/webm;codecs=vp8',
    'video/webm',
  ];
  const chosenMime =
    mimeCandidates.find((m) => MediaRecorder.isTypeSupported(m)) || '';

  const stream = canvas.captureStream(30);
  const recorder = chosenMime
    ? new MediaRecorder(stream, { mimeType: chosenMime, videoBitsPerSecond: 1_200_000 })
    : new MediaRecorder(stream);

  const chunks: BlobPart[] = [];
  recorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) chunks.push(e.data);
  };

  const stopped = new Promise<Blob>((resolve, reject) => {
    recorder.onstop = () => {
      resolve(new Blob(chunks, { type: chosenMime || 'video/webm' }));
    };
    recorder.onerror = () => reject(new Error('Failed to encode sample video clip.'));
  });

  recorder.start(100);

  const startMs = performance.now();

  await new Promise<void>((resolve) => {
    const drawFrame = (now: number) => {
      const elapsed = now - startMs;
      const t = Math.min(1, elapsed / clipDurationMs);
      onProgress?.(Math.min(95, Math.round(t * 95)));

      // Draw warm desk surface & crisp ruled paper sheet
      ctx.fillStyle = '#e7e4df';
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      // Paper sheet
      ctx.fillStyle = '#fdfcfb';
      ctx.strokeStyle = 'rgba(0,0,0,0.12)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.roundRect(64, 42, 592, 336, 10);
      ctx.fill();
      ctx.stroke();

      // Notebook ruled lines
      ctx.strokeStyle = 'rgba(0, 117, 222, 0.14)';
      ctx.lineWidth = 1;
      for (let y = 96; y <= 336; y += 44) {
        ctx.beginPath();
        ctx.moveTo(86, y);
        ctx.lineTo(634, y);
        ctx.stroke();
      }
      // Left margin rule
      ctx.strokeStyle = 'rgba(246, 73, 50, 0.18)';
      ctx.beginPath();
      ctx.moveTo(122, 52);
      ctx.lineTo(122, 368);
      ctx.stroke();

      // Subtle paper corner label
      ctx.fillStyle = '#757575';
      ctx.font = '500 12px Inter, system-ui, sans-serif';
      ctx.fillText('SAMPLE DRY-STYLUS CLIP (NO INK)', 86, 72);

      // Interpolate pen tip location from kinematics
      const ptIdx = Math.min(points.length - 1, Math.floor(t * (points.length - 1)));
      const pt = points[ptIdx] || { x: 50, y: 50, penDown: true };
      const tipX = 95 + (pt.x / 100) * 520;
      const tipY = 85 + (pt.y / 100) * 250;

      // Subtle contact shadow beneath nib when penDown
      if (pt.penDown) {
        ctx.fillStyle = 'rgba(0, 0, 0, 0.08)';
        ctx.beginPath();
        ctx.ellipse(tipX + 4, tipY + 4, 8, 4, 0.3, 0, Math.PI * 2);
        ctx.fill();
      }

      // Draw crisp angled stylus / pen body moving across blank paper
      ctx.save();
      ctx.translate(tipX, tipY);
      ctx.rotate(-0.48);

      // Pen nib cone
      ctx.fillStyle = '#222222';
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.lineTo(18, -7);
      ctx.lineTo(18, 7);
      ctx.closePath();
      ctx.fill();

      // Metallic collar
      ctx.fillStyle = '#d4d1cc';
      ctx.fillRect(18, -7.5, 10, 15);

      // Pen barrel
      ctx.fillStyle = '#111111';
      ctx.beginPath();
      ctx.roundRect(28, -8, 128, 16, 4);
      ctx.fill();

      // Accent ring on barrel
      ctx.fillStyle = '#0075de';
      ctx.fillRect(58, -8, 6, 16);

      ctx.restore();

      if (t < 1) {
        requestAnimationFrame(drawFrame);
      } else {
        resolve();
      }
    };

    requestAnimationFrame(drawFrame);
  });

  recorder.stop();
  stream.getTracks().forEach((tr) => tr.stop());
  const blob = await stopped;
  onProgress?.(100);

  const objectUrl = URL.createObjectURL(blob);
  return {
    id: `sample-${scenarioId}-${Date.now()}`,
    objectUrl,
    fileName: `${scenarioId}-sample.webm`,
    fileSizeBytes: blob.size,
    mimeType: blob.type || 'video/webm',
    formatLabel: 'WEBM',
    durationSeconds: clipDurationMs / 1000,
    width: canvas.width,
    height: canvas.height,
    source: 'sample',
    createdAtIso: new Date().toISOString(),
    sampleScenarioId: scenarioId,
  };
}
