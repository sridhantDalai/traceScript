export type AppWorkflowStep = 'capture' | 'analysis' | 'results' | 'analytics';

export type CaptureMode = 'upload' | 'webcam';

export type VideoSource = 'upload' | 'webcam' | 'sample';

export type PlaybackSpeed = 0.5 | 0.75 | 1 | 1.5 | 2;

export interface VideoAsset {
  id: string;
  objectUrl: string;
  fileName: string;
  fileSizeBytes: number;
  mimeType: string;
  formatLabel: string;
  durationSeconds: number;
  width?: number;
  height?: number;
  source: VideoSource;
  createdAtIso: string;
  sampleScenarioId?: string;
}

export type RecordingLifecycle =
  | 'idle'
  | 'requesting'
  | 'ready'
  | 'recording'
  | 'paused'
  | 'error'
  | 'unsupported';

export interface CameraErrorInfo {
  code: 'permission-denied' | 'not-found' | 'in-use' | 'unsupported' | 'unknown';
  title: string;
  message: string;
}
