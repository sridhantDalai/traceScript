export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB'];
  const exp = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)));
  const val = bytes / Math.pow(1024, exp);
  return `${val >= 10 || exp === 0 ? val.toFixed(0) : val.toFixed(1)} ${units[exp]}`;
}

export function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '00:00';
  const rounded = Math.floor(seconds);
  const mins = Math.floor(rounded / 60);
  const secs = rounded % 60;
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

export function formatDurationPrecise(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) return '0.0s';
  return `${(ms / 1000).toFixed(1)}s`;
}

export interface VideoValidationResult {
  valid: boolean;
  errorTitle?: string;
  errorMessage?: string;
  formatLabel?: string;
}

const SUPPORTED_EXTENSIONS = ['mp4', 'mov', 'webm'];
const SUPPORTED_MIME_PREFIXES = ['video/mp4', 'video/quicktime', 'video/webm'];
const MAX_LOCAL_VIDEO_BYTES = 500 * 1024 * 1024; // 500 MB safety guard for browser memory

export function validateVideoFile(file: File): VideoValidationResult {
  if (!file) {
    return {
      valid: false,
      errorTitle: 'No file selected',
      errorMessage: 'Please select an MP4, MOV, or WebM video file.',
    };
  }

  if (file.size === 0) {
    return {
      valid: false,
      errorTitle: 'Empty file detected',
      errorMessage: `"${file.name}" has 0 bytes and cannot be decoded by the browser.`,
    };
  }

  if (file.size > MAX_LOCAL_VIDEO_BYTES) {
    return {
      valid: false,
      errorTitle: 'File exceeds browser limit',
      errorMessage: `"${file.name}" is ${formatBytes(file.size)}. Please choose a clip under 500 MB for local preview.`,
    };
  }

  const ext = file.name.split('.').pop()?.toLowerCase() ?? '';
  const mime = (file.type || '').toLowerCase();

  const matchesMime = SUPPORTED_MIME_PREFIXES.some((m) => mime.includes(m));
  const matchesExt = SUPPORTED_EXTENSIONS.includes(ext);

  if (!matchesMime && !matchesExt) {
    return {
      valid: false,
      errorTitle: 'Unsupported file format',
      errorMessage: `"${file.name}" (${mime || ext || 'unknown type'}) is not supported. Please upload an MP4, MOV, or WebM video.`,
    };
  }

  // Probe browser codec/container playback capability where available
  const probeVideo = document.createElement('video');
  if (mime && typeof probeVideo.canPlayType === 'function') {
    const canPlay = probeVideo.canPlayType(mime);
    if (canPlay === '' && ext !== 'mov') {
      return {
        valid: false,
        errorTitle: 'Browser cannot play this video codec',
        errorMessage: `Your browser reports no playback support for "${mime}". Try converting the video to H.264 MP4 or WebM.`,
      };
    }
  }

  const formatLabel = ext ? ext.toUpperCase() : mime.replace('video/', '').toUpperCase() || 'VIDEO';
  return { valid: true, formatLabel };
}
