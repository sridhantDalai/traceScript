// Types mirroring the backend API (backEnd/app/schemas/response.py).

export type JobState = 'queued' | 'processing' | 'completed' | 'failed';
export type StageState = 'pending' | 'running' | 'completed' | 'failed' | 'skipped';

export interface StageStatus {
  id: string;
  title: string;
  detail: string;
  status: StageState;
  started_at: number | null;
  finished_at: number | null;
}

export interface RecognitionCandidate {
  text: string;
  log_prob: number;
  share: number;
}

export type RecognitionStatus = 'recognized' | 'insufficient_evidence' | 'not_applicable' | 'not_available';

export interface RecognitionResult {
  status: RecognitionStatus;
  reason: string | null;
  predicted_text: string | null;
  confidence: number | null;
  candidates: RecognitionCandidate[];
  lexicon_candidates: RecognitionCandidate[];
  evidence_basis: string;
  model: {
    state: string;
    detail: string;
    device: string;
    checkpoint: string | null;
    training: Record<string, unknown> | null;
  };
  diagnostic_model_output: (Record<string, unknown> & { is_prediction: false; notice: string }) | null;
}

export interface TrackingAssessment {
  tracked_point: 'pen_tip' | 'pen_upper_end';
  tracked_point_description: string;
  frames_total: number;
  frames_detected: number;
  frames_predicted: number;
  frames_lost: number;
  detected_fraction: number;
  usable_fraction: number;
  outliers_rejected: number;
  median_confidence: number;
  camera_shift_px_max_abs: number;
  trajectory_extent_px: [number, number];
  jitter_px_median_second_difference: number | null;
  noise_floor_speed_px_s: number;
  pen_contact_observable: boolean;
  pen_contact_note: string;
}

export interface DirectionBin {
  label: string;
  angle_center_deg: number;
  sample_count: number;
  share_percent: number;
}

export interface MotionAnalytics {
  total_duration_ms: number;
  tracked_duration_ms: number;
  moving_duration_ms: number;
  pause_duration_ms: number;
  gap_duration_ms: number;
  path_length_px: number;
  mean_speed_px_s: number;
  median_speed_px_s: number;
  peak_speed_px_s: number;
  movement_segment_count: number;
  pause_count: number;
  tracking_gap_count: number;
  direction_change_count: number;
  direction_change_indices: number[];
  direction_change_threshold_deg: number;
  extent_px: { x_min: number | null; x_max: number | null; y_min: number | null; y_max: number | null };
  direction_bins: DirectionBin[];
}

export interface Segment {
  id: number;
  kind: 'movement' | 'pause' | 'tracking_gap';
  start_index: number;
  end_index: number;
  start_ms: number;
  end_ms: number;
  duration_ms: number;
  path_length_px: number;
  mean_speed: number | null;
  x: number | null;
  y: number | null;
}

export interface CandidateBoundary {
  index: number;
  time_ms: number;
  kind: 'pause' | 'velocity_minimum' | 'tracking_gap';
  strength: number;
  note: string;
}

export interface Segmentation {
  segments: Segment[];
  candidate_boundaries: CandidateBoundary[];
  speed_threshold_low: number;
  speed_threshold_high: number;
  noise_floor_speed: number;
  pen_state: 'unknown';
}

export interface AnalysisResult {
  video: {
    width: number;
    height: number;
    fps_reported: number;
    fps_measured: number;
    frame_count_reported: number;
    frames_decoded: number;
    duration_s_measured: number;
    variable_frame_rate: boolean;
    codec: string;
    has_audio: boolean | null;
  };
  tracking: {
    status_counts: Record<string, number>;
    tracklets_found: number;
    coverage: number;
    assessment: TrackingAssessment;
  };
  trajectory_summary: { n_samples: number; duration_ms: number; path_length_px: number };
  segmentation: Segmentation;
  analytics: MotionAnalytics;
  recognition: RecognitionResult;
  frame_quality: Record<string, number | null>;
  artifacts: Record<string, string>;
  representative_frames: string[];
  processing: { timings_s: Record<string, number>; ms_per_frame: number; process_resolution: [number, number] };
  warnings: string[];
}

export interface AnalysisJob {
  analysis_id: string;
  status: JobState;
  progress: number;
  current_stage: string | null;
  message: string | null;
  stages: StageStatus[];
  file_name: string;
  file_size_bytes: number;
  created_at: number;
  updated_at: number;
  error: { code: string; message: string } | null;
  links: Record<string, string>;
  result: AnalysisResult | null;
}

export interface TrajectorySample {
  frame_index: number;
  timestamp_ms: number;
  tracking_status: 'detected' | 'predicted' | 'lost';
  confidence: number;
  x_img: number | null;
  y_img: number | null;
  x: number | null;
  y: number | null;
  x_norm: number | null;
  y_norm: number | null;
  x_smooth: number | null;
  y_smooth: number | null;
  speed: number | null;
  acceleration: number | null;
  direction_deg: number | null;
  curvature: number | null;
  pen_orientation_deg: number | null;
  segment_kind: string;
  segment_id: number;
  pen_state: string;
}

export interface TrajectoryResponse {
  meta: Record<string, unknown>;
  fields: string[];
  samples: TrajectorySample[];
}

export interface ArtifactInfo {
  name: string;
  kind: 'plot' | 'frame' | 'data';
  url: string;
  description: string;
}

export interface HealthResponse {
  status: 'ok' | 'degraded';
  version: string;
  components: Record<string, { available: boolean; [k: string]: unknown }>;
  jobs: Record<string, number>;
}
