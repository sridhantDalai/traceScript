import type {
  AnalysisJob,
  ArtifactInfo,
  HealthResponse,
  TrajectoryResponse,
} from '../types/analysis';

/** Backend base URL. Override with VITE_API_BASE_URL (e.g. in frontEnd/.env.local). */
export const API_BASE: string =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') || 'http://localhost:8000';

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function parse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, init);
  } catch {
    throw new ApiError(0, `Cannot reach the analysis backend at ${API_BASE}. Is it running?`);
  }
  return parse<T>(res);
}

export const absoluteUrl = (path: string) => (path.startsWith('http') ? path : `${API_BASE}${path}`);

export function getHealth(): Promise<HealthResponse> {
  return request('/api/health');
}

export interface AnalyzeOptions {
  visiblePenEnd?: 'upper' | 'tip';
  lexicon?: string;
}

/** Upload a video (Blob/File) and queue an analysis. Uses XHR for upload progress. */
export function submitAnalysis(
  blob: Blob,
  fileName: string,
  opts: AnalyzeOptions = {},
  onUploadProgress?: (fraction: number) => void
): Promise<AnalysisJob> {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    form.append('file', blob, fileName);
    form.append('visible_pen_end', opts.visiblePenEnd ?? 'upper');
    if (opts.lexicon) form.append('lexicon', opts.lexicon);
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${API_BASE}/api/analyze`);
    xhr.responseType = 'json';
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && onUploadProgress) onUploadProgress(e.loaded / e.total);
    };
    xhr.onerror = () => reject(new ApiError(0, `Cannot reach the analysis backend at ${API_BASE}. Is it running?`));
    xhr.onload = () => {
      const body = xhr.response;
      if (xhr.status >= 200 && xhr.status < 300) resolve(body as AnalysisJob);
      else reject(new ApiError(xhr.status, body?.detail ? String(body.detail) : `Upload failed (${xhr.status})`));
    };
    xhr.send(form);
  });
}

export function getAnalysis(id: string): Promise<AnalysisJob> {
  return request(`/api/analyze/${encodeURIComponent(id)}`);
}

export function getTrajectory(id: string): Promise<TrajectoryResponse> {
  return request(`/api/analyze/${encodeURIComponent(id)}/trajectory`);
}

export async function listArtifacts(id: string): Promise<ArtifactInfo[]> {
  const r = await request<{ artifacts: ArtifactInfo[] }>(`/api/analyze/${encodeURIComponent(id)}/visualization`);
  return r.artifacts;
}

export const trajectoryCsvUrl = (id: string) => `${API_BASE}/api/analyze/${encodeURIComponent(id)}/trajectory?format=csv`;
