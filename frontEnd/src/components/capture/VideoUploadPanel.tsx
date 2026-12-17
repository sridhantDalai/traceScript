import React, { useRef, useState } from 'react';
import { AlertCircle, Film, Upload, X } from 'lucide-react';
import type { VideoAsset } from '../../types/video';
import { formatBytes, validateVideoFile } from '../../utils/formatters';

interface VideoUploadPanelProps {
  onVideoLoaded: (asset: VideoAsset) => void;
}

interface UploadErrorState {
  title: string;
  message: string;
}

export const VideoUploadPanel: React.FC<VideoUploadPanelProps> = ({ onVideoLoaded }) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [error, setError] = useState<UploadErrorState | null>(null);
  const [loadingStatus, setLoadingStatus] = useState<{
    fileName: string;
    fileSize: number;
    progress: number;
    stageLabel: string;
  } | null>(null);

  const readVideoMetadata = (
    objectUrl: string
  ): Promise<{ durationSeconds: number; width?: number; height?: number }> => {
    return new Promise((resolve, reject) => {
      const probe = document.createElement('video');
      probe.preload = 'metadata';
      probe.muted = true;
      probe.playsInline = true;

      const cleanup = () => {
        probe.removeAttribute('src');
        probe.load();
      };

      const timeoutId = window.setTimeout(() => {
        cleanup();
        reject(new Error('Timed out while reading video metadata.'));
      }, 7000);

      probe.onloadedmetadata = () => {
        window.clearTimeout(timeoutId);
        const duration = Number.isFinite(probe.duration) ? probe.duration : 0;
        const width = probe.videoWidth || undefined;
        const height = probe.videoHeight || undefined;
        cleanup();
        resolve({ durationSeconds: duration, width, height });
      };

      probe.onerror = () => {
        window.clearTimeout(timeoutId);
        cleanup();
        reject(
          new Error(
            'This file could not be decoded for browser playback. Try an H.264 MP4 or WebM video.'
          )
        );
      };

      probe.src = objectUrl;
    });
  };

  const processSelectedFile = async (file: File) => {
    setError(null);
    const validation = validateVideoFile(file);
    if (!validation.valid) {
      setError({
        title: validation.errorTitle || 'Invalid file',
        message: validation.errorMessage || 'Please pick a valid MP4, MOV, or WebM file.',
      });
      return;
    }

    const objectUrl = URL.createObjectURL(file);

    setLoadingStatus({
      fileName: file.name,
      fileSize: file.size,
      progress: 24,
      stageLabel: 'Validating local video container…',
    });

    try {
      // Smooth local ingestion progress feedback
      await new Promise((r) => setTimeout(r, 180));
      setLoadingStatus((prev) =>
        prev
          ? {
              ...prev,
              progress: 62,
              stageLabel: 'Reading video duration & frame dimensions…',
            }
          : null
      );

      const meta = await readVideoMetadata(objectUrl);

      setLoadingStatus((prev) =>
        prev
          ? {
              ...prev,
              progress: 100,
              stageLabel: 'Ready for preview',
            }
          : null
      );

      await new Promise((r) => setTimeout(r, 160));

      const asset: VideoAsset = {
        id: `upload-${Date.now()}`,
        objectUrl,
        fileName: file.name,
        fileSizeBytes: file.size,
        mimeType: file.type || `video/${validation.formatLabel?.toLowerCase() || 'mp4'}`,
        formatLabel: validation.formatLabel || 'VIDEO',
        durationSeconds: meta.durationSeconds,
        width: meta.width,
        height: meta.height,
        source: 'upload',
        createdAtIso: new Date().toISOString(),
      };

      setLoadingStatus(null);
      onVideoLoaded(asset);
    } catch (err) {
      URL.revokeObjectURL(objectUrl);
      setLoadingStatus(null);
      setError({
        title: 'Cannot decode video file',
        message:
          err instanceof Error
            ? err.message
            : 'Unable to play this video format in the current browser.',
      });
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (file) {
      void processSelectedFile(file);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);

    const file = e.dataTransfer.files?.[0];
    if (file) {
      void processSelectedFile(file);
    }
  };

  return (
    <div className="space-y-5">
      {/* Hidden Input */}
      <input
        ref={fileInputRef}
        type="file"
        accept="video/mp4,video/quicktime,video/webm,.mp4,.mov,.webm"
        onChange={handleFileChange}
        className="sr-only"
        aria-label="Upload handwriting video file"
      />

      {/* Error Banner */}
      {error && (
        <div
          role="alert"
          className="rounded-[12px] border border-[#f64932]/40 bg-[#f64932]/[0.06] p-4 flex items-start justify-between gap-3"
        >
          <div className="flex items-start gap-3">
            <AlertCircle className="w-5 h-5 text-[#e32d14] shrink-0 mt-0.5" />
            <div>
              <p className="text-[14px] font-semibold text-black">{error.title}</p>
              <p className="text-[14px] text-[#615d59] mt-0.5">{error.message}</p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setError(null)}
            aria-label="Dismiss error"
            className="p-1 rounded-[4px] text-black/50 hover:text-black hover:bg-black/[0.05] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* Dropzone or Progress Panel */}
      {loadingStatus ? (
        <div className="rounded-[12px] border border-black/[0.08] bg-[#f6f5f4] p-8 text-center">
          <div className="mx-auto w-12 h-12 rounded-full bg-[#e6f3fe] text-[#0075de] flex items-center justify-center mb-4">
            <Film className="w-5 h-5" />
          </div>
          <p className="text-[16px] font-semibold text-black truncate max-w-md mx-auto">
            {loadingStatus.fileName}
          </p>
          <p className="text-[14px] text-[#615d59] mt-1">
            {loadingStatus.stageLabel}
            {loadingStatus.fileSize > 0 ? ` · ${formatBytes(loadingStatus.fileSize)}` : ''}
          </p>

          <div className="mt-5 max-w-md mx-auto">
            <div className="flex justify-between text-[12px] text-[#757575] mb-1.5 tabular-nums">
              <span>Local ingestion</span>
              <span>{loadingStatus.progress}%</span>
            </div>
            <div className="h-2 w-full rounded-full bg-black/[0.08] overflow-hidden">
              <div
                className="h-full bg-[#0075de] rounded-full transition-all duration-200"
                style={{ width: `${loadingStatus.progress}%` }}
              />
            </div>
          </div>
        </div>
      ) : (
        <div
          role="button"
          tabIndex={0}
          onClick={() => fileInputRef.current?.click()}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              fileInputRef.current?.click();
            }
          }}
          onDragEnter={(e) => {
            e.preventDefault();
            e.stopPropagation();
            setIsDragging(true);
          }}
          onDragOver={(e) => {
            e.preventDefault();
            e.stopPropagation();
            setIsDragging(true);
          }}
          onDragLeave={(e) => {
            e.preventDefault();
            e.stopPropagation();
            setIsDragging(false);
          }}
          onDrop={handleDrop}
          className={`rounded-[12px] border-2 border-dashed p-8 sm:p-12 text-center cursor-pointer transition-colors ${
            isDragging
              ? 'border-[#0075de] bg-[#e6f3fe]'
              : 'border-black/[0.14] bg-[#f6f5f4]/60 hover:bg-[#f6f5f4] hover:border-black/[0.26]'
          }`}
        >
          <div
            className={`mx-auto w-14 h-14 rounded-full flex items-center justify-center mb-4 border ${
              isDragging
                ? 'bg-white border-[#0075de] text-[#0075de]'
                : 'bg-white border-black/[0.08] text-black'
            }`}
          >
            <Upload className="w-6 h-6" />
          </div>

          <h3 className="text-[20px] font-semibold tracking-[-0.015em] text-black">
            {isDragging ? 'Drop your video to load locally' : 'Drag and drop a handwriting video'}
          </h3>
          <p className="text-[14px] text-[#615d59] mt-2 max-w-md mx-auto leading-[1.5]">
            Choose a clip of a pen or pencil being used to write. The video is sent to the local
            analysis backend only when you start the analysis.
          </p>

          <div className="mt-5 flex flex-wrap items-center justify-center gap-3">
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                fileInputRef.current?.click();
              }}
              className="inline-flex items-center gap-2 rounded-[8px] bg-[#0075de] hover:bg-[#097fe8] text-white text-[14px] font-medium px-[16px] py-[8px] cursor-pointer"
            >
              Browse Video Files
            </button>
          </div>

          <div className="mt-5 flex flex-wrap items-center justify-center gap-2">
            {['MP4', 'MOV', 'WebM'].map((fmt) => (
              <span
                key={fmt}
                className="rounded-full bg-white border border-black/[0.08] px-3 py-0.5 text-[12px] font-medium text-[#615d59]"
              >
                {fmt}
              </span>
            ))}
            <span className="text-[12px] text-[#757575]">· Up to 500 MB</span>
          </div>
        </div>
      )}

    </div>
  );
};
