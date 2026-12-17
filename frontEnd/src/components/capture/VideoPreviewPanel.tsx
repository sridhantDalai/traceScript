import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  Camera,
  FileVideo,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Trash2,
} from 'lucide-react';
import type { PlaybackSpeed, VideoAsset } from '../../types/video';
import { formatBytes, formatDuration } from '../../utils/formatters';

interface VideoPreviewPanelProps {
  asset: VideoAsset;
  onUpdateDuration: (durationSeconds: number, width?: number, height?: number) => void;
  onRemove: () => void;
  onReplaceFile: () => void;
  onRetakeWebcam: () => void;
  onAnalyze: () => void;
}

const SPEED_OPTIONS: PlaybackSpeed[] = [0.5, 0.75, 1, 1.5, 2];

export const VideoPreviewPanel: React.FC<VideoPreviewPanelProps> = ({
  asset,
  onUpdateDuration,
  onRemove,
  onReplaceFile,
  onRetakeWebcam,
  onAnalyze,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [hasEnded, setHasEnded] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState<number>(asset.durationSeconds || 0);
  const [playbackSpeed, setPlaybackSpeed] = useState<PlaybackSpeed>(1);
  const [playbackError, setPlaybackError] = useState<string | null>(null);

  useEffect(() => {
    setIsPlaying(false);
    setHasEnded(false);
    setCurrentTime(0);
    setDuration(asset.durationSeconds || 0);
    setPlaybackSpeed(1);
    setPlaybackError(null);
  }, [asset.id, asset.durationSeconds]);

  const handleLoadedMetadata = () => {
    const vid = videoRef.current;
    if (!vid) return;
    // WebM recordings from MediaRecorder can report Infinity initially; preserve known recorded duration
    const measuredDuration =
      Number.isFinite(vid.duration) && vid.duration > 0
        ? vid.duration
        : asset.durationSeconds || 0;

    setDuration(measuredDuration);
    if (measuredDuration > 0) {
      onUpdateDuration(measuredDuration, vid.videoWidth || undefined, vid.videoHeight || undefined);
    }
  };

  const handleTimeUpdate = () => {
    const vid = videoRef.current;
    if (!vid) return;
    setCurrentTime(vid.currentTime);
    if (Number.isFinite(vid.duration) && vid.duration > 0 && vid.duration !== duration) {
      setDuration(vid.duration);
    }
  };

  const togglePlayPause = () => {
    const vid = videoRef.current;
    if (!vid || playbackError) return;

    if (vid.paused || vid.ended) {
      if (vid.ended) {
        vid.currentTime = 0;
        setHasEnded(false);
      }
      void vid.play().catch(() => {
        setPlaybackError('Playback could not start automatically. Try clicking Play again.');
      });
    } else {
      vid.pause();
    }
  };

  const handleReplay = () => {
    const vid = videoRef.current;
    if (!vid || playbackError) return;
    vid.currentTime = 0;
    setHasEnded(false);
    void vid.play().catch(() => {});
  };

  const handleScrub = (e: React.ChangeEvent<HTMLInputElement>) => {
    const vid = videoRef.current;
    const nextTime = Number(e.target.value);
    setCurrentTime(nextTime);
    setHasEnded(false);
    if (vid && Number.isFinite(nextTime)) {
      vid.currentTime = nextTime;
    }
  };

  const handleSpeedChange = (speed: PlaybackSpeed) => {
    setPlaybackSpeed(speed);
    if (videoRef.current) {
      videoRef.current.playbackRate = speed;
    }
  };

  const safeDuration = Math.max(duration, currentTime, 0.1);
  const scrubPercent = Math.min(100, Math.max(0, (currentTime / safeDuration) * 100));

  const sourceLabel =
    asset.source === 'webcam'
      ? 'Webcam Recording'
      : asset.source === 'sample'
        ? 'Sample Clip'
        : 'Uploaded Video';

  return (
    <div className="space-y-5">
      {/* Video Player Viewport */}
      <div className="relative rounded-[12px] overflow-hidden bg-[#02093a] aspect-video flex items-center justify-center">
        {playbackError ? (
          <div className="p-6 text-center text-white max-w-md">
            <AlertCircle className="w-8 h-8 text-[#f64932] mx-auto mb-3" />
            <p className="text-[16px] font-semibold">Playback format error</p>
            <p className="text-[14px] text-white/75 mt-1">{playbackError}</p>
          </div>
        ) : (
          <video
            ref={videoRef}
            src={asset.objectUrl}
            playsInline
            onClick={togglePlayPause}
            onLoadedMetadata={handleLoadedMetadata}
            onTimeUpdate={handleTimeUpdate}
            onPlay={() => {
              setIsPlaying(true);
              setHasEnded(false);
            }}
            onPause={() => setIsPlaying(false)}
            onEnded={() => {
              setIsPlaying(false);
              setHasEnded(true);
            }}
            onError={() =>
              setPlaybackError(
                'Browser failed to decode this video stream. Try replacing with an H.264 MP4 or WebM clip.'
              )
            }
            className="w-full h-full object-contain cursor-pointer"
          />
        )}

        {/* Source Badge */}
        <div className="absolute top-3 left-3 flex items-center gap-2 pointer-events-none">
          <span className="inline-flex items-center gap-1.5 rounded-full bg-white text-black px-3 py-1 text-[12px] font-medium">
            {asset.source === 'webcam' ? (
              <Camera className="w-3.5 h-3.5 text-[#0075de]" />
            ) : (
              <FileVideo className="w-3.5 h-3.5 text-[#0075de]" />
            )}
            <span>{sourceLabel}</span>
          </span>
        </div>

        {/* Replay Overlay when clip finishes */}
        {hasEnded && !playbackError && (
          <button
            type="button"
            onClick={handleReplay}
            className="absolute inset-0 bg-black/35 flex items-center justify-center cursor-pointer"
          >
            <span className="inline-flex items-center gap-2 rounded-full bg-white text-black px-4 py-2 text-[14px] font-medium">
              <RotateCcw className="w-4 h-4 text-[#0075de]" />
              <span>Replay Clip</span>
            </span>
          </button>
        )}
      </div>

      {/* Custom Playback Controls */}
      <div className="rounded-[12px] border border-black/[0.08] bg-[#f6f5f4] p-3.5 sm:p-4 space-y-3">
        {/* Timeline Scrubber */}
        <div className="flex items-center gap-3">
          <span className="text-[12px] font-medium text-black/75 tabular-nums w-11">
            {formatDuration(currentTime)}
          </span>
          <div className="relative flex-1 flex items-center h-5">
            <div className="absolute inset-x-0 h-1 rounded-full bg-black/[0.14] overflow-hidden pointer-events-none">
              <div
                className="h-full bg-[#0075de]"
                style={{ width: `${scrubPercent}%` }}
              />
            </div>
            <input
              type="range"
              aria-label="Video timeline scrubber"
              min={0}
              max={safeDuration}
              step={0.05}
              value={Math.min(currentTime, safeDuration)}
              onChange={handleScrub}
              disabled={Boolean(playbackError)}
              className="studio-scrubber relative z-10 w-full"
            />
          </div>
          <span className="text-[12px] font-medium text-[#757575] tabular-nums w-11 text-right">
            {formatDuration(duration)}
          </span>
        </div>

        {/* Transport & Speed Row */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={togglePlayPause}
              disabled={Boolean(playbackError)}
              className="inline-flex items-center gap-1.5 rounded-[8px] bg-white border border-black/[0.1] hover:border-black/30 text-black text-[13px] font-medium px-3 py-1.5 cursor-pointer disabled:opacity-40"
            >
              {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              <span>{isPlaying ? 'Pause' : 'Play'}</span>
            </button>

            <button
              type="button"
              onClick={handleReplay}
              disabled={Boolean(playbackError)}
              className="inline-flex items-center gap-1.5 rounded-[8px] bg-white border border-black/[0.1] hover:border-black/30 text-black text-[13px] font-medium px-3 py-1.5 cursor-pointer disabled:opacity-40"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>Replay</span>
            </button>
          </div>

          {/* Playback Speed Pills */}
          <div className="flex items-center gap-1" role="group" aria-label="Playback speed">
            <span className="text-[12px] text-[#757575] mr-1">Speed</span>
            {SPEED_OPTIONS.map((spd) => (
              <button
                key={spd}
                type="button"
                onClick={() => handleSpeedChange(spd)}
                className={`rounded-[4px] px-2 py-1 text-[12px] font-medium tabular-nums cursor-pointer ${
                  playbackSpeed === spd
                    ? 'bg-[#111111] text-white'
                    : 'bg-white border border-black/[0.08] text-black/75 hover:text-black'
                }`}
              >
                {spd}x
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Video Metadata Strip */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        <div className="rounded-[8px] border border-black/[0.08] bg-white px-3.5 py-2.5">
          <p className="text-[11px] uppercase tracking-[0.04em] text-[#757575] font-medium">File</p>
          <p className="text-[13px] font-semibold text-black truncate mt-0.5" title={asset.fileName}>
            {asset.fileName}
          </p>
        </div>
        <div className="rounded-[8px] border border-black/[0.08] bg-white px-3.5 py-2.5">
          <p className="text-[11px] uppercase tracking-[0.04em] text-[#757575] font-medium">
            Duration
          </p>
          <p className="text-[13px] font-semibold text-black tabular-nums mt-0.5">
            {duration > 0 ? formatDuration(duration) : 'Measuring…'}
          </p>
        </div>
        <div className="rounded-[8px] border border-black/[0.08] bg-white px-3.5 py-2.5">
          <p className="text-[11px] uppercase tracking-[0.04em] text-[#757575] font-medium">Size</p>
          <p className="text-[13px] font-semibold text-black tabular-nums mt-0.5">
            {formatBytes(asset.fileSizeBytes)}
          </p>
        </div>
        <div className="rounded-[8px] border border-black/[0.08] bg-white px-3.5 py-2.5">
          <p className="text-[11px] uppercase tracking-[0.04em] text-[#757575] font-medium">
            Format
          </p>
          <p className="text-[13px] font-semibold text-black tabular-nums mt-0.5">
            {asset.formatLabel}
            {asset.width && asset.height ? ` · ${asset.width}×${asset.height}` : ''}
          </p>
        </div>
      </div>

      {/* Footer Actions Row */}
      <div className="pt-2 border-t border-black/[0.06] flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          {asset.source === 'webcam' ? (
            <button
              type="button"
              onClick={onRetakeWebcam}
              className="inline-flex items-center gap-1.5 rounded-[8px] bg-[#e6f3fe] hover:bg-[#d5eafd] text-[#0075de] text-[14px] font-medium px-[14px] py-[7px] cursor-pointer"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              <span>Retake Recording</span>
            </button>
          ) : (
            <button
              type="button"
              onClick={onReplaceFile}
              className="inline-flex items-center gap-1.5 rounded-[8px] bg-[#e6f3fe] hover:bg-[#d5eafd] text-[#0075de] text-[14px] font-medium px-[14px] py-[7px] cursor-pointer"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              <span>Replace Video</span>
            </button>
          )}

          <button
            type="button"
            onClick={onRemove}
            className="inline-flex items-center gap-1.5 rounded-[8px] px-3 py-[7px] text-[14px] font-medium text-black/80 hover:bg-black/[0.05] cursor-pointer"
          >
            <Trash2 className="w-3.5 h-3.5" />
            <span>Remove</span>
          </button>
        </div>

        <div className="flex flex-col sm:items-end gap-1">
          <button
            type="button"
            disabled={Boolean(playbackError)}
            onClick={onAnalyze}
            className="inline-flex items-center justify-center gap-2 rounded-[8px] bg-[#0075de] hover:bg-[#097fe8] text-white text-[14px] font-medium px-5 py-2.5 cursor-pointer disabled:opacity-45"
          >
            <Sparkles className="w-4 h-4" />
            <span>Analyze Video</span>
          </button>
          <span className="text-[11px] text-[#757575]">
            Sends the clip to the local backend for pen tracking
          </span>
        </div>
      </div>
    </div>
  );
};
