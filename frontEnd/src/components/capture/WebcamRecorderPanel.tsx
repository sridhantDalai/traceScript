import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Camera, Pause, Play, RefreshCw, Square, Upload, VideoOff } from 'lucide-react';
import type { CameraErrorInfo, RecordingLifecycle, VideoAsset } from '../../types/video';
import { formatDuration } from '../../utils/formatters';

interface WebcamRecorderPanelProps {
  onRecordingComplete: (asset: VideoAsset) => void;
  onSwitchToUpload: () => void;
}

function mapCameraError(err: unknown): CameraErrorInfo {
  if (err instanceof DOMException) {
    if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
      return {
        code: 'permission-denied',
        title: 'Camera permission denied',
        message:
          'Allow camera access in your browser site settings, then click Retry Camera below — or upload an existing video instead.',
      };
    }
    if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
      return {
        code: 'not-found',
        title: 'No camera hardware detected',
        message:
          'We could not find an active webcam on this device. Connect a camera or switch to Video Upload.',
      };
    }
    if (err.name === 'NotReadableError' || err.name === 'TrackStartError') {
      return {
        code: 'in-use',
        title: 'Camera is busy in another app',
        message:
          'Another application may currently hold exclusive access to your webcam. Close it and try again.',
      };
    }
  }

  return {
    code: 'unknown',
    title: 'Unable to initialize camera',
    message:
      err instanceof Error
        ? err.message
        : 'An unexpected browser media error occurred while opening your camera.',
  };
}

export const WebcamRecorderPanel: React.FC<WebcamRecorderPanelProps> = ({
  onRecordingComplete,
  onSwitchToUpload,
}) => {
  const liveVideoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<BlobPart[]>([]);
  const timerIntervalRef = useRef<number | null>(null);
  const activeSegmentStartRef = useRef<number>(0);
  const accumulatedMsRef = useRef<number>(0);

  const [lifecycle, setLifecycle] = useState<RecordingLifecycle>('idle');
  const [errorInfo, setErrorInfo] = useState<CameraErrorInfo | null>(null);
  const [elapsedMs, setElapsedMs] = useState<number>(0);
  const [canPause, setCanPause] = useState<boolean>(true);
  const [cameras, setCameras] = useState<MediaDeviceInfo[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>('');

  const stopTimer = useCallback(() => {
    if (timerIntervalRef.current !== null) {
      window.clearInterval(timerIntervalRef.current);
      timerIntervalRef.current = null;
    }
  }, []);

  const stopStream = useCallback(() => {
    stopTimer();
    if (recorderRef.current && recorderRef.current.state !== 'inactive') {
      try {
        recorderRef.current.stop();
      } catch {
        // ignore if already stopped
      }
    }
    recorderRef.current = null;
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (liveVideoRef.current) {
      liveVideoRef.current.srcObject = null;
    }
  }, [stopTimer]);

  // Cleanup camera stream and timers cleanly on unmount
  useEffect(() => {
    return () => {
      stopStream();
    };
  }, [stopStream]);

  // Attach MediaStream whenever liveVideoRef mounts or updates
  useEffect(() => {
    if (
      liveVideoRef.current &&
      streamRef.current &&
      (lifecycle === 'ready' || lifecycle === 'recording' || lifecycle === 'paused')
    ) {
      if (liveVideoRef.current.srcObject !== streamRef.current) {
        liveVideoRef.current.srcObject = streamRef.current;
      }
    }
  }, [lifecycle]);

  const requestCamera = async (deviceId?: string) => {
    if (
      typeof navigator === 'undefined' ||
      !navigator.mediaDevices ||
      !navigator.mediaDevices.getUserMedia ||
      typeof MediaRecorder === 'undefined'
    ) {
      setLifecycle('unsupported');
      setErrorInfo({
        code: 'unsupported',
        title: 'Live webcam recording is unsupported here',
        message:
          'Your browser or context does not expose getUserMedia / MediaRecorder APIs (requires HTTPS or localhost in modern browsers). You can still upload MP4, MOV, or WebM videos.',
      });
      return;
    }

    stopStream();
    setErrorInfo(null);
    setLifecycle('requesting');

    try {
      const videoConstraints: MediaTrackConstraints = deviceId
        ? { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
        : { width: { ideal: 1280 }, height: { ideal: 720 } };

      const stream = await navigator.mediaDevices.getUserMedia({
        video: videoConstraints,
        audio: false,
      });

      streamRef.current = stream;

      try {
        const allDevices = await navigator.mediaDevices.enumerateDevices();
        const videoInputs = allDevices.filter((d) => d.kind === 'videoinput');
        setCameras(videoInputs);
        const activeTrackDeviceId = stream.getVideoTracks()[0]?.getSettings().deviceId;
        if (activeTrackDeviceId) setSelectedDeviceId(activeTrackDeviceId);
      } catch {
        // Optional camera list enumeration
      }

      setLifecycle('ready');
    } catch (err) {
      setLifecycle('error');
      setErrorInfo(mapCameraError(err));
    }
  };

  const startTimer = () => {
    stopTimer();
    activeSegmentStartRef.current = performance.now();
    timerIntervalRef.current = window.setInterval(() => {
      const delta = performance.now() - activeSegmentStartRef.current;
      setElapsedMs(accumulatedMsRef.current + delta);
    }, 100);
  };

  const handleStartRecording = () => {
    const stream = streamRef.current;
    if (!stream) return;

    const mimeCandidates = [
      'video/webm;codecs=vp9',
      'video/webm;codecs=vp8',
      'video/webm',
      'video/mp4',
    ];
    const supportedMime = mimeCandidates.find((m) => MediaRecorder.isTypeSupported(m)) || '';

    chunksRef.current = [];
    accumulatedMsRef.current = 0;
    setElapsedMs(0);

    try {
      const recorder = supportedMime
        ? new MediaRecorder(stream, { mimeType: supportedMime })
        : new MediaRecorder(stream);

      setCanPause(typeof recorder.pause === 'function' && typeof recorder.resume === 'function');

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) {
          chunksRef.current.push(ev.data);
        }
      };

      recorder.onstop = () => {
        stopTimer();
        const finalDurationMs = Math.max(500, accumulatedMsRef.current);
        const finalMime = recorder.mimeType || supportedMime || 'video/webm';
        const blob = new Blob(chunksRef.current, { type: finalMime });
        const objectUrl = URL.createObjectURL(blob);

        const videoTrackSettings = stream.getVideoTracks()[0]?.getSettings();
        // Release camera stream cleanly once captured so hardware LED turns off
        stream.getTracks().forEach((t) => t.stop());
        streamRef.current = null;

        const nowLabel = new Date().toLocaleTimeString([], {
          hour: '2-digit',
          minute: '2-digit',
          second: '2-digit',
        });

        const asset: VideoAsset = {
          id: `webcam-${Date.now()}`,
          objectUrl,
          fileName: `webcam-capture-${nowLabel.replace(/[: ]/g, '-')}.webm`,
          fileSizeBytes: blob.size,
          mimeType: finalMime,
          formatLabel: finalMime.includes('mp4') ? 'MP4' : 'WEBM',
          durationSeconds: finalDurationMs / 1000,
          width: videoTrackSettings?.width,
          height: videoTrackSettings?.height,
          source: 'webcam',
          createdAtIso: new Date().toISOString(),
        };

        setLifecycle('idle');
        onRecordingComplete(asset);
      };

      recorder.onerror = () => {
        stopStream();
        setLifecycle('error');
        setErrorInfo({
          code: 'unknown',
          title: 'Recording interrupted',
          message: 'MediaRecorder encountered an error while capturing frames.',
        });
      };

      recorderRef.current = recorder;
      recorder.start(250);
      setLifecycle('recording');
      startTimer();
    } catch (err) {
      setLifecycle('error');
      setErrorInfo(mapCameraError(err));
    }
  };

  const handlePauseResume = () => {
    const recorder = recorderRef.current;
    if (!recorder) return;

    if (recorder.state === 'recording') {
      try {
        recorder.pause();
        accumulatedMsRef.current += performance.now() - activeSegmentStartRef.current;
        setElapsedMs(accumulatedMsRef.current);
        stopTimer();
        setLifecycle('paused');
      } catch {
        setCanPause(false);
      }
    } else if (recorder.state === 'paused') {
      try {
        recorder.resume();
        setLifecycle('recording');
        startTimer();
      } catch {
        setCanPause(false);
      }
    }
  };

  const handleStopRecording = () => {
    const recorder = recorderRef.current;
    if (!recorder) return;
    if (recorder.state === 'recording') {
      accumulatedMsRef.current += performance.now() - activeSegmentStartRef.current;
    }
    stopTimer();
    if (recorder.state !== 'inactive') {
      recorder.stop();
    }
  };

  const handleCancelCamera = () => {
    stopStream();
    setElapsedMs(0);
    setLifecycle('idle');
  };

  if (lifecycle === 'idle') {
    return (
      <div className="rounded-[12px] border border-black/[0.08] bg-[#f6f5f4]/70 p-8 sm:p-10 text-center">
        <div className="mx-auto w-14 h-14 rounded-full bg-white border border-black/[0.08] flex items-center justify-center mb-4 text-black">
          <Camera className="w-6 h-6" />
        </div>
        <h3 className="text-[20px] font-semibold tracking-[-0.015em] text-black">
          Record pen movement live
        </h3>
        <p className="text-[14px] text-[#615d59] mt-2 max-w-md mx-auto leading-[1.5]">
          Point your webcam toward paper and write with a pen or dry stylus. Capture stays strictly
          in local browser memory.
        </p>

        <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
          <button
            type="button"
            onClick={() => void requestCamera()}
            className="inline-flex items-center gap-2 rounded-[8px] bg-[#0075de] hover:bg-[#097fe8] text-white text-[14px] font-medium px-[16px] py-[8px] cursor-pointer"
          >
            <Camera className="w-4 h-4" />
            <span>Enable Camera Preview</span>
          </button>
        </div>

        <p className="text-[12px] text-[#757575] mt-4">
          Uses browser <code className="text-black/70">getUserMedia</code> &{' '}
          <code className="text-black/70">MediaRecorder</code> (video only, no microphone needed).
        </p>
      </div>
    );
  }

  if (lifecycle === 'requesting') {
    return (
      <div className="rounded-[12px] border border-black/[0.08] bg-[#f6f5f4] p-10 text-center">
        <div className="mx-auto w-12 h-12 rounded-full bg-[#e6f3fe] text-[#0075de] flex items-center justify-center mb-4">
          <Camera className="w-5 h-5 animate-pulse" />
        </div>
        <p className="text-[16px] font-semibold text-black">Requesting camera access…</p>
        <p className="text-[14px] text-[#615d59] mt-1">
          Confirm the browser permission prompt to start live preview.
        </p>
      </div>
    );
  }

  if (lifecycle === 'error' || lifecycle === 'unsupported') {
    return (
      <div className="rounded-[12px] border border-[#f64932]/35 bg-white p-8 text-center">
        <div className="mx-auto w-12 h-12 rounded-full bg-[#f64932]/10 text-[#e32d14] flex items-center justify-center mb-4">
          <VideoOff className="w-5 h-5" />
        </div>
        <h3 className="text-[18px] font-semibold text-black">
          {errorInfo?.title || 'Camera unavailable'}
        </h3>
        <p className="text-[14px] text-[#615d59] mt-2 max-w-md mx-auto leading-[1.5]">
          {errorInfo?.message}
        </p>
        <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
          {lifecycle !== 'unsupported' && (
            <button
              type="button"
              onClick={() => void requestCamera(selectedDeviceId || undefined)}
              className="inline-flex items-center gap-2 rounded-[8px] bg-[#0075de] hover:bg-[#097fe8] text-white text-[14px] font-medium px-[15px] py-[7px] cursor-pointer"
            >
              <RefreshCw className="w-4 h-4" />
              <span>Retry Camera</span>
            </button>
          )}
          <button
            type="button"
            onClick={onSwitchToUpload}
            className="inline-flex items-center gap-2 rounded-[8px] bg-[#e6f3fe] hover:bg-[#d5eafd] text-[#0075de] text-[14px] font-medium px-[15px] py-[7px] cursor-pointer"
          >
            <Upload className="w-4 h-4" />
            <span>Upload Video Instead</span>
          </button>
        </div>
      </div>
    );
  }

  const isRecording = lifecycle === 'recording';
  const isPaused = lifecycle === 'paused';

  return (
    <div className="space-y-4">
      {/* Live Camera Viewport (Dark Island per DESIGN.md) */}
      <div className="relative rounded-[12px] overflow-hidden bg-[#02093a] aspect-video">
        <video
          ref={liveVideoRef}
          autoPlay
          muted
          playsInline
          className="w-full h-full object-cover"
        />

        {/* Subtle Paper Alignment Overlay */}
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-6 sm:inset-10 border border-dashed border-[#62aef0]/50 rounded-[8px]"
        >
          <span className="absolute top-2 left-3 text-[11px] font-medium text-[#62aef0] bg-[#02093a]/80 px-2 py-0.5 rounded-full">
            Align writing area inside guide
          </span>
        </div>

        {/* Top Status Badge */}
        <div className="absolute top-3 left-3 flex items-center gap-2">
          {isRecording && (
            <span className="inline-flex items-center gap-2 rounded-full bg-white text-black px-3 py-1 text-[12px] font-semibold tabular-nums">
              <span className="w-2 h-2 rounded-full bg-[#f64932] animate-pulse-dot" />
              REC · {formatDuration(elapsedMs / 1000)}
            </span>
          )}
          {isPaused && (
            <span className="inline-flex items-center gap-2 rounded-full bg-[#ffb110] text-black px-3 py-1 text-[12px] font-semibold tabular-nums">
              <span className="w-2 h-2 rounded-full bg-black" />
              PAUSED · {formatDuration(elapsedMs / 1000)}
            </span>
          )}
          {lifecycle === 'ready' && (
            <span className="inline-flex items-center gap-2 rounded-full bg-white text-black px-3 py-1 text-[12px] font-medium">
              <span className="w-2 h-2 rounded-full bg-[#097fe8]" />
              Camera Ready
            </span>
          )}
        </div>

        {/* Optional Camera Selector when idle/ready */}
        {lifecycle === 'ready' && cameras.length > 1 && (
          <div className="absolute top-3 right-3">
            <select
              aria-label="Select webcam device"
              value={selectedDeviceId}
              onChange={(e) => void requestCamera(e.target.value)}
              className="rounded-[8px] bg-white text-black text-[12px] font-medium px-2.5 py-1.5 border border-black/15 cursor-pointer"
            >
              {cameras.map((cam, idx) => (
                <option key={cam.deviceId} value={cam.deviceId}>
                  {cam.label || `Camera ${idx + 1}`}
                </option>
              ))}
            </select>
          </div>
        )}
      </div>

      {/* Controls Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          {lifecycle === 'ready' && (
            <button
              type="button"
              onClick={handleStartRecording}
              className="inline-flex items-center gap-2 rounded-[8px] bg-[#0075de] hover:bg-[#097fe8] text-white text-[14px] font-medium px-[16px] py-[8px] cursor-pointer"
            >
              <span className="w-2.5 h-2.5 rounded-full bg-white" />
              <span>Start Recording</span>
            </button>
          )}

          {(isRecording || isPaused) && (
            <>
              <button
                type="button"
                onClick={handleStopRecording}
                className="inline-flex items-center gap-2 rounded-[8px] bg-[#0075de] hover:bg-[#097fe8] text-white text-[14px] font-medium px-[16px] py-[8px] cursor-pointer"
              >
                <Square className="w-3.5 h-3.5 fill-current" />
                <span>Stop & Preview</span>
              </button>

              {canPause && (
                <button
                  type="button"
                  onClick={handlePauseResume}
                  className="inline-flex items-center gap-2 rounded-[8px] bg-[#e6f3fe] hover:bg-[#d5eafd] text-[#0075de] text-[14px] font-medium px-[15px] py-[8px] cursor-pointer"
                >
                  {isPaused ? (
                    <>
                      <Play className="w-3.5 h-3.5" />
                      <span>Resume</span>
                    </>
                  ) : (
                    <>
                      <Pause className="w-3.5 h-3.5" />
                      <span>Pause</span>
                    </>
                  )}
                </button>
              )}
            </>
          )}
        </div>

        <button
          type="button"
          onClick={handleCancelCamera}
          className="rounded-[8px] px-3 py-2 text-[14px] font-medium text-black/80 hover:bg-black/[0.05] cursor-pointer"
        >
          Turn Off Camera
        </button>
      </div>
    </div>
  );
};
