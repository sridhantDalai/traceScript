import { useCallback, useEffect, useRef, useState } from 'react';
import { Camera, Upload } from 'lucide-react';
import { AnalysisProgressView } from './components/analysis/AnalysisProgressView';
import { MotionAnalyticsView } from './components/analytics/MotionAnalyticsView';
import { HeroSection } from './components/capture/HeroSection';
import { VideoPreviewPanel } from './components/capture/VideoPreviewPanel';
import { VideoUploadPanel } from './components/capture/VideoUploadPanel';
import { WebcamRecorderPanel } from './components/capture/WebcamRecorderPanel';
import { TopNav } from './components/layout/TopNav';
import { AnalysisResultsView } from './components/results/AnalysisResultsView';
import type { AnalysisJob } from './types/analysis';
import type { AppWorkflowStep, CaptureMode, VideoAsset } from './types/video';

export function App() {
  const [step, setStep] = useState<AppWorkflowStep>('capture');
  const [captureMode, setCaptureMode] = useState<CaptureMode>('upload');
  const [videoAsset, setVideoAsset] = useState<VideoAsset | null>(null);
  const [job, setJob] = useState<AnalysisJob | null>(null);
  const analysisCompleted = job?.status === 'completed' && job.result != null;

  const activeUrlRef = useRef<string | null>(null);

  // Ensure every created ObjectURL is cleanly revoked on replacement or unmount
  const revokeActiveUrl = useCallback(() => {
    if (activeUrlRef.current) {
      URL.revokeObjectURL(activeUrlRef.current);
      activeUrlRef.current = null;
    }
  }, []);

  useEffect(() => {
    return () => {
      revokeActiveUrl();
    };
  }, [revokeActiveUrl]);

  const handleVideoLoaded = useCallback(
    (nextAsset: VideoAsset) => {
      revokeActiveUrl();
      activeUrlRef.current = nextAsset.objectUrl;
      setVideoAsset(nextAsset);
      setJob(null);
      setStep('capture');
    },
    [revokeActiveUrl]
  );

  const handleRemoveVideo = useCallback(() => {
    revokeActiveUrl();
    setVideoAsset(null);
    setJob(null);
    setStep('capture');
  }, [revokeActiveUrl]);

  const handleReplaceFile = useCallback(() => {
    revokeActiveUrl();
    setVideoAsset(null);
    setJob(null);
    setCaptureMode('upload');
    setStep('capture');
  }, [revokeActiveUrl]);

  const handleRetakeWebcam = useCallback(() => {
    revokeActiveUrl();
    setVideoAsset(null);
    setJob(null);
    setCaptureMode('webcam');
    setStep('capture');
  }, [revokeActiveUrl]);

  const handleUpdateVideoMeta = useCallback(
    (durationSeconds: number, width?: number, height?: number) => {
      setVideoAsset((prev) => {
        if (!prev) return prev;
        if (
          Math.abs(prev.durationSeconds - durationSeconds) < 0.05 &&
          prev.width === width &&
          prev.height === height
        ) {
          return prev;
        }
        return {
          ...prev,
          durationSeconds,
          width: width || prev.width,
          height: height || prev.height,
        };
      });
    },
    []
  );

  const handleStartAnalysis = useCallback(() => {
    if (!videoAsset) return;
    setJob(null);
    setStep('analysis');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }, [videoAsset]);

  const handleAnalysisComplete = useCallback((finished: AnalysisJob) => {
    setJob(finished);
    setStep('results');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }, []);

  const handleNavigate = useCallback(
    (target: AppWorkflowStep) => {
      if (target === 'analysis' && !videoAsset) return;
      if ((target === 'results' || target === 'analytics') && !analysisCompleted) return;
      setStep(target);
      window.scrollTo({ top: 0, behavior: 'smooth' });
    },
    [videoAsset, analysisCompleted]
  );

  return (
    <div className="min-h-screen flex flex-col bg-[#f6f5f4] text-black">
      <TopNav
        currentStep={step}
        hasVideo={Boolean(videoAsset)}
        hasResults={analysisCompleted}
        onNavigate={handleNavigate}
        onStartAnalysis={handleStartAnalysis}
        onResetAll={handleRemoveVideo}
      />

      <main className="flex-1 w-full max-w-[1440px] mx-auto px-4 sm:px-8 pb-16">
        {step === 'capture' && (
          <div className="max-w-4xl mx-auto">
            <HeroSection />

            {/* Main Capture / Preview Studio Card (Single primary elevated stage per DESIGN.md) */}
            <div className="paper-card studio-mockup-elevation p-5 sm:p-7 space-y-6">
              {!videoAsset ? (
                <>
                  {/* Mode Switcher Tabs */}
                  <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 pb-4 border-b border-black/[0.08]">
                    <div>
                      <h2 className="text-[20px] font-semibold tracking-[-0.015em] text-black">
                        {captureMode === 'upload'
                          ? 'Upload Handwriting Video'
                          : 'Live Webcam Recording'}
                      </h2>
                      <p className="text-[13px] text-[#615d59] mt-0.5">
                        {captureMode === 'upload'
                          ? 'Select an MP4, MOV, or WebM clip stored on your device.'
                          : 'Record live pen movement on paper directly from your camera.'}
                      </p>
                    </div>

                    <div
                      role="tablist"
                      aria-label="Video input method"
                      className="inline-flex rounded-[8px] bg-[#f6f5f4] p-1 border border-black/[0.06] self-start sm:self-auto"
                    >
                      <button
                        type="button"
                        role="tab"
                        aria-selected={captureMode === 'upload'}
                        onClick={() => setCaptureMode('upload')}
                        className={`inline-flex items-center gap-1.5 rounded-[6px] px-3.5 py-1.5 text-[13px] font-medium cursor-pointer ${
                          captureMode === 'upload'
                            ? 'bg-white text-black border border-black/[0.08]'
                            : 'text-black/60 hover:text-black'
                        }`}
                      >
                        <Upload className="w-3.5 h-3.5" />
                        <span>Upload Video</span>
                      </button>
                      <button
                        type="button"
                        role="tab"
                        aria-selected={captureMode === 'webcam'}
                        onClick={() => setCaptureMode('webcam')}
                        className={`inline-flex items-center gap-1.5 rounded-[6px] px-3.5 py-1.5 text-[13px] font-medium cursor-pointer ${
                          captureMode === 'webcam'
                            ? 'bg-white text-black border border-black/[0.08]'
                            : 'text-black/60 hover:text-black'
                        }`}
                      >
                        <Camera className="w-3.5 h-3.5" />
                        <span>Use Webcam</span>
                      </button>
                    </div>
                  </div>

                  {captureMode === 'upload' ? (
                    <VideoUploadPanel onVideoLoaded={handleVideoLoaded} />
                  ) : (
                    <WebcamRecorderPanel
                      onRecordingComplete={handleVideoLoaded}
                      onSwitchToUpload={() => setCaptureMode('upload')}
                    />
                  )}
                </>
              ) : (
                <div className="space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-black/[0.08]">
                    <div>
                      <h2 className="text-[20px] font-semibold tracking-[-0.015em] text-black">
                        Video Preview & Controls
                      </h2>
                      <p className="text-[13px] text-[#615d59]">
                        Review playback before sending the clip to the local analysis backend.
                      </p>
                    </div>
                  </div>

                  <VideoPreviewPanel
                    asset={videoAsset}
                    onUpdateDuration={handleUpdateVideoMeta}
                    onRemove={handleRemoveVideo}
                    onReplaceFile={handleReplaceFile}
                    onRetakeWebcam={handleRetakeWebcam}
                    onAnalyze={handleStartAnalysis}
                  />
                </div>
              )}
            </div>
          </div>
        )}

        {step === 'analysis' && videoAsset && (
          <div className="pt-8">
            <AnalysisProgressView
              video={videoAsset}
              onComplete={handleAnalysisComplete}
              onBackToPreview={() => setStep('capture')}
            />
          </div>
        )}

        {step === 'results' && videoAsset && job && analysisCompleted && (
          <div className="pt-8">
            <AnalysisResultsView
              video={videoAsset}
              job={job}
              onExploreAnalytics={() => setStep('analytics')}
              onAnalyzeAnother={handleRemoveVideo}
            />
          </div>
        )}

        {step === 'analytics' && job && analysisCompleted && (
          <div className="pt-8">
            <MotionAnalyticsView
              job={job}
              onBackToResults={() => setStep('results')}
              onAnalyzeAnother={handleRemoveVideo}
            />
          </div>
        )}
      </main>

      <footer className="border-t border-black/[0.08] py-5 px-4 sm:px-8 text-center">
        <p className="text-[12px] text-[#757575]">
          TraceScript · Videos are analysed by the local backend (pen tracking from motion only; the
          visible writing is never read). Text is shown only when the recogniser has sufficient evidence.
        </p>
      </footer>
    </div>
  );
}

export default App;
