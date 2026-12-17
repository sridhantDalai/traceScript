import React from 'react';
import { Check, Sparkles } from 'lucide-react';
import type { AppWorkflowStep } from '../../types/video';

interface TopNavProps {
  currentStep: AppWorkflowStep;
  hasVideo: boolean;
  hasResults: boolean;
  onNavigate: (step: AppWorkflowStep) => void;
  onStartAnalysis: () => void;
  onResetAll: () => void;
}

const NAV_ITEMS: Array<{ id: AppWorkflowStep; label: string; stepNum: string }> = [
  { id: 'capture', label: 'Capture & Preview', stepNum: '1' },
  { id: 'analysis', label: 'Analysis', stepNum: '2' },
  { id: 'results', label: 'Results', stepNum: '3' },
  { id: 'analytics', label: 'Motion Analytics', stepNum: '4' },
];

export const TopNav: React.FC<TopNavProps> = ({
  currentStep,
  hasVideo,
  hasResults,
  onNavigate,
  onStartAnalysis,
  onResetAll,
}) => {
  const isItemAccessible = (id: AppWorkflowStep): boolean => {
    if (id === 'capture') return true;
    if (id === 'analysis') return hasVideo;
    if (id === 'results' || id === 'analytics') return hasResults;
    return false;
  };

  const isItemCompleted = (id: AppWorkflowStep): boolean => {
    if (id === 'capture') return hasVideo && currentStep !== 'capture';
    if (id === 'analysis') return hasResults && currentStep !== 'analysis';
    if (id === 'results') return hasResults && currentStep === 'analytics';
    return false;
  };

  return (
    <header className="sticky top-0 z-40 bg-[#f6f5f4] border-b border-black/[0.08] nav-elevation">
      <div className="max-w-[1440px] mx-auto px-4 sm:px-8 h-16 flex items-center justify-between gap-4">
        {/* Brand */}
        <button
          type="button"
          onClick={() => onNavigate('capture')}
          className="flex items-center gap-2.5 text-left rounded-[8px] px-1.5 py-1 hover:bg-black/[0.04] cursor-pointer"
        >
          <span className="w-8 h-8 rounded-[8px] bg-[#111111] text-white flex items-center justify-center shrink-0">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
              <path
                d="M4 17C7 10 10.5 17 13.5 11C16 6 18.5 13 20 8"
                stroke="#ffb110"
                strokeWidth="2.1"
                strokeLinecap="round"
              />
              <circle cx="20" cy="8" r="2" fill="#097fe8" />
            </svg>
          </span>
          <span className="flex items-center gap-2">
            <span className="text-[16px] font-bold tracking-[-0.02em] text-black">
              TraceScript
            </span>
            <span className="hidden lg:inline-flex items-center rounded-full bg-[#e6f3fe] text-[#0075de] px-2.5 py-0.5 text-[11px] font-medium">
              Local Backend
            </span>
          </span>
        </button>

        {/* Center Nav Workflow Links (Muted Nav Link per DESIGN.md) */}
        <nav
          aria-label="Workflow stages"
          className="hidden lg:flex items-center gap-1"
        >
          {NAV_ITEMS.map((item) => {
            const accessible = isItemAccessible(item.id);
            const active = currentStep === item.id;
            const completed = isItemCompleted(item.id);

            return (
              <button
                key={item.id}
                type="button"
                disabled={!accessible}
                onClick={() => accessible && onNavigate(item.id)}
                className={`flex items-center gap-2 whitespace-nowrap rounded-[8px] px-3 py-2 text-[14px] font-medium cursor-pointer disabled:cursor-not-allowed ${
                  active
                    ? 'bg-white text-black border border-black/[0.08]'
                    : accessible
                      ? 'text-black/55 hover:text-black hover:bg-black/[0.04]'
                      : 'text-black/30'
                }`}
              >
                <span
                  className={`w-5 h-5 rounded-full text-[11px] font-semibold flex items-center justify-center tabular-nums ${
                    active
                      ? 'bg-[#0075de] text-white'
                      : completed
                        ? 'bg-[#111111] text-white'
                        : 'bg-black/[0.07] text-black/60'
                  }`}
                >
                  {completed ? <Check className="w-3 h-3" /> : item.stepNum}
                </span>
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Right Primary Contextual Action */}
        <div className="flex items-center gap-2 shrink-0">
          {hasVideo && currentStep === 'capture' && (
            <button
              type="button"
              onClick={onStartAnalysis}
              className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-[8px] bg-[#0075de] hover:bg-[#097fe8] text-white text-[14px] font-medium px-[15px] py-[7px] cursor-pointer"
            >
              <Sparkles className="w-3.5 h-3.5" />
              <span>Analyze Video</span>
            </button>
          )}

          {(currentStep === 'results' || currentStep === 'analytics') && (
            <button
              type="button"
              onClick={onResetAll}
              className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-[8px] bg-[#0075de] hover:bg-[#097fe8] text-white text-[14px] font-medium px-[15px] py-[7px] cursor-pointer"
            >
              <span>New Video</span>
            </button>
          )}

          {currentStep === 'analysis' && (
            <span className="inline-flex items-center gap-2 whitespace-nowrap rounded-full bg-[#ffb110] text-black px-3 py-1 text-[12px] font-medium">
              <span className="w-2 h-2 rounded-full bg-black animate-pulse-dot" />
              Analysing Video
            </span>
          )}

          {!hasVideo && currentStep === 'capture' && (
            <span className="hidden sm:inline-flex items-center whitespace-nowrap rounded-full bg-black/[0.05] text-black/60 px-3 py-1 text-[12px] font-medium">
              Local Browser Preview
            </span>
          )}
        </div>
      </div>

      {/* Tablet & Mobile Compact Workflow Strip */}
      <div className="lg:hidden border-t border-black/[0.06] bg-[#f6f5f4] px-3 py-2 flex items-center gap-1 overflow-x-auto">
        {NAV_ITEMS.map((item) => {
          const accessible = isItemAccessible(item.id);
          const active = currentStep === item.id;
          return (
            <button
              key={item.id}
              type="button"
              disabled={!accessible}
              onClick={() => accessible && onNavigate(item.id)}
              className={`shrink-0 rounded-[8px] px-2.5 py-1.5 text-[12px] font-medium cursor-pointer disabled:cursor-not-allowed ${
                active
                  ? 'bg-white text-black border border-black/[0.08]'
                  : accessible
                    ? 'text-black/60 hover:text-black'
                    : 'text-black/30'
              }`}
            >
              {item.stepNum}. {item.label}
            </button>
          );
        })}
      </div>
    </header>
  );
};
