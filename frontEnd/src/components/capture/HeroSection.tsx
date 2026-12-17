import React from 'react';
import { DecorativeMarksRow } from '../common/DecorativeMarks';

export const HeroSection: React.FC = () => {
  return (
    <section className="pt-8 pb-6 sm:pt-10 sm:pb-8 text-center">
      <DecorativeMarksRow className="mb-5" />

      <h1 className="mx-auto max-w-4xl text-[36px] sm:text-[48px] lg:text-[54px] font-semibold leading-[1.08] tracking-[-1.2px] sm:tracking-[-1.89px] text-black">
        Decode invisible{' '}
        <span className="inline-block rounded-full bg-[#f6d5b8] px-5 py-1 text-black align-baseline mx-0.5">
          handwriting
        </span>{' '}
        from pen motion.
      </h1>

      <p className="font-editorial mx-auto mt-4 max-w-2xl text-[18px] leading-[1.56] text-[#615d59]">
        Upload a handwriting video or capture live with your webcam to see how the tracked pen moves —
        speed, pauses and direction changes — and whether there is enough evidence to read text.
      </p>

      <div className="mt-4 flex flex-wrap items-center justify-center gap-2">
        <span className="inline-flex items-center gap-1.5 rounded-full bg-white border border-black/[0.08] px-3 py-1 text-[12px] font-medium text-[#615d59]">
          <span className="w-1.5 h-1.5 rounded-full bg-[#0075de]" />
          Local backend — videos are processed on your machine
        </span>
      </div>
    </section>
  );
};
