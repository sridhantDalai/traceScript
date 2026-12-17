import React from 'react';

interface DecorativeMarksProps {
  className?: string;
}

/**
 * Notion-style illustrated character/pen marks (40-48px white circles with 2px
 * accent borders rotating #097fe8, #f64932, #ffb110, #62aef0) + subtle squiggles.
 * Purely visual punctuation per DESIGN.md.
 */
export const DecorativeMarksRow: React.FC<DecorativeMarksProps> = ({ className = '' }) => {
  return (
    <div
      aria-hidden="true"
      className={`flex items-center justify-center gap-3 sm:gap-4 select-none ${className}`}
    >
      {/* Squiggle left */}
      <svg
        width="28"
        height="20"
        viewBox="0 0 28 20"
        fill="none"
        className="hidden sm:block text-black/25"
      >
        <path
          d="M2 14C6 4 10 4 14 12C18 20 22 10 26 6"
          stroke="currentColor"
          strokeWidth="1.8"
          strokeLinecap="round"
        />
      </svg>

      {/* Mark 1: Pen Nib Observer (#097fe8) */}
      <div
        className="w-11 h-11 rounded-full bg-white border-2 border-[#097fe8] flex items-center justify-center animate-mark-float"
        style={{ animationDelay: '0s' }}
      >
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none">
          <path
            d="M12 3L17 13L12 20L7 13L12 3Z"
            fill="#e6f3fe"
            stroke="#111111"
            strokeWidth="1.6"
            strokeLinejoin="round"
          />
          <circle cx="12" cy="12" r="1.8" fill="#097fe8" />
          <path d="M12 3V10" stroke="#111111" strokeWidth="1.4" />
        </svg>
      </div>

      {/* Mark 2: Friendly Notebook Character (#ffb110) */}
      <div
        className="w-11 h-11 rounded-full bg-white border-2 border-[#ffb110] flex items-center justify-center animate-mark-float"
        style={{ animationDelay: '0.7s' }}
      >
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none">
          <circle cx="9" cy="10" r="1.6" fill="#111111" />
          <circle cx="15" cy="10" r="1.6" fill="#111111" />
          <path
            d="M8.5 14.5C9.6 16 14.4 16 15.5 14.5"
            stroke="#111111"
            strokeWidth="1.7"
            strokeLinecap="round"
          />
          <path d="M18 5L20 3" stroke="#ffb110" strokeWidth="1.8" strokeLinecap="round" />
        </svg>
      </div>

      {/* Mark 3: Motion Trajectory Wave (#f64932) */}
      <div
        className="w-11 h-11 rounded-full bg-white border-2 border-[#f64932] flex items-center justify-center animate-mark-float"
        style={{ animationDelay: '1.3s' }}
      >
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none">
          <path
            d="M4 15C7 8 10 17 13 10C15.5 5 18 14 20 11"
            stroke="#111111"
            strokeWidth="1.7"
            strokeLinecap="round"
          />
          <circle cx="20" cy="11" r="2.2" fill="#f64932" />
        </svg>
      </div>

      {/* Mark 4: Frame Lens Character (#62aef0) */}
      <div
        className="w-11 h-11 rounded-full bg-white border-2 border-[#62aef0] flex items-center justify-center animate-mark-float"
        style={{ animationDelay: '2.0s' }}
      >
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none">
          <rect
            x="5.5"
            y="6.5"
            width="13"
            height="11"
            rx="2.5"
            stroke="#111111"
            strokeWidth="1.6"
          />
          <circle cx="10" cy="12" r="1.4" fill="#111111" />
          <circle cx="14" cy="12" r="1.4" fill="#111111" />
          <path d="M12 4V6.5" stroke="#62aef0" strokeWidth="1.6" strokeLinecap="round" />
        </svg>
      </div>

      {/* Sparkle right */}
      <svg
        width="22"
        height="22"
        viewBox="0 0 24 24"
        fill="none"
        className="hidden sm:block text-black/25"
      >
        <path
          d="M12 3L13.8 9.2L20 11L13.8 12.8L12 19L10.2 12.8L4 11L10.2 9.2L12 3Z"
          stroke="currentColor"
          strokeWidth="1.5"
          strokeLinejoin="round"
        />
      </svg>
    </div>
  );
};
