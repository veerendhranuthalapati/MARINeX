import { useEffect, type RefObject } from 'react';

/** Scale a nowrap wordmark so it fills its container within 2px. */
export function useFitWordmark(
  textRef: RefObject<HTMLElement | null>,
  containerRef: RefObject<HTMLElement | null>
) {
  useEffect(() => {
    const text = textRef.current;
    const container = containerRef.current;
    if (!text || !container) return;

    const fit = () => {
      const width = container.clientWidth;
      if (width <= 0) return;
      let lo = 12;
      let hi = Math.max(48, width);
      text.style.fontSize = `${hi}px`;
      for (let i = 0; i < 18; i += 1) {
        const mid = (lo + hi) / 2;
        text.style.fontSize = `${mid}px`;
        if (text.scrollWidth <= width) lo = mid;
        else hi = mid;
      }
      text.style.fontSize = `${lo}px`;
      if (text.scrollWidth > width) {
        text.style.fontSize = `${Math.max(12, lo - 0.5)}px`;
      }
    };

    fit();
    const observer = new ResizeObserver(() => fit());
    observer.observe(container);
    window.addEventListener('resize', fit);
    return () => {
      observer.disconnect();
      window.removeEventListener('resize', fit);
    };
  }, [textRef, containerRef]);
}
