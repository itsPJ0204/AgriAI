"use client";

import { usePathname } from "next/navigation";
import { useEffect, useState, useRef } from "react";

/**
 * PageTransition — shows a dot-grid overlay during route changes.
 *
 * IMPORTANT: Children are rendered directly without any wrapping div
 * so framer-motion animations on child pages are never blocked.
 */
export function PageTransition({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [isTransitioning, setIsTransitioning] = useState(false);
  const prevPath = useRef(pathname);

  useEffect(() => {
    if (prevPath.current === pathname) return;
    prevPath.current = pathname;

    setIsTransitioning(true);

    const timer = setTimeout(() => {
      setIsTransitioning(false);
    }, 500);

    return () => clearTimeout(timer);
  }, [pathname]);

  return (
    <>
      {isTransitioning && (
        <div className="page-transition-overlay" aria-hidden="true">
          <div className="dot-grid">
            {Array.from({ length: 5 }).map((_, row) => (
              <div
                key={row}
                className="dot-row"
                style={{ animationDelay: `${row * 100}ms` }}
              >
                {Array.from({ length: 5 }).map((_, col) => (
                  <span
                    key={col}
                    className="dot"
                    style={{ animationDelay: `${(row * 5 + col) * 60}ms` }}
                  />
                ))}
              </div>
            ))}
          </div>
        </div>
      )}
      {children}
    </>
  );
}
