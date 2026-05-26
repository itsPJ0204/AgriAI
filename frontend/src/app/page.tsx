"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import { Leaf, Sparkles, Droplet, Activity, ArrowRight } from "lucide-react";
import { GlassCard } from "@/components/ui/GlassCard";
import { useMetadata } from "@/lib/api-hooks";
import { useModeStore } from "@/lib/store";
import { useState, useEffect, useRef, useCallback } from "react";

export default function Home() {
  const { data: metadata, isLoading, isError } = useMetadata();
  const { mode } = useModeStore();
  const [mounted, setMounted] = useState(false);

  // Video refs for seamless fade loop
  const videoRef = useRef<HTMLVideoElement>(null);
  const [videoOpacity, setVideoOpacity] = useState(0);

  useEffect(() => {
    setMounted(true);
  }, []);

  // Custom fade-in/fade-out loop logic
  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;

    let animFrameId: number;

    const monitorPlayback = () => {
      if (!video.duration || video.paused) {
        animFrameId = requestAnimationFrame(monitorPlayback);
        return;
      }

      const currentTime = video.currentTime;
      const duration = video.duration;
      const fadeInDuration = 0.5;
      const fadeOutDuration = 0.5;

      if (currentTime < fadeInDuration) {
        // Fade in over first 0.5s
        setVideoOpacity(currentTime / fadeInDuration);
      } else if (currentTime > duration - fadeOutDuration) {
        // Fade out over last 0.5s
        const remaining = duration - currentTime;
        setVideoOpacity(remaining / fadeOutDuration);
      } else {
        setVideoOpacity(1);
      }

      animFrameId = requestAnimationFrame(monitorPlayback);
    };

    const handleEnded = () => {
      setVideoOpacity(0);
      setTimeout(() => {
        if (video) {
          video.currentTime = 0;
          video.play().catch(() => {});
        }
      }, 100);
    };

    video.addEventListener("ended", handleEnded);
    animFrameId = requestAnimationFrame(monitorPlayback);

    // Start playback
    video.play().catch(() => {});

    return () => {
      cancelAnimationFrame(animFrameId);
      video.removeEventListener("ended", handleEnded);
    };
  }, []);

  const isResearcher = mounted && mode === "researcher";

  return (
    <div className="relative min-h-screen w-full overflow-hidden bg-white">
      {/* ── Video Background ── */}
      <div
        className="absolute z-0"
        style={{
          top: "300px",
          inset: "auto 0 0 0",
          position: "absolute",
        }}
      >
        <video
          ref={videoRef}
          src="https://d8j0ntlcm91z4.cloudfront.net/user_38xzZboKViGWJOttwIXH07lWA1P/hf_20260328_083109_283f3553-e28f-428b-a723-d639c617eb2b.mp4"
          muted
          playsInline
          preload="auto"
          className="h-full w-full object-cover"
          style={{
            opacity: videoOpacity,
            transition: "opacity 0.1s linear",
          }}
        />
        {/* Gradient overlays on video */}
        <div className="absolute inset-0 bg-gradient-to-b from-white via-transparent to-white" />
      </div>

      {/* ── Hero Section ── */}
      <section
        className="relative z-10 flex flex-col items-center justify-center text-center px-6 pb-40"
        style={{ paddingTop: "calc(8rem - 75px)" }}
      >
        {/* Headline */}
        <h1 className="animate-fade-rise font-display text-5xl sm:text-7xl md:text-8xl font-normal max-w-7xl" style={{ lineHeight: 0.95, letterSpacing: "-2.46px", color: "#000000" }}>
          {isResearcher ? (
            <>
              Beyond data, we reveal{" "}
              <em className="text-[#6F6F6F]">the patterns.</em>
            </>
          ) : (
            <>
              Beyond the soil, we grow{" "}
              <em className="text-[#6F6F6F]">the future.</em>
            </>
          )}
        </h1>

        {/* Description */}
        <p className="animate-fade-rise-delay text-base sm:text-lg max-w-2xl mt-8 leading-relaxed text-[#6F6F6F]">
          {isResearcher
            ? "Empowering researchers with hyperspectral 3D CNN architectures, 5-fold CV metrics, and interpretable crop health analytics for deep scientific work."
            : "AI-powered crop health, disease detection, and fertilizer intelligence. Built for farmers, agronomists, and field teams who need dependable analysis without complexity."}
        </p>

        {/* CTA */}
        <Link href={isResearcher ? "/research" : "/dashboard"}>
          <button className="animate-fade-rise-delay-2 rounded-full bg-[#000000] px-14 py-5 text-base font-medium text-white mt-12 transition-transform hover:scale-[1.03] active:scale-[0.98]">
            Begin Journey
          </button>
        </Link>
      </section>

      {/* ── Feature Cards Section ── */}
      <section className="relative z-10 mx-auto max-w-7xl px-6 pb-24">
        <div className="grid gap-6 lg:grid-cols-3">
          <motion.div
            initial={{ opacity: 1, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            transition={{ duration: 0.5 }}
          >
            <Link href="/analyze-field">
              <GlassCard className="group space-y-4 cursor-pointer transition-all hover:shadow-lg hover:-translate-y-1">
                <div className="flex items-center gap-3">
                  <div className="flex h-10 w-10 items-center justify-center rounded-full bg-black/5">
                    <Leaf className="h-5 w-5 text-[#000000]" />
                  </div>
                  <h3 className="font-display text-xl text-[#000000]">Field Analysis</h3>
                </div>
                <p className="text-sm leading-7 text-[#6F6F6F]">
                  Transform spectral inputs into crop health readings, NDVI assessments, and actionable field intelligence.
                </p>
                <div className="flex items-center gap-2 text-sm font-medium text-[#000000] group-hover:gap-3 transition-all">
                  Analyze now <ArrowRight className="h-4 w-4" />
                </div>
              </GlassCard>
            </Link>
          </motion.div>

          <motion.div
            initial={{ opacity: 1, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            transition={{ duration: 0.5, delay: 0.1 }}
          >
            <Link href="/detect-disease">
              <GlassCard className="group space-y-4 cursor-pointer transition-all hover:shadow-lg hover:-translate-y-1">
                <div className="flex items-center gap-3">
                  <div className="flex h-10 w-10 items-center justify-center rounded-full bg-black/5">
                    <Activity className="h-5 w-5 text-[#000000]" />
                  </div>
                  <h3 className="font-display text-xl text-[#000000]">Disease Detection</h3>
                </div>
                <p className="text-sm leading-7 text-[#6F6F6F]">
                  Upload a leaf photo and instantly identify disease, confidence scores, and pesticide recommendations.
                </p>
                <div className="flex items-center gap-2 text-sm font-medium text-[#000000] group-hover:gap-3 transition-all">
                  Detect now <ArrowRight className="h-4 w-4" />
                </div>
              </GlassCard>
            </Link>
          </motion.div>

          <motion.div
            initial={{ opacity: 1, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            transition={{ duration: 0.5, delay: 0.2 }}
          >
            <Link href="/recommend-fertilizer">
              <GlassCard className="group space-y-4 cursor-pointer transition-all hover:shadow-lg hover:-translate-y-1">
                <div className="flex items-center gap-3">
                  <div className="flex h-10 w-10 items-center justify-center rounded-full bg-black/5">
                    <Droplet className="h-5 w-5 text-[#000000]" />
                  </div>
                  <h3 className="font-display text-xl text-[#000000]">Fertilizer Planning</h3>
                </div>
                <p className="text-sm leading-7 text-[#6F6F6F]">
                  Get soil-driven NPK recommendations and application plans tailored to your crop and field conditions.
                </p>
                <div className="flex items-center gap-2 text-sm font-medium text-[#000000] group-hover:gap-3 transition-all">
                  Plan now <ArrowRight className="h-4 w-4" />
                </div>
              </GlassCard>
            </Link>
          </motion.div>
        </div>

        {/* Stats Row */}
        <motion.div
          initial={{ opacity: 1, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          transition={{ duration: 0.5, delay: 0.15 }}
          className="mt-12 grid gap-6 lg:grid-cols-3"
        >
          <GlassCard className="space-y-2">
            <p className="text-xs font-semibold uppercase tracking-[0.24em] text-[#6F6F6F]">Crop Types</p>
            <p className="font-display text-4xl text-[#000000]">
              {isLoading ? "..." : isError ? "—" : `${metadata?.cropTypes.length ?? 0}+`}
            </p>
            <p className="text-sm text-[#6F6F6F]">Supported crops with tailored analysis models.</p>
          </GlassCard>

          <GlassCard className="space-y-2">
            <p className="text-xs font-semibold uppercase tracking-[0.24em] text-[#6F6F6F]">Disease Models</p>
            <p className="font-display text-4xl text-[#000000]">
              {isLoading ? "..." : isError ? "—" : `${metadata?.supportedDiseases.length ?? 0}+`}
            </p>
            <p className="text-sm text-[#6F6F6F]">Detection workflows designed for field reliability.</p>
          </GlassCard>

          <GlassCard className="space-y-2">
            <p className="text-xs font-semibold uppercase tracking-[0.24em] text-[#6F6F6F]">Intelligence</p>
            <p className="font-display text-4xl text-[#000000]">Real-time</p>
            <p className="text-sm text-[#6F6F6F]">Live recommendations, mobile-ready, and responsive.</p>
          </GlassCard>
        </motion.div>
      </section>
    </div>
  );
}

