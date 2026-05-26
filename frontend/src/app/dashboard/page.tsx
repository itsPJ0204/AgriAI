"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import { BarChart3, Leaf, MapPin, Sparkles, ShieldCheck, Beaker } from "lucide-react";
import { GlassCard } from "@/components/ui/GlassCard";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { Button } from "@/components/ui/Button";
import { useMetadata } from "@/lib/api-hooks";
import { useStore } from "@/store/useStore";
import { useModeStore } from "@/lib/store";
import { useState, useEffect } from "react";

export default function DashboardPage() {
  const { data: metadata, isLoading, isError } = useMetadata();
  const recentScans = useStore((state) => state.recentScans);
  const latestScan = recentScans[0];
  
  const { mode } = useModeStore();
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);

  const isResearcher = mounted && mode === "researcher";

  return (
    <motion.div 
      initial={{ opacity: 1, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, staggerChildren: 0.1 }}
      className="mx-auto flex w-full max-w-7xl flex-col gap-8 px-6 py-8 xl:px-10"
    >
      <div className="grid gap-6 xl:grid-cols-[1.4fr_0.9fr]">
        <div className="space-y-6">
          <SectionHeader
            badge={isResearcher ? "Test Environment" : "Dashboard"}
            title={isResearcher ? "Model Testing & Pipeline Execution" : "Crop health and field intelligence in one place"}
            description={isResearcher ? "Execute inference tests, track session metrics, and validate the backend pipeline endpoints." : "See the latest field insights, soil signals, and recent scans curated for practical decisions."}
          />

          <motion.div 
            initial={{ opacity: 1, y: 15 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.4, delay: 0.1 }}
            className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3"
          >
            <GlassCard className="space-y-4">
              <div className="flex items-center justify-between gap-3">
                <div>
                  <p className="text-sm font-medium text-[#6F6F6F]">Crop health status</p>
                  <p className="mt-2 text-2xl font-semibold text-[#000000]">
                    {latestScan?.healthScore ? `${latestScan.healthScore}%` : "Pending"}
                  </p>
                </div>
                <div className="flex h-10 w-10 items-center justify-center rounded-full bg-black/5">
                  {isResearcher ? <Beaker className="h-5 w-5 text-[#000000]" /> : <Leaf className="h-5 w-5 text-[#000000]" />}
                </div>
              </div>
              <p className="text-sm leading-6 text-[#6F6F6F]">
                {latestScan?.summary ?? "Run a field analysis to get a live health score."}
              </p>
            </GlassCard>
            <GlassCard className="space-y-4">
              <div className="flex items-center justify-between gap-3">
                <div>
                  <p className="text-sm font-medium text-[#6F6F6F]">{isResearcher ? "Test state" : "Soil condition"}</p>
                  <p className="mt-2 text-2xl font-semibold text-[#000000]">{latestScan?.type === "Fertilizer Plan" ? "Evaluated" : "Ready"}</p>
                </div>
                <div className="flex h-10 w-10 items-center justify-center rounded-full bg-black/5">
                  <MapPin className="h-5 w-5 text-[#000000]" />
                </div>
              </div>
              <p className="text-sm leading-6 text-[#6F6F6F]">
                {latestScan?.type === "Fertilizer Plan"
                  ? "Latest fertilizer recommendation is available."
                  : (isResearcher ? "Test the fertilizer dosage calculator endpoint." : "Capture a fertilizer assessment for soil-driven planning.")}
              </p>
            </GlassCard>
            <GlassCard className="space-y-4">
              <div className="flex items-center justify-between gap-3">
                <div>
                  <p className="text-sm font-medium text-[#6F6F6F]">Session inferences</p>
                  <p className="mt-2 text-2xl font-semibold text-[#000000]">{recentScans.length}</p>
                </div>
                <div className="flex h-10 w-10 items-center justify-center rounded-full bg-black/5">
                  <Sparkles className="h-5 w-5 text-[#000000]" />
                </div>
              </div>
              <p className="text-sm leading-6 text-[#6F6F6F]">
                {recentScans.length ? "Track the latest test executions." : "You have not run an inference yet."}
              </p>
            </GlassCard>
          </motion.div>
        </div>

        <motion.div
          initial={{ opacity: 1, x: 20 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.4, delay: 0.2 }}
        >
          <GlassCard className="space-y-6 h-full">
            <div className="flex items-start justify-between gap-4">
              <div>
                <p className="text-xs font-semibold uppercase tracking-[0.24em] text-[#6F6F6F]">Quick actions</p>
                <h3 className="mt-3 font-display text-xl text-[#000000]">{isResearcher ? "Execute Test Pipeline" : "Move from insight to action"}</h3>
              </div>
              <div className="flex h-10 w-10 items-center justify-center rounded-full bg-black/5">
                <ShieldCheck className="h-5 w-5 text-[#000000]" />
              </div>
            </div>

            <div className="grid gap-4 sm:grid-cols-2">
              <Link href="/analyze-field">
                <Button variant="outline" className="w-full justify-start text-[#000000] border-black/10 hover:bg-black/5">
                  {isResearcher ? "Test Field CNN" : "Analyze field"}
                </Button>
              </Link>
              <Link href={isResearcher ? "/research" : "/detect-disease"}>
                <Button variant="outline" className="w-full justify-start text-[#000000] border-black/10 hover:bg-black/5">
                  {isResearcher ? "View Benchmarks" : "Scan leaf disease"}
                </Button>
              </Link>
              <Link href="/recommend-fertilizer">
                <Button variant="outline" className="w-full justify-start text-[#000000] border-black/10 hover:bg-black/5">
                  {isResearcher ? "Test Fertilizer Model" : "Get fertilizer plan"}
                </Button>
              </Link>
              <Link href="/results">
                <Button variant="secondary" className="w-full justify-start">
                  View results summary
                </Button>
              </Link>
            </div>

            <div className="rounded-2xl border border-black/[0.06] bg-[#fafafa] p-6">
              <p className="text-sm font-medium text-[#6F6F6F]">Platform readiness</p>
              <div className="mt-4 grid gap-3 text-sm text-[#000000]">
                <div className="flex items-center justify-between gap-4">
                  <span className="text-[#6F6F6F]">Crop types</span>
                  <strong>{isLoading ? "..." : isError ? "—" : metadata?.cropTypes.length}</strong>
                </div>
                <div className="flex items-center justify-between gap-4">
                  <span className="text-[#6F6F6F]">Fertilizer classes</span>
                  <strong>{isLoading ? "..." : isError ? "—" : metadata?.fertilizerClasses.length}</strong>
                </div>
                <div className="flex items-center justify-between gap-4">
                  <span className="text-[#6F6F6F]">Supported diseases</span>
                  <strong>{isLoading ? "..." : isError ? "—" : metadata?.supportedDiseases.length}</strong>
                </div>
              </div>
            </div>
          </GlassCard>
        </motion.div>
      </div>

      <motion.div 
        initial={{ opacity: 1, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.4, delay: 0.3 }}
        className="grid gap-6 xl:grid-cols-[1.4fr_0.9fr]"
      >
        <GlassCard className="space-y-5">
          <SectionHeader
            title={isResearcher ? "Session Traces" : "Team-ready reporting"}
            description={isResearcher ? "Review the latest inference calls and outcomes from this browser session." : "Capture every analysis result, compare recent health trends, and build your farm plan from live observations."}
          />
          <div className="grid gap-4 sm:grid-cols-2">
            <div className="rounded-2xl border border-black/[0.06] bg-[#fafafa] p-6">
              <p className="text-sm font-medium text-[#6F6F6F]">Latest execution</p>
              <p className="mt-3 font-display text-lg text-[#000000]">{latestScan?.type ?? "No recent run"}</p>
              <p className="mt-2 text-sm leading-6 text-[#6F6F6F]">{latestScan?.summary ?? "Run an endpoint to see inference traces."}</p>
            </div>
            <div className="rounded-2xl border border-black/[0.06] bg-[#fafafa] p-6">
              <p className="text-sm font-medium text-[#6F6F6F]">Action status</p>
              <p className="mt-3 font-display text-lg text-[#000000]">{recentScans.length ? "Outputs ready" : "Standby"}</p>
              <p className="mt-2 text-sm leading-6 text-[#6F6F6F]">{recentScans.length ? "Outputs are available in the results log." : "Ready for manual endpoint testing."}</p>
            </div>
          </div>
        </GlassCard>

        <GlassCard className="space-y-5">
          <SectionHeader
            badge="Architecture"
            title={isResearcher ? "Model Ensemble" : "Why farmers choose AgriAI"}
            description={isResearcher ? "AgriAI leverages Keras 3.x with a custom PyTorch backend." : "Simple guidance, real-time field context, and dependable recommendations for practical crop management."}
          />
          <div className="space-y-4 text-sm leading-7 text-[#6F6F6F]">
            <p>{isResearcher ? "The system pipelines structural metrics, CNN disease classification, and random forest ensembling for fertilizer via a unified FastAPI layer." : "AgriAI blends crop health, soil signals, and disease detection into a single dashboard so field teams can make decisions fast."}</p>
            <p>{isResearcher ? "Navigate to the Evaluation Metrics tab to see the 5-fold CV benchmarks and confusion matrices." : "Use the quick actions above to run a field analysis, upload a leaf scan, or generate a fertilizer plan in minutes."}</p>
          </div>
        </GlassCard>
      </motion.div>
    </motion.div>
  );
}

