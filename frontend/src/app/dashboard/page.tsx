"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import { BarChart3, Leaf, MapPin, Sparkles, ShieldCheck } from "lucide-react";
import { GlassCard } from "@/components/ui/GlassCard";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { Button } from "@/components/ui/Button";
import { useMetadata } from "@/lib/api-hooks";
import { useStore } from "@/store/useStore";

export default function DashboardPage() {
  const { data: metadata, isLoading, isError } = useMetadata();
  const recentScans = useStore((state) => state.recentScans);
  const latestScan = recentScans[0];

  return (
    <div className="mx-auto flex w-full max-w-7xl flex-col gap-8 px-6 py-8 xl:px-10">
      <div className="grid gap-6 xl:grid-cols-[1.4fr_0.9fr]">
        <div className="space-y-6">
          <SectionHeader
            badge="Dashboard"
            title="Crop health and field intelligence in one place"
            description="See the latest field insights, soil signals, and recent scans curated for practical decisions."
          />

          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
            <GlassCard className="space-y-4">
              <div className="flex items-center justify-between gap-3">
                <div>
                  <p className="text-sm font-medium text-muted-foreground">Crop health status</p>
                  <p className="mt-2 text-2xl font-semibold text-foreground">
                    {latestScan?.healthScore ? `${latestScan.healthScore}%` : "Pending"}
                  </p>
                </div>
                <Leaf className="h-6 w-6 text-secondary" />
              </div>
              <p className="text-sm leading-6 text-muted-foreground">
                {latestScan?.summary ?? "Run a field analysis to get a live health score."}
              </p>
            </GlassCard>
            <GlassCard className="space-y-4">
              <div className="flex items-center justify-between gap-3">
                <div>
                  <p className="text-sm font-medium text-muted-foreground">Soil condition</p>
                  <p className="mt-2 text-2xl font-semibold text-foreground">{latestScan?.type === "Fertilizer Plan" ? "Improving" : "Ready"}</p>
                </div>
                <MapPin className="h-6 w-6 text-primary" />
              </div>
              <p className="text-sm leading-6 text-muted-foreground">
                {latestScan?.type === "Fertilizer Plan"
                  ? "Latest fertilizer recommendation is available."
                  : "Capture a fertilizer assessment for soil-driven planning."}
              </p>
            </GlassCard>
            <GlassCard className="space-y-4">
              <div className="flex items-center justify-between gap-3">
                <div>
                  <p className="text-sm font-medium text-muted-foreground">Recent scans</p>
                  <p className="mt-2 text-2xl font-semibold text-foreground">{recentScans.length}</p>
                </div>
                <Sparkles className="h-6 w-6 text-secondary" />
              </div>
              <p className="text-sm leading-6 text-muted-foreground">
                {recentScans.length ? "Track the latest field and disease visits." : "You have not run a scan yet."}
              </p>
            </GlassCard>
          </div>
        </div>

        <GlassCard className="space-y-6">
          <div className="flex items-start justify-between gap-4">
            <div>
              <p className="text-sm font-semibold uppercase tracking-[0.24em] text-secondary">Quick actions</p>
              <h3 className="mt-3 text-xl font-semibold text-foreground">Move from insight to action</h3>
            </div>
            <ShieldCheck className="h-10 w-10 rounded-3xl bg-secondary/10 p-2 text-secondary" />
          </div>

          <div className="grid gap-4 sm:grid-cols-2">
            <Link href="/analyze-field">
              <Button variant="outline" className="w-full justify-start">
                Analyze field
              </Button>
            </Link>
            <Link href="/detect-disease">
              <Button variant="outline" className="w-full justify-start">
                Scan leaf disease
              </Button>
            </Link>
            <Link href="/recommend-fertilizer">
              <Button variant="outline" className="w-full justify-start">
                Get fertilizer plan
              </Button>
            </Link>
            <Link href="/results">
              <Button variant="secondary" className="w-full justify-start">
                View results summary
              </Button>
            </Link>
          </div>

          <div className="rounded-3xl border border-slate-200/70 bg-slate-50/80 p-4">
            <p className="text-sm font-medium text-muted-foreground">Platform readiness</p>
            <div className="mt-4 grid gap-3 text-sm text-foreground">
              <div className="flex items-center justify-between gap-4">
                <span>Crop types</span>
                <strong>{isLoading ? "..." : isError ? "—" : metadata?.cropTypes.length}</strong>
              </div>
              <div className="flex items-center justify-between gap-4">
                <span>Fertilizer classes</span>
                <strong>{isLoading ? "..." : isError ? "—" : metadata?.fertilizerClasses.length}</strong>
              </div>
              <div className="flex items-center justify-between gap-4">
                <span>Supported diseases</span>
                <strong>{isLoading ? "..." : isError ? "—" : metadata?.supportedDiseases.length}</strong>
              </div>
            </div>
          </div>
        </GlassCard>
      </div>

      <div className="grid gap-6 xl:grid-cols-[1.4fr_0.9fr]">
        <GlassCard className="space-y-5">
          <SectionHeader
            title="Team-ready reporting"
            description="Capture every analysis result, compare recent health trends, and build your farm plan from live observations."
          />
          <div className="grid gap-4 sm:grid-cols-2">
            <div className="rounded-3xl border border-slate-200/70 bg-white/90 p-5">
              <p className="text-sm font-medium text-muted-foreground">Latest scan</p>
              <p className="mt-3 text-lg font-semibold text-foreground">{latestScan?.type ?? "No recent scan"}</p>
              <p className="mt-2 text-sm leading-6 text-muted-foreground">{latestScan?.summary ?? "Run an analysis to see field and crop details."}</p>
            </div>
            <div className="rounded-3xl border border-slate-200/70 bg-white/90 p-5">
              <p className="text-sm font-medium text-muted-foreground">Action status</p>
              <p className="mt-3 text-lg font-semibold text-foreground">{recentScans.length ? "Insights ready" : "Start scanning"}</p>
              <p className="mt-2 text-sm leading-6 text-muted-foreground">{recentScans.length ? "Open the results dashboard to review recommendations." : "Begin with a field analysis or disease scan."}</p>
            </div>
          </div>
        </GlassCard>

        <GlassCard className="space-y-5">
          <SectionHeader
            badge="Insights"
            title="Why farmers choose AgriAI"
            description="Simple guidance, real-time field context, and dependable recommendations for practical crop management."
          />
          <div className="space-y-4 text-sm leading-7 text-muted-foreground">
            <p>AgriAI blends crop health, soil signals, and disease detection into a single dashboard so field teams can make decisions fast.</p>
            <p>Use the quick actions above to run a field analysis, upload a leaf scan, or generate a fertilizer plan in minutes.</p>
          </div>
        </GlassCard>
      </div>
    </div>
  );
}
