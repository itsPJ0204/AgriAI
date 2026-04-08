"use client";

import { useMemo } from "react";
import { useStore } from "@/store/useStore";
import { motion } from "framer-motion";
import { GlassCard } from "@/components/ui/GlassCard";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { Button } from "@/components/ui/Button";
import { ResponsiveContainer, LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid } from "recharts";

export default function ResultsPage() {
  const recentScans = useStore((state) => state.recentScans);

  const trendData = useMemo(() => {
    return recentScans
      .filter((scan) => typeof scan.healthScore === "number")
      .slice(0, 8)
      .reverse()
      .map((scan) => ({
        name: scan.date.slice(5, 10),
        score: scan.healthScore ?? 0,
      }));
  }, [recentScans]);

  const reportPayload = useMemo(() => {
    return {
      generatedAt: new Date().toISOString(),
      scanCount: recentScans.length,
      recentScans,
      trendData,
    };
  }, [recentScans, trendData]);

  const downloadReport = () => {
    const blob = new Blob([JSON.stringify(reportPayload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "agriai-results-report.json";
    anchor.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="mx-auto flex w-full max-w-7xl flex-col gap-8 px-6 py-8 xl:px-10">
      <SectionHeader
        badge="Results"
        title="Review all insights and download your farm report"
        description="Keep a consolidated view of crop health trends, recommendations, and scan history in one dashboard."
      />

      <div className="grid gap-6 xl:grid-cols-[1.2fr_0.8fr]">
        <GlassCard className="space-y-6">
          <div className="rounded-3xl border border-slate-200/70 bg-slate-50/80 p-6">
            <p className="text-sm font-semibold uppercase tracking-[0.24em] text-secondary">Health trends</p>
            <p className="mt-3 text-sm leading-7 text-muted-foreground">
              Visualize the progress across recent field analyses and understand how health scores have evolved.
            </p>
          </div>

          {trendData.length ? (
            <div className="h-80 rounded-3xl border border-slate-200/70 bg-white/95 p-4">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={trendData} margin={{ top: 10, right: 10, left: -10, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="name" tick={{ fill: "#475569", fontSize: 12 }} axisLine={false} tickLine={false} />
                  <YAxis domain={[0, 100]} tick={{ fill: "#475569", fontSize: 12 }} axisLine={false} tickLine={false} />
                  <Tooltip wrapperStyle={{ borderRadius: 14 }} />
                  <Line type="monotone" dataKey="score" stroke="#0F3D2E" strokeWidth={3} dot={{ r: 4 }} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="rounded-3xl border border-slate-200/70 bg-white/90 p-6 text-sm text-muted-foreground">
              No health trend available yet. Run a field analysis to build the chart.
            </div>
          )}
        </GlassCard>

        <GlassCard className="space-y-6">
          <div className="rounded-3xl border border-slate-200/70 bg-slate-50/80 p-6">
            <p className="text-sm font-semibold uppercase tracking-[0.24em] text-secondary">Summary</p>
            <div className="mt-4 space-y-4 text-sm text-muted-foreground">
              <div className="flex items-center justify-between rounded-3xl bg-white/90 px-4 py-4">
                <span>Recent scans</span>
                <strong className="text-foreground">{recentScans.length}</strong>
              </div>
              <div className="flex items-center justify-between rounded-3xl bg-white/90 px-4 py-4">
                <span>Field analysis count</span>
                <strong className="text-foreground">{recentScans.filter((scan) => scan.type === "Field Analysis").length}</strong>
              </div>
              <div className="flex items-center justify-between rounded-3xl bg-white/90 px-4 py-4">
                <span>Disease scans</span>
                <strong className="text-foreground">{recentScans.filter((scan) => scan.type === "Disease Scan").length}</strong>
              </div>
            </div>
          </div>

          <GlassCard className="rounded-3xl border border-slate-200/70 bg-slate-50/80 p-6">
            <div className="flex items-center justify-between gap-4">
              <div>
                <p className="text-sm font-semibold text-foreground">Download report</p>
                <p className="mt-2 text-sm text-muted-foreground">Export your analysis history for sharing or record keeping.</p>
              </div>
              <Button variant="secondary" onClick={downloadReport} size="md">
                Download JSON
              </Button>
            </div>
          </GlassCard>
        </GlassCard>
      </div>

      <GlassCard className="space-y-4">
        <SectionHeader title="Scan history" description="Review the most recent scan highlights and conclusions." />
        <div className="grid gap-4 sm:grid-cols-2">
          {recentScans.length ? (
            recentScans.slice(0, 6).map((scan) => (
              <div key={scan.id} className="rounded-3xl border border-slate-200/70 bg-white/95 p-5">
                <p className="text-sm font-semibold text-foreground">{scan.type}</p>
                <p className="mt-2 text-sm text-muted-foreground">{scan.summary}</p>
                <p className="mt-3 text-xs text-muted-foreground">{new Date(scan.date).toLocaleString()}</p>
              </div>
            ))
          ) : (
            <div className="rounded-3xl border border-slate-200/70 bg-white/95 p-6 text-sm text-muted-foreground">
              No scan history yet. Run a field, disease, or fertilizer analysis to populate this section.
            </div>
          )}
        </div>
      </GlassCard>
    </div>
  );
}
