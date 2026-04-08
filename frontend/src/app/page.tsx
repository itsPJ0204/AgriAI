"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import { Leaf, Sparkles, Droplet } from "lucide-react";
import { GlassCard } from "@/components/ui/GlassCard";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { Button } from "@/components/ui/Button";
import { useMetadata } from "@/lib/api-hooks";

export default function Home() {
  const { data: metadata, isLoading, isError } = useMetadata();

  return (
    <div className="mx-auto flex w-full max-w-7xl flex-col gap-14 px-6 py-12 xl:px-10">
      <div className="grid gap-10 lg:grid-cols-[1.1fr_0.9fr]">
        <motion.section
          initial={{ opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.45, ease: "easeOut" }}
          className="space-y-6"
        >
          <p className="inline-flex rounded-full bg-secondary/10 px-4 py-2 text-sm font-semibold uppercase tracking-[0.24em] text-secondary">
            Farm intelligence
          </p>
          <h1 className="max-w-3xl text-4xl font-semibold leading-tight tracking-tight text-foreground sm:text-5xl">
            AI-powered crop health & farming insights for real field decisions.
          </h1>
          <p className="max-w-2xl text-base leading-8 text-muted-foreground sm:text-lg">
            AgriAI is built for farmers, agronomists, and field teams who need dependable analysis, disease detection, and fertilizer planning without unnecessary complexity.
          </p>
          <div className="flex flex-col gap-4 sm:flex-row sm:items-center">
            <Link href="/dashboard">
              <Button size="lg" variant="secondary">
                Start Analysis
              </Button>
            </Link>
            <Link href="/help" className="inline-flex items-center text-sm font-medium text-foreground/80 transition hover:text-foreground">
              Learn how it works
            </Link>
          </div>
        </motion.section>

        <motion.div
          initial={{ opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.45, ease: "easeOut", delay: 0.05 }}
          className="rounded-[2rem] border border-slate-200/70 bg-white/80 p-8 shadow-[0_20px_80px_-40px_rgba(15,61,46,0.18)]"
        >
          <p className="text-sm font-medium uppercase tracking-[0.24em] text-secondary">Field value</p>
          <div className="mt-6 space-y-4">
            <div className="flex items-center gap-4 rounded-3xl border border-slate-200/70 bg-slate-50/90 p-4">
              <Leaf className="h-6 w-6 text-secondary" />
              <div>
                <p className="text-sm font-semibold text-foreground">Insights for every crop</p>
                <p className="text-sm text-muted-foreground">{isLoading ? "Loading details..." : isError ? "Platform metadata unavailable" : `${metadata?.cropTypes.length ?? 0} crop types supported`}</p>
              </div>
            </div>
            <div className="flex items-center gap-4 rounded-3xl border border-slate-200/70 bg-slate-50/90 p-4">
              <Sparkles className="h-6 w-6 text-secondary" />
              <div>
                <p className="text-sm font-semibold text-foreground">Practical outputs</p>
                <p className="text-sm text-muted-foreground">Live recommendations for disease detection and fertilizer planning.</p>
              </div>
            </div>
            <div className="flex items-center gap-4 rounded-3xl border border-slate-200/70 bg-slate-50/90 p-4">
              <Droplet className="h-6 w-6 text-secondary" />
              <div>
                <p className="text-sm font-semibold text-foreground">Soil-aware results</p>
                <p className="text-sm text-muted-foreground">Built around soil, moisture and nutrient intelligence.</p>
              </div>
            </div>
          </div>
        </motion.div>
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        <GlassCard className="space-y-4">
          <p className="text-sm font-semibold uppercase tracking-[0.24em] text-secondary">What AgriAI does</p>
          <div className="space-y-3 text-sm leading-7 text-muted-foreground">
            <p>Transforms field inputs into crop health and soil recommendations that are easy to use in the next planting cycle.</p>
            <p>Detects disease, evaluates plant stress, and connects insights with practical fertilizer decisions.</p>
          </div>
        </GlassCard>
        <GlassCard className="space-y-4">
          <p className="text-sm font-semibold uppercase tracking-[0.24em] text-secondary">How it works</p>
          <ul className="space-y-3 text-sm leading-7 text-muted-foreground">
            <li className="rounded-3xl bg-slate-50 p-4">1. Submit field values or upload a leaf image.</li>
            <li className="rounded-3xl bg-slate-50 p-4">2. AgriAI analyzes crop health, disease risk, and fertilizer needs.</li>
            <li className="rounded-3xl bg-slate-50 p-4">3. Review results, save the scan, and download your report.</li>
          </ul>
        </GlassCard>
        <GlassCard className="space-y-4">
          <p className="text-sm font-semibold uppercase tracking-[0.24em] text-secondary">Benefits</p>
          <ul className="space-y-3 text-sm leading-7 text-muted-foreground">
            <li className="rounded-3xl bg-slate-50 p-4">Increase yield with practical crop and soil insight.</li>
            <li className="rounded-3xl bg-slate-50 p-4">Reduce cost by targeting treatment and fertilizer application.</li>
            <li className="rounded-3xl bg-slate-50 p-4">Build trust with clear, farm-ready recommendations.</li>
          </ul>
        </GlassCard>
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        <GlassCard className="space-y-3">
          <p className="text-sm font-semibold uppercase tracking-[0.24em] text-secondary">Trusted metrics</p>
          <p className="text-4xl font-semibold text-foreground">{isLoading ? "..." : isError ? "—" : `${metadata?.supportedDiseases.length ?? 0}+`}</p>
          <p className="text-sm text-muted-foreground">Detection models and agricultural workflows designed for business use.</p>
        </GlassCard>
        <GlassCard className="space-y-3">
          <p className="text-sm font-semibold uppercase tracking-[0.24em] text-secondary">Designed for farmers</p>
          <p className="text-4xl font-semibold text-foreground">Clear results</p>
          <p className="text-sm text-muted-foreground">Straightforward language, step-by-step actions, and responsive performance on mobile.</p>
        </GlassCard>
        <GlassCard className="space-y-3">
          <p className="text-sm font-semibold uppercase tracking-[0.24em] text-secondary">Team-ready</p>
          <p className="text-4xl font-semibold text-foreground">Reports</p>
          <p className="text-sm text-muted-foreground">Download your analysis history for advisor reviews or farm records.</p>
        </GlassCard>
      </div>
    </div>
  );
}
