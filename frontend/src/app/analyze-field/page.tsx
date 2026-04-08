"use client";

import { useMemo, useState } from "react";
import { useForm } from "react-hook-form";
import { motion } from "framer-motion";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from "recharts";
import { Sparkles, ArrowRightCircle } from "lucide-react";
import { GlassCard } from "@/components/ui/GlassCard";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { FormField } from "@/components/ui/FormField";
import { Button } from "@/components/ui/Button";
import { useAnalyzeField, useAnalyzeFieldImage } from "@/lib/api-hooks";
import { useStore } from "@/store/useStore";

interface FieldFormValues {
  nir: number;
  red: number;
  redEdge: number;
  image?: FileList;
}

export default function AnalyzeFieldPage() {
  const {
    register,
    handleSubmit,
    watch,
    reset,
    formState: { errors },
  } = useForm<FieldFormValues>({
    defaultValues: { nir: 0.6, red: 0.35, redEdge: 0.42 },
  });
  const imageFile = watch("image")?.[0];
  const [preview, setPreview] = useState<string | null>(null);
  const analyzeFieldMutation = useAnalyzeField();
  const analyzeImageMutation = useAnalyzeFieldImage();
  const addScan = useStore((state) => state.addScan);

  const result = analyzeFieldMutation.data || analyzeImageMutation.data;
  const isLoading = analyzeFieldMutation.status === "pending" || analyzeImageMutation.status === "pending";
  const isError = analyzeFieldMutation.status === "error" || analyzeImageMutation.status === "error";

  const chartData = useMemo(() => {
    if (!result) return [];
    return [
      { name: "NDVI", value: Number(result.indices.ndvi.toFixed(3)) },
      { name: "NDRE", value: Number(result.indices.ndre.toFixed(3)) },
    ];
  }, [result]);

  const onSubmit = async (values: FieldFormValues) => {
    if (values.image && values.image.length > 0) {
      analyzeImageMutation.mutate(values.image[0], {
        onSuccess(data) {
          addScan({ type: "Field Analysis", summary: data.summary.overall_status, healthScore: Math.round(data.prediction.health_confidence * 100) });
        },
      });
      return;
    }

    analyzeFieldMutation.mutate(
      {
        nir: values.nir,
        red: values.red,
        red_edge: values.redEdge,
      },
      {
        onSuccess(data) {
          addScan({ type: "Field Analysis", summary: data.summary.overall_status, healthScore: Math.round(data.prediction.health_confidence * 100) });
        },
      }
    );
  };

  return (
    <div className="mx-auto flex w-full max-w-7xl flex-col gap-8 px-6 py-8 xl:px-10">
      <SectionHeader
        badge="Field analysis"
        title="Analyze your field with crop health intelligence"
        description="Enter spectral values or upload a leaf scan so AgriAI can identify crop health, NDVI, and field readiness."
      />

      <div className="grid gap-6 xl:grid-cols-[1.1fr_0.9fr]">
        <GlassCard className="space-y-6">
          <div className="grid gap-5">
            <div className="rounded-3xl border border-slate-200/70 bg-slate-50/80 p-5">
              <div className="flex items-center justify-between gap-4">
                <div>
                  <p className="text-sm font-semibold text-muted-foreground">Step 1</p>
                  <p className="mt-2 text-lg font-semibold text-foreground">Provide the inputs</p>
                </div>
                <Sparkles className="h-8 w-8 text-secondary" />
              </div>
              <p className="mt-4 text-sm leading-6 text-muted-foreground">
                Use the field analyzer to translate spectral values into practical crop health insight.
              </p>
            </div>

            <form className="space-y-5" onSubmit={handleSubmit(onSubmit)}>
              <div className="grid gap-4 lg:grid-cols-2">
                <FormField label="NIR reflectance" hint="Near-infrared channel for healthy canopy detection.">
                  <input
                    type="number"
                    step="0.01"
                    min="0"
                    max="1"
                    className="glass-input w-full rounded-3xl px-4 py-3 text-sm text-foreground"
                    {...register("nir", { required: true, min: 0, max: 1 })}
                  />
                </FormField>
                <FormField label="Red reflectance" hint="Red band input for vegetation vigor.">
                  <input
                    type="number"
                    step="0.01"
                    min="0"
                    max="1"
                    className="glass-input w-full rounded-3xl px-4 py-3 text-sm text-foreground"
                    {...register("red", { required: true, min: 0, max: 1 })}
                  />
                </FormField>
              </div>

              <div className="grid gap-4 lg:grid-cols-2">
                <FormField label="Red edge reflectance" hint="Helps estimate plant stress and nutrient response.">
                  <input
                    type="number"
                    step="0.01"
                    min="0"
                    max="1"
                    className="glass-input w-full rounded-3xl px-4 py-3 text-sm text-foreground"
                    {...register("redEdge", { required: true, min: 0, max: 1 })}
                  />
                </FormField>
                <FormField label="Leaf scan image" hint="Optional upload for image-based crop health estimation.">
                  <input
                    type="file"
                    accept="image/*"
                    className="block w-full rounded-3xl border border-slate-200/80 bg-white/80 px-4 py-3 text-sm text-foreground"
                    {...register("image")}
                    onChange={(event) => {
                      const file = event.target.files?.[0] ?? null;
                      if (file) {
                        setPreview(URL.createObjectURL(file));
                      } else {
                        setPreview(null);
                      }
                    }}
                  />
                </FormField>
              </div>

              <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                <div className="text-sm text-muted-foreground">
                  {imageFile ? "Image will be analyzed when submitted." : "Spectral input is enough to run a reliable field analysis."}
                </div>
                <Button type="submit" isLoading={isLoading} size="lg" variant="secondary">
                  {imageFile ? "Analyze photo" : "Start field analysis"}
                </Button>
              </div>
            </form>
          </div>

          {preview ? (
            <div className="rounded-3xl border border-slate-200/70 bg-white/90 p-4">
              <p className="mb-3 text-sm font-semibold text-foreground">Image preview</p>
              <img src={preview} alt="Leaf preview" className="h-64 w-full rounded-3xl object-cover" />
            </div>
          ) : null}
        </GlassCard>

        <GlassCard className="space-y-6">
          <div className="rounded-3xl border border-slate-200/70 bg-slate-50/80 p-6">
            <p className="text-sm font-semibold uppercase tracking-[0.24em] text-secondary">Results</p>
            <p className="mt-3 text-sm leading-7 text-muted-foreground">
              Receive crop type, health status, and vegetation index insight after a scan. Results reveal what your field needs next.
            </p>
          </div>

          {isError ? (
            <div className="rounded-3xl border border-red-200/70 bg-red-50 p-5 text-sm text-red-700">
              Could not complete the analysis. Try again with clean input or a different photo.
            </div>
          ) : null}

          {result ? (
            <motion.div
              initial={{ opacity: 0, y: 18 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.35, ease: "easeOut" }}
              className="space-y-5"
            >
              <div className="grid gap-4 sm:grid-cols-2">
                <GlassCard className="space-y-3 bg-white/95">
                  <p className="text-sm font-semibold text-muted-foreground">Crop type</p>
                  <p className="text-xl font-semibold text-foreground">{result.prediction.crop}</p>
                </GlassCard>
                <GlassCard className="space-y-3 bg-white/95">
                  <p className="text-sm font-semibold text-muted-foreground">Health status</p>
                  <p className="text-xl font-semibold text-foreground">{result.prediction.health}</p>
                </GlassCard>
              </div>

              <div className="grid gap-4 sm:grid-cols-2">
                <GlassCard className="space-y-3 bg-white/95">
                  <p className="text-sm font-semibold text-muted-foreground">Health confidence</p>
                  <p className="text-2xl font-semibold text-foreground">{Math.round(result.prediction.health_confidence * 100)}%</p>
                </GlassCard>
                <GlassCard className="space-y-3 bg-white/95">
                  <p className="text-sm font-semibold text-muted-foreground">Recommendation</p>
                  <div className="space-y-3">
                    <div className="rounded-2xl bg-slate-50 p-3">
                      <div className="text-xs uppercase tracking-[0.24em] text-muted-foreground">Overall Status</div>
                      <div className="mt-1 font-medium text-foreground">{result.summary.overall_status}</div>
                    </div>
                    <div className="rounded-2xl bg-slate-50 p-3">
                      <div className="text-xs uppercase tracking-[0.24em] text-muted-foreground">NDVI Assessment</div>
                      <div className="mt-1 font-medium text-foreground">{result.summary.ndvi_status}</div>
                    </div>
                    <div className="rounded-2xl bg-slate-50 p-3">
                      <div className="text-xs uppercase tracking-[0.24em] text-muted-foreground">ML Assessment</div>
                      <div className="mt-1 font-medium text-foreground">{result.summary.ml_assessment}</div>
                    </div>
                  </div>
                </GlassCard>
              </div>

              <div className="h-72 rounded-3xl border border-slate-200/70 bg-white/95 p-4">
                <div className="flex items-center justify-between gap-3 mb-4">
                  <div>
                    <p className="text-sm font-semibold text-muted-foreground">Vegetation indices</p>
                    <p className="text-xs text-muted-foreground">NDVI and NDRE from your field values.</p>
                  </div>
                  <ArrowRightCircle className="h-5 w-5 text-secondary" />
                </div>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartData} margin={{ top: 0, right: 0, left: 0, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                    <XAxis dataKey="name" tick={{ fill: "#475569", fontSize: 12 }} axisLine={false} tickLine={false} />
                    <YAxis tick={{ fill: "#475569", fontSize: 12 }} axisLine={false} tickLine={false} />
                    <Tooltip wrapperStyle={{ borderRadius: 12 }} />
                    <Bar dataKey="value" fill="#6DBE45" radius={[10, 10, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </motion.div>
          ) : (
            <div className="rounded-3xl border border-slate-200/70 bg-white/90 p-6 text-sm leading-7 text-muted-foreground">
              Provide spectral values or upload an image, then submit to see live crop health insights.
            </div>
          )}
        </GlassCard>
      </div>
    </div>
  );
}
