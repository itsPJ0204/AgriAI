"use client";

import { useMemo, useState, useEffect } from "react";
import { useForm } from "react-hook-form";
import { motion } from "framer-motion";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from "recharts";
import { Sparkles, ArrowRightCircle, Beaker } from "lucide-react";
import { GlassCard } from "@/components/ui/GlassCard";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { FormField } from "@/components/ui/FormField";
import { Button } from "@/components/ui/Button";
import { useAnalyzeField, useAnalyzeFieldImage } from "@/lib/api-hooks";
import { useStore } from "@/store/useStore";
import { useModeStore } from "@/lib/store";

interface FieldFormValues {
  nir: number;
  red: number;
  green: number;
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
    defaultValues: { nir: 0.6, red: 0.35, green: 0.45, redEdge: 0.42 },
  });
  const imageFile = watch("image")?.[0];
  const [preview, setPreview] = useState<string | null>(null);
  const analyzeFieldMutation = useAnalyzeField();
  const analyzeImageMutation = useAnalyzeFieldImage();
  const addScan = useStore((state) => state.addScan);
  
  const { mode } = useModeStore();
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);

  const result = analyzeFieldMutation.data || analyzeImageMutation.data;
  const isLoading = analyzeFieldMutation.status === "pending" || analyzeImageMutation.status === "pending";
  const isError = analyzeFieldMutation.status === "error" || analyzeImageMutation.status === "error";

  const chartData = useMemo(() => {
    if (!result) return [];
    return [
      { name: "NDVI", value: Number(result.indices.ndvi.toFixed(3)) },
      { name: "NDRE", value: Number(result.indices.ndre.toFixed(3)) },
      { name: "GNDVI", value: Number(result.indices.gndvi?.toFixed(3) || 0) },
      { name: "SAVI", value: Number(result.indices.savi?.toFixed(3) || 0) },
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
        green: values.green,
        red_edge: values.redEdge,
      },
      {
        onSuccess(data) {
          addScan({ type: "Field Analysis", summary: data.summary.overall_status, healthScore: Math.round(data.prediction.health_confidence * 100) });
        },
      }
    );
  };

  const isResearcher = mounted && mode === "researcher";

  return (
    <motion.div 
      initial={{ opacity: 1, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, staggerChildren: 0.1 }}
      className="mx-auto flex w-full max-w-7xl flex-col gap-8 px-6 py-8 xl:px-10"
    >
      <SectionHeader
        badge={isResearcher ? "Model Inference Testing" : "Field analysis"}
        title={isResearcher ? "Test 3D CNN Spectral Analysis" : "Analyze your field with crop health intelligence"}
        description={isResearcher ? "Manually inject spectral band values to test the 3D CNN hyperspectral model endpoint." : "Enter spectral values or upload a leaf scan so AgriAI can identify crop health, NDVI, and field readiness."}
      />

      <div className="grid gap-6 xl:grid-cols-[1.1fr_0.9fr]">
        <motion.div
          initial={{ opacity: 1, y: 15 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.4, delay: 0.1 }}
        >
          <GlassCard className="space-y-6">
            <div className="grid gap-5">
              <div className="rounded-2xl border border-black/[0.06] bg-[#fafafa] p-5">
                <div className="flex items-center justify-between gap-4">
                  <div>
                    <p className="text-sm font-semibold text-[#6F6F6F]">Step 1</p>
                    <p className="mt-2 font-display text-lg text-[#000000]">Provide the inputs</p>
                  </div>
                  <div className="flex h-10 w-10 items-center justify-center rounded-full bg-black/5">
                    {isResearcher ? <Beaker className="h-5 w-5 text-[#000000]" /> : <Sparkles className="h-5 w-5 text-[#000000]" />}
                  </div>
                </div>
                <p className="mt-4 text-sm leading-6 text-[#6F6F6F]">
                  {isResearcher ? "Input specific wavelength reflectances to test the endpoint response." : "Use the field analyzer to translate spectral values into practical crop health insight."}
                </p>
              </div>

              <form className="space-y-5" onSubmit={handleSubmit(onSubmit)}>
                <div className="grid gap-4 lg:grid-cols-2">
                  <FormField label="NIR reflectance" hint="Near-infrared channel.">
                    <input
                      type="number"
                      step="0.01"
                      min="0"
                      max="1"
                      className="glass-input w-full rounded-2xl border-black/10 bg-white px-4 py-3 text-sm text-[#000000] focus:bg-white"
                      {...register("nir", { required: true, min: 0, max: 1 })}
                    />
                  </FormField>
                  <FormField label="Red reflectance" hint="Red band input.">
                    <input
                      type="number"
                      step="0.01"
                      min="0"
                      max="1"
                      className="glass-input w-full rounded-2xl border-black/10 bg-white px-4 py-3 text-sm text-[#000000] focus:bg-white"
                      {...register("red", { required: true, min: 0, max: 1 })}
                    />
                  </FormField>
                </div>

                <div className="grid gap-4 lg:grid-cols-2">
                  <FormField label="Green reflectance" hint="Used for GNDVI calculations.">
                    <input
                      type="number"
                      step="0.01"
                      min="0"
                      max="1"
                      className="glass-input w-full rounded-2xl border-black/10 bg-white px-4 py-3 text-sm text-[#000000] focus:bg-white"
                      {...register("green", { required: true, min: 0, max: 1 })}
                    />
                  </FormField>
                  <FormField label="Red edge reflectance" hint="Helps estimate plant stress.">
                    <input
                      type="number"
                      step="0.01"
                      min="0"
                      max="1"
                      className="glass-input w-full rounded-2xl border-black/10 bg-white px-4 py-3 text-sm text-[#000000] focus:bg-white"
                      {...register("redEdge", { required: true, min: 0, max: 1 })}
                    />
                  </FormField>
                </div>
                
                <FormField label="Leaf scan image" hint="Optional upload for image-based estimation.">
                    <input
                      type="file"
                      accept="image/*"
                      className="block w-full rounded-2xl border border-black/[0.06] bg-[#fafafa] px-4 py-3 text-sm text-[#000000] file:mr-4 file:rounded-full file:border-0 file:bg-black/5 file:px-4 file:py-2 file:text-sm file:font-medium file:text-[#000000] hover:file:bg-black/10"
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

                <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                  <div className="text-sm text-[#6F6F6F]">
                    {imageFile ? "Image will be analyzed." : "Spectral input ready."}
                  </div>
                  <Button type="submit" isLoading={isLoading} size="lg" variant="secondary">
                    {imageFile ? "Analyze photo" : (isResearcher ? "Run Model Inference" : "Start field analysis")}
                  </Button>
                </div>
              </form>
            </div>

            {preview ? (
              <div className="rounded-2xl border border-black/[0.06] bg-[#fafafa] p-4">
                <p className="mb-3 text-sm font-semibold text-[#000000]">Image preview</p>
                <img src={preview} alt="Leaf preview" className="h-64 w-full rounded-2xl object-cover" />
              </div>
            ) : null}
          </GlassCard>
        </motion.div>

        <motion.div
          initial={{ opacity: 1, x: 20 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.4, delay: 0.2 }}
        >
          <GlassCard className="space-y-6 h-full">
            <div className="rounded-2xl border border-black/[0.06] bg-[#fafafa] p-6">
              <p className="text-xs font-semibold uppercase tracking-[0.24em] text-[#6F6F6F]">Results</p>
              <p className="mt-3 text-sm leading-7 text-[#6F6F6F]">
                {isResearcher ? "Inference output from the 3D CNN hyperspectral API endpoint." : "Receive crop type, health status, and vegetation index insight after a scan."}
              </p>
            </div>

            {isError ? (
              <div className="rounded-2xl border border-red-200 bg-red-50 p-5 text-sm text-red-600">
                Could not complete the analysis. Try again with clean input or a different photo.
              </div>
            ) : null}

            {result ? (
              <motion.div
                initial={{ opacity: 1, y: 18 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.35, ease: "easeOut" }}
                className="space-y-5"
              >
                <div className="grid gap-4 sm:grid-cols-2">
                  <GlassCard className="space-y-3">
                    <p className="text-sm font-semibold text-[#6F6F6F]">Crop type</p>
                    <p className="font-display text-xl text-[#000000]">{result.prediction.crop}</p>
                  </GlassCard>
                  <GlassCard className="space-y-3">
                    <p className="text-sm font-semibold text-[#6F6F6F]">Health status</p>
                    <p className="font-display text-xl text-[#000000]">{result.prediction.health}</p>
                  </GlassCard>
                </div>

                <div className="grid gap-4 sm:grid-cols-2">
                  <GlassCard className="space-y-3">
                    <p className="text-sm font-semibold text-[#6F6F6F]">Health confidence</p>
                    <p className="font-display text-2xl text-[#000000]">{Math.round(result.prediction.health_confidence * 100)}%</p>
                  </GlassCard>
                  <GlassCard className="space-y-3">
                    <p className="text-sm font-semibold text-[#6F6F6F]">Recommendation</p>
                    <div className="space-y-3">
                      <div className="rounded-xl bg-white border border-black/[0.06] p-3">
                        <div className="text-xs uppercase tracking-[0.24em] text-[#6F6F6F]">Overall Status</div>
                        <div className="mt-1 font-medium text-[#000000]">{result.summary.overall_status}</div>
                      </div>
                      <div className="rounded-xl bg-white border border-black/[0.06] p-3">
                        <div className="text-xs uppercase tracking-[0.24em] text-[#6F6F6F]">NDVI Assessment</div>
                        <div className="mt-1 font-medium text-[#000000]">{result.summary.ndvi_status}</div>
                      </div>
                      <div className="rounded-xl bg-white border border-black/[0.06] p-3">
                        <div className="text-xs uppercase tracking-[0.24em] text-[#6F6F6F]">ML Assessment</div>
                        <div className="mt-1 font-medium text-[#000000]">{result.summary.ml_assessment}</div>
                      </div>
                    </div>
                  </GlassCard>
                </div>

                <div className="h-72 rounded-2xl border border-black/[0.06] bg-[#fafafa] p-6">
                  <div className="flex items-center justify-between gap-3 mb-4">
                    <div>
                      <p className="text-sm font-semibold text-[#000000]">Vegetation indices</p>
                      <p className="text-xs text-[#6F6F6F]">NDVI, NDRE, GNDVI, and SAVI.</p>
                    </div>
                  </div>
                  <ResponsiveContainer width="100%" height="100%" minWidth={1} minHeight={1}>
                    <BarChart data={chartData} margin={{ top: 0, right: 0, left: 0, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e5e5e5" vertical={false} />
                      <XAxis dataKey="name" tick={{ fill: "#6F6F6F", fontSize: 12 }} axisLine={false} tickLine={false} />
                      <YAxis tick={{ fill: "#6F6F6F", fontSize: 12 }} axisLine={false} tickLine={false} />
                      <Tooltip wrapperStyle={{ borderRadius: 12, backgroundColor: "#ffffff", border: "1px solid #e5e5e5", color: "#000000" }} />
                      <Bar dataKey="value" fill="#000000" radius={[10, 10, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </motion.div>
            ) : (
              <div className="rounded-2xl border border-black/[0.06] bg-[#fafafa] p-6 text-sm leading-7 text-[#6F6F6F]">
                Provide spectral values or upload an image, then submit to see live crop health insights.
              </div>
            )}
          </GlassCard>
        </motion.div>
      </div>
    </motion.div>
  );
}

