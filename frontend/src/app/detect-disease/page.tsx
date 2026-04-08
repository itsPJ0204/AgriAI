"use client";

import { useState } from "react";
import { useForm } from "react-hook-form";
import { motion } from "framer-motion";
import { ImagePlus, AlertTriangle, ShieldCheck } from "lucide-react";
import { GlassCard } from "@/components/ui/GlassCard";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { FormField } from "@/components/ui/FormField";
import { Button } from "@/components/ui/Button";
import { useDiseaseDetection } from "@/lib/api-hooks";
import { useStore } from "@/store/useStore";

interface DiseaseFormValues {
  image?: FileList;
}

export default function DetectDiseasePage() {
  const { register, handleSubmit, watch } = useForm<DiseaseFormValues>();
  const imageFile = watch("image")?.[0];
  const [preview, setPreview] = useState<string | null>(null);
  const mutation = useDiseaseDetection();
  const addScan = useStore((state) => state.addScan);

  const onSubmit = (values: DiseaseFormValues) => {
    if (!values.image || !values.image[0]) return;
    mutation.mutate(values.image[0], {
      onSuccess(data) {
        addScan({ type: "Disease Scan", summary: `${data.disease} detected`, healthScore: 0 });
      },
    });
  };

  return (
    <div className="mx-auto flex w-full max-w-7xl flex-col gap-8 px-6 py-8 xl:px-10">
      <SectionHeader
        badge="Disease detection"
        title="Detect crop disease from a leaf photo"
        description="Upload a leaf image and AgriAI will identify likely disease, confidence, and pesticide guidance."
      />

      <div className="grid gap-6 xl:grid-cols-[1.05fr_0.95fr]">
        <GlassCard className="space-y-6">
          <div className="rounded-3xl border border-slate-200/70 bg-slate-50/80 p-5">
            <div className="flex items-center gap-4">
              <ImagePlus className="h-8 w-8 text-secondary" />
              <div>
                <p className="text-sm font-semibold text-muted-foreground">Step 1</p>
                <p className="mt-1 text-lg font-semibold text-foreground">Upload a clear leaf image</p>
              </div>
            </div>
            <p className="mt-4 text-sm leading-7 text-muted-foreground">
              Use a fresh photo of the leaf surface. A clear view helps AgriAI spot patterns and suggest treatment.
            </p>
          </div>

          <form className="space-y-5" onSubmit={handleSubmit(onSubmit)}>
            <FormField label="Leaf image" hint="Use a high-contrast leaf photo with visible symptoms.">
              <input
                type="file"
                accept="image/*"
                className="block w-full rounded-3xl border border-slate-200/80 bg-white/80 px-4 py-3 text-sm text-foreground"
                {...register("image", { required: true })}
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

            <div className="flex flex-col gap-3 sm:flex-row sm:justify-between sm:items-center">
              <p className="text-sm text-muted-foreground">Upload an image to begin detection.</p>
              <Button type="submit" isLoading={mutation.status === "pending"} size="lg" variant="secondary">
                Scan leaf disease
              </Button>
            </div>
          </form>

          {preview ? (
            <div className="rounded-3xl border border-slate-200/70 bg-white/90 p-4">
              <p className="mb-3 text-sm font-semibold text-foreground">Preview</p>
              <img src={preview} alt="Leaf preview" className="h-64 w-full rounded-3xl object-cover" />
            </div>
          ) : null}
        </GlassCard>

        <GlassCard className="space-y-6">
          <div className="rounded-3xl border border-slate-200/70 bg-slate-50/80 p-6">
            <p className="text-sm font-semibold uppercase tracking-[0.24em] text-secondary">What to expect</p>
            <p className="mt-3 text-sm leading-7 text-muted-foreground">
              The model returns the likely disease, how confident the detection is, and practical pesticide recommendations when available.
            </p>
          </div>

          {mutation.status === "error" ? (
            <div className="rounded-3xl border border-red-200/70 bg-red-50 p-5 text-sm text-red-700">
              The image could not be processed. Try a different photo with visible leaf details.
            </div>
          ) : null}

          {mutation.data ? (
            <motion.div initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.3 }} className="space-y-5">
              <div className="space-y-3 rounded-3xl border border-slate-200/70 bg-white/95 p-5">
                <p className="text-sm font-semibold text-muted-foreground">Detected disease</p>
                <p className="text-2xl font-semibold text-foreground">{mutation.data.disease}</p>
                <p className="text-sm text-muted-foreground">Confidence: {Math.round(mutation.data.confidence * 100)}%</p>
              </div>
              <div className="rounded-3xl border border-slate-200/70 bg-white/95 p-5">
                <div className="flex items-center justify-between gap-3">
                  <p className="text-sm font-semibold text-muted-foreground">Recommended pesticides</p>
                  <ShieldCheck className="h-5 w-5 text-secondary" />
                </div>
                <ul className="mt-4 space-y-2 text-sm text-foreground">
                  {mutation.data.pesticides.length ? (
                    mutation.data.pesticides.map((item, index) => (
                      <li key={index} className="rounded-2xl bg-slate-50 p-3">{item}</li>
                    ))
                  ) : (
                    <li className="rounded-2xl bg-slate-50 p-3 text-muted-foreground">No pesticide recommendation available.</li>
                  )}
                </ul>
              </div>
            </motion.div>
          ) : (
            <div className="rounded-3xl border border-slate-200/70 bg-white/90 p-6 text-sm leading-7 text-muted-foreground">
              After scanning, results will appear here with a disease name and treatment guidance.
            </div>
          )}
        </GlassCard>
      </div>
    </div>
  );
}
