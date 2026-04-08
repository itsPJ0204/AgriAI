"use client";

import { useEffect } from "react";
import { useForm } from "react-hook-form";
import { motion } from "framer-motion";
import { Leaf, Droplet, ShieldCheck } from "lucide-react";
import { GlassCard } from "@/components/ui/GlassCard";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { FormField } from "@/components/ui/FormField";
import { Button } from "@/components/ui/Button";
import { useFertilizerRecommendation, useMetadata } from "@/lib/api-hooks";
import { useStore } from "@/store/useStore";

interface FertilizerFormValues {
  crop: string;
  soil_type: string;
  n: number;
  p: number;
  k: number;
  temperature: number;
  humidity: number;
  moisture: number;
}

export default function FertilizerPage() {
  const { data: metadata } = useMetadata();
  const {
    register,
    handleSubmit,
    watch,
    setValue,
    formState: { errors },
  } = useForm<FertilizerFormValues>({
    defaultValues: {
      crop: "",
      soil_type: "",
      n: 12,
      p: 8,
      k: 10,
      temperature: 26,
      humidity: 55,
      moisture: 30,
    },
  });

  useEffect(() => {
    if (metadata?.cropTypes?.length && !watch("crop")) {
      setValue("crop", metadata.cropTypes[0]);
    }
    if (metadata?.soilTypes?.length && !watch("soil_type")) {
      setValue("soil_type", metadata.soilTypes[0]);
    }
  }, [metadata, setValue, watch]);

  const mutation = useFertilizerRecommendation();
  const addScan = useStore((state) => state.addScan);

  const onSubmit = (values: FertilizerFormValues) => {
    mutation.mutate(values, {
      onSuccess(data) {
        addScan({
          type: "Fertilizer Plan",
          summary: `${data.fertilizer ?? data.recommendation ?? "Fertilizer guidance"}`,
          healthScore: 0,
        });
      },
    });
  };

  return (
    <div className="mx-auto flex w-full max-w-7xl flex-col gap-8 px-6 py-8 xl:px-10">
      <SectionHeader
        badge="Fertilizer"
        title="Get a fertilizer plan for your crop and soil"
        description="Tell AgriAI about your soil, crop, and inputs so it can recommend the right fertilizer mix and application plan."
      />

      <div className="grid gap-6 xl:grid-cols-[1.05fr_0.95fr]">
        <GlassCard className="space-y-6">
          <form className="space-y-6" onSubmit={handleSubmit(onSubmit)}>
            <div className="grid gap-4 sm:grid-cols-2">
              <FormField label="Crop type">
                <select
                  className="glass-input w-full rounded-3xl px-4 py-3 text-sm text-foreground"
                  {...register("crop", { required: true })}
                >
                  {metadata?.cropTypes?.map((crop) => (
                    <option key={crop} value={crop}>
                      {crop}
                    </option>
                  ))}
                </select>
              </FormField>
              <FormField label="Soil type">
                <select
                  className="glass-input w-full rounded-3xl px-4 py-3 text-sm text-foreground"
                  {...register("soil_type", { required: true })}
                >
                  {metadata?.soilTypes?.map((soil) => (
                    <option key={soil} value={soil}>
                      {soil}
                    </option>
                  ))}
                </select>
              </FormField>
            </div>

            <div className="grid gap-4 sm:grid-cols-3">
              <FormField label="Nitrogen (N)">
                <input
                  type="number"
                  step="1"
                  className="glass-input w-full rounded-3xl px-4 py-3 text-sm text-foreground"
                  {...register("n", { required: true, min: 0 })}
                />
              </FormField>
              <FormField label="Phosphorus (P)">
                <input
                  type="number"
                  step="1"
                  className="glass-input w-full rounded-3xl px-4 py-3 text-sm text-foreground"
                  {...register("p", { required: true, min: 0 })}
                />
              </FormField>
              <FormField label="Potassium (K)">
                <input
                  type="number"
                  step="1"
                  className="glass-input w-full rounded-3xl px-4 py-3 text-sm text-foreground"
                  {...register("k", { required: true, min: 0 })}
                />
              </FormField>
            </div>

            <div className="grid gap-4 sm:grid-cols-3">
              <FormField label="Temperature (°C)">
                <input
                  type="number"
                  step="1"
                  className="glass-input w-full rounded-3xl px-4 py-3 text-sm text-foreground"
                  {...register("temperature", { required: true })}
                />
              </FormField>
              <FormField label="Humidity (%)">
                <input
                  type="number"
                  step="1"
                  className="glass-input w-full rounded-3xl px-4 py-3 text-sm text-foreground"
                  {...register("humidity", { required: true })}
                />
              </FormField>
              <FormField label="Soil moisture (%)">
                <input
                  type="number"
                  step="1"
                  className="glass-input w-full rounded-3xl px-4 py-3 text-sm text-foreground"
                  {...register("moisture", { required: true })}
                />
              </FormField>
            </div>

            <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
              <div className="text-sm text-muted-foreground">Use the latest soil values for the most accurate recommendation.</div>
              <Button type="submit" isLoading={mutation.status === "pending"} size="lg" variant="secondary">
                Get recommendation
              </Button>
            </div>
          </form>
        </GlassCard>

        <GlassCard className="space-y-6">
          <div className="rounded-3xl border border-slate-200/70 bg-slate-50/80 p-6">
            <p className="text-sm font-semibold uppercase tracking-[0.24em] text-secondary">Fertilizer output</p>
            <p className="mt-3 text-sm leading-7 text-muted-foreground">
              The recommendation card will populate after analysis with fertilizer class, ratio, and applied guidance for your crop and soil.
            </p>
          </div>

          {mutation.status === "error" ? (
            <div className="rounded-3xl border border-red-200/70 bg-red-50 p-5 text-sm text-red-700">
              There was a problem generating the fertilizer recommendation. Check your inputs and try again.
            </div>
          ) : null}

          {mutation.data ? (
            <motion.div initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.3 }} className="space-y-5">
              <div className="rounded-3xl border border-slate-200/70 bg-white/95 p-5 space-y-3">
                <p className="text-sm font-semibold text-muted-foreground">Recommended fertilizer</p>
                <p className="text-xl font-semibold text-foreground">{String(mutation.data.fertilizer ?? mutation.data.recommendation ?? "Custom blend")}</p>
                <p className="text-sm text-muted-foreground">Confidence: {mutation.data.confidence ? `${Math.round(Number(mutation.data.confidence) * 100)}%` : "Available"}</p>
              </div>

              <div className="rounded-3xl border border-slate-200/70 bg-white/95 p-5 space-y-3">
                <p className="text-sm font-semibold text-muted-foreground">Application plan</p>
                <div className="grid gap-3 text-sm leading-7 text-foreground">
                  {Object.entries(mutation.data).map(([key, value]) => (
                    <div key={key} className="rounded-2xl bg-slate-50 p-3">
                      <div className="text-xs uppercase tracking-[0.24em] text-muted-foreground">{key.replace(/_/g, " ")}</div>
                      <div className="mt-1 font-medium">{String(value)}</div>
                    </div>
                  ))}
                </div>
              </div>
            </motion.div>
          ) : (
            <div className="rounded-3xl border border-slate-200/70 bg-white/90 p-6 text-sm leading-7 text-muted-foreground">
              Submit the form to generate a fertilizer plan focused on your crop type and soil conditions.
            </div>
          )}
        </GlassCard>
      </div>
    </div>
  );
}
