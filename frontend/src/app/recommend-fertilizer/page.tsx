"use client";

import { useEffect, useState } from "react";
import { useForm } from "react-hook-form";
import { motion } from "framer-motion";
import { Leaf, Droplet, ShieldCheck, Box } from "lucide-react";
import { GlassCard } from "@/components/ui/GlassCard";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { FormField } from "@/components/ui/FormField";
import { Button } from "@/components/ui/Button";
import { useFertilizerRecommendation, useMetadata } from "@/lib/api-hooks";
import { useStore } from "@/store/useStore";
import { useModeStore } from "@/lib/store";

interface FertilizerFormValues {
  crop: string;
  soil_type: string;
  n: number;
  p: number;
  k: number;
  temperature: number;
  rainfall: number;
  ph: number;
  carbon: number;
  moisture: number;
  area_acres: number;
}

export default function FertilizerPage() {
  const { data: metadata } = useMetadata();
  const { mode } = useModeStore();
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);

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
      rainfall: 100,
      ph: 6.5,
      carbon: 3.0,
      moisture: 30,
      area_acres: 1,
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

  const isResearcher = mounted && mode === "researcher";

  return (
    <motion.div 
      initial={{ opacity: 1, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.5, staggerChildren: 0.1 }}
      className="mx-auto flex w-full max-w-7xl flex-col gap-8 px-6 py-8 xl:px-10"
    >
      <SectionHeader
        badge={isResearcher ? "Model Inference Testing" : "Fertilizer"}
        title={isResearcher ? "Test Fertilizer Recommendation Algorithm" : "Get a fertilizer plan for your crop and soil"}
        description={isResearcher ? "Test NPK and environmental inputs to validate the dosage calculator and ensemble model." : "Tell AgriAI about your soil, crop, and inputs so it can recommend the right fertilizer mix and application plan."}
      />

      <div className="grid gap-6 xl:grid-cols-[1.05fr_0.95fr]">
        <motion.div
          initial={{ opacity: 1, y: 15 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.4, delay: 0.1 }}
        >
          <GlassCard className="space-y-6">
            <form className="space-y-6" onSubmit={handleSubmit(onSubmit)}>
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                <FormField label="Crop type">
                  <select
                    className="glass-input w-full rounded-2xl border-black/10 bg-white px-4 py-3 text-sm text-[#000000] focus:bg-white"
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
                    className="glass-input w-full rounded-2xl border-black/10 bg-white px-4 py-3 text-sm text-[#000000] focus:bg-white"
                    {...register("soil_type", { required: true })}
                  >
                    {metadata?.soilTypes?.map((soil) => (
                      <option key={soil} value={soil}>
                        {soil}
                      </option>
                    ))}
                  </select>
                </FormField>
                <FormField label="Field Area (Acres)">
                  <input
                    type="number"
                    step="0.1"
                    className="glass-input w-full rounded-2xl border-black/10 bg-white px-4 py-3 text-sm text-[#000000] focus:bg-white"
                    {...register("area_acres", { required: true, min: 0.1 })}
                  />
                </FormField>
              </div>

              <div className="grid gap-4 sm:grid-cols-3">
                <FormField label="Nitrogen (N)">
                  <input
                    type="number"
                    step="1"
                    className="glass-input w-full rounded-2xl border-black/10 bg-white px-4 py-3 text-sm text-[#000000] focus:bg-white"
                    {...register("n", { required: true, min: 0 })}
                  />
                </FormField>
                <FormField label="Phosphorus (P)">
                  <input
                    type="number"
                    step="1"
                    className="glass-input w-full rounded-2xl border-black/10 bg-white px-4 py-3 text-sm text-[#000000] focus:bg-white"
                    {...register("p", { required: true, min: 0 })}
                  />
                </FormField>
                <FormField label="Potassium (K)">
                  <input
                    type="number"
                    step="1"
                    className="glass-input w-full rounded-2xl border-black/10 bg-white px-4 py-3 text-sm text-[#000000] focus:bg-white"
                    {...register("k", { required: true, min: 0 })}
                  />
                </FormField>
              </div>

              <div className="grid gap-4 sm:grid-cols-3">
                <FormField label="Temperature (°C)">
                  <input
                    type="number"
                    step="1"
                    className="glass-input w-full rounded-2xl border-black/10 bg-white px-4 py-3 text-sm text-[#000000] focus:bg-white"
                    {...register("temperature", { required: true })}
                  />
                </FormField>
                <FormField label="Rainfall (mm)">
                  <input
                    type="number"
                    step="1"
                    className="glass-input w-full rounded-2xl border-black/10 bg-white px-4 py-3 text-sm text-[#000000] focus:bg-white"
                    {...register("rainfall", { required: true })}
                  />
                </FormField>
                <FormField label="Soil moisture (%)">
                  <input
                    type="number"
                    step="1"
                    className="glass-input w-full rounded-2xl border-black/10 bg-white px-4 py-3 text-sm text-[#000000] focus:bg-white"
                    {...register("moisture", { required: true })}
                  />
                </FormField>
              </div>

              <div className="grid gap-4 sm:grid-cols-2">
                <FormField label="Soil pH">
                  <input
                    type="number"
                    step="0.1"
                    className="glass-input w-full rounded-2xl border-black/10 bg-white px-4 py-3 text-sm text-[#000000] focus:bg-white"
                    {...register("ph", { required: true })}
                  />
                </FormField>
                <FormField label="Carbon (%)">
                  <input
                    type="number"
                    step="0.1"
                    className="glass-input w-full rounded-2xl border-black/10 bg-white px-4 py-3 text-sm text-[#000000] focus:bg-white"
                    {...register("carbon", { required: true })}
                  />
                </FormField>
              </div>

              <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
                <div className="text-sm text-[#6F6F6F]">Use the latest soil values for the most accurate recommendation.</div>
                <Button type="submit" isLoading={mutation.status === "pending"} size="lg" variant="secondary">
                  {isResearcher ? "Run Inference" : "Get recommendation"}
                </Button>
              </div>
            </form>
          </GlassCard>
        </motion.div>

        <motion.div
          initial={{ opacity: 1, x: 20 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.4, delay: 0.2 }}
        >
          <GlassCard className="space-y-6 h-full">
            <div className="rounded-2xl border border-black/[0.06] bg-[#fafafa] p-6">
              <p className="text-xs font-semibold uppercase tracking-[0.24em] text-[#6F6F6F]">Fertilizer output</p>
              <p className="mt-3 text-sm leading-7 text-[#6F6F6F]">
                {isResearcher ? "The algorithm returns recommended classes, standard dosage vectors, and scaled dosage amounts for the specified area." : "The recommendation card will populate after analysis with fertilizer class, ratio, and applied guidance for your crop and soil."}
              </p>
            </div>

            {mutation.status === "error" ? (
              <div className="rounded-2xl border border-red-200 bg-red-50 p-5 text-sm text-red-600">
                There was a problem generating the fertilizer recommendation. Check your inputs and try again.
              </div>
            ) : null}

            {mutation.data ? (
              <motion.div initial={{ opacity: 1, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.3 }} className="space-y-5">
                <div className="rounded-2xl border border-black/[0.06] bg-[#fafafa] p-5 space-y-3">
                  <p className="text-sm font-semibold text-[#6F6F6F]">Recommended fertilizer</p>
                  <p className="font-display text-xl text-[#000000]">{String(mutation.data.fertilizer ?? mutation.data.recommendation ?? "Custom blend")}</p>
                  <p className="text-sm text-[#6F6F6F]">Confidence: {mutation.data.confidence ? `${Math.round(Number(mutation.data.confidence) * 100)}%` : "Available"}</p>
                </div>

                <div className="rounded-2xl border border-black/[0.06] bg-[#fafafa] p-5 space-y-3">
                  <p className="text-sm font-semibold text-[#6F6F6F]">Application plan</p>
                  <div className="grid gap-3 text-sm leading-7 text-[#000000]">
                    {Object.entries(mutation.data).map(([key, value]) => {
                      if (key === 'confidence' || key === 'fertilizer' || key === 'recommendation') return null;
                      if (key === 'error' && !value) return null;
                      
                      if (key === 'dosage' && typeof value === 'object' && value !== null) {
                        return (
                          <div key={key} className="col-span-full grid gap-3 sm:grid-cols-2 mt-2">
                            {Object.entries(value as Record<string, unknown>).map(([dKey, dValue]) => (
                              <div key={dKey} className="rounded-xl bg-white border border-black/[0.06] p-3">
                                <div className="text-xs uppercase tracking-[0.24em] text-[#6F6F6F]">{dKey.replace(/_/g, " ")}</div>
                                <div className="mt-1 font-medium">{String(dValue)}</div>
                              </div>
                            ))}
                          </div>
                        );
                      }
                      return (
                        <div key={key} className="rounded-xl bg-white border border-black/[0.06] p-3">
                          <div className="text-xs uppercase tracking-[0.24em] text-[#6F6F6F]">{key.replace(/_/g, " ")}</div>
                          <div className="mt-1 font-medium">{String(value)}</div>
                        </div>
                      )
                    })}
                  </div>
                </div>
              </motion.div>
            ) : (
              <div className="rounded-2xl border border-black/[0.06] bg-[#fafafa] p-6 text-sm leading-7 text-[#6F6F6F]">
                Submit the form to generate a fertilizer plan focused on your crop type and soil conditions.
              </div>
            )}
          </GlassCard>
        </motion.div>
      </div>
    </motion.div>
  );
}

