"use client";

import { useState, useEffect } from "react";
import { useForm } from "react-hook-form";
import { motion } from "framer-motion";
import { ImagePlus, ShieldCheck, Box, AlertTriangle } from "lucide-react";
import { GlassCard } from "@/components/ui/GlassCard";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { FormField } from "@/components/ui/FormField";
import { Button } from "@/components/ui/Button";
import { useDiseaseDetection } from "@/lib/api-hooks";
import { useStore } from "@/store/useStore";
import { useModeStore } from "@/lib/store";

interface DiseaseFormValues {
  image?: FileList;
}

export default function DetectDiseasePage() {
  const { register, handleSubmit, watch } = useForm<DiseaseFormValues>();
  const imageFile = watch("image")?.[0];
  const [preview, setPreview] = useState<string | null>(null);
  const mutation = useDiseaseDetection();
  const addScan = useStore((state) => state.addScan);
  
  const { mode } = useModeStore();
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);

  const onSubmit = (values: DiseaseFormValues) => {
    if (!values.image || !values.image[0]) return;
    mutation.mutate(values.image[0], {
      onSuccess(data) {
        addScan({ type: "Disease Scan", summary: `${data.disease} detected`, healthScore: 0 });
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
        badge={isResearcher ? "Model Inference Testing" : "Disease detection"}
        title={isResearcher ? "Test Disease Classification CNN" : "Detect crop disease from a leaf photo"}
        description={isResearcher ? "Upload image data to test the fine-tuned vision model endpoint." : "Upload a leaf image and AgriAI will identify likely disease, confidence, and pesticide guidance."}
      />

      <div className="grid gap-6 xl:grid-cols-[1.05fr_0.95fr]">
        <motion.div
          initial={{ opacity: 1, y: 15 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.4, delay: 0.1 }}
        >
          <GlassCard className="space-y-6">
            <div className="rounded-2xl border border-black/[0.06] bg-[#fafafa] p-5">
              <div className="flex items-center gap-4">
                <div className="flex h-10 w-10 items-center justify-center rounded-full bg-black/5">
                  {isResearcher ? <Box className="h-5 w-5 text-[#000000]" /> : <ImagePlus className="h-5 w-5 text-[#000000]" />}
                </div>
                <div>
                  <p className="text-sm font-semibold text-[#6F6F6F]">Step 1</p>
                  <p className="mt-1 font-display text-lg text-[#000000]">Upload a clear leaf image</p>
                </div>
              </div>
              <p className="mt-4 text-sm leading-7 text-[#6F6F6F]">
                {isResearcher ? "Test the classification bounds of the CNN model on out-of-distribution leaf samples." : "Use a fresh photo of the leaf surface. A clear view helps AgriAI spot patterns and suggest treatment."}
              </p>
            </div>

            <form className="space-y-5" onSubmit={handleSubmit(onSubmit)}>
              <FormField label="Leaf image" hint="Use a high-contrast leaf photo with visible symptoms.">
                <input
                  type="file"
                  accept="image/*"
                  className="block w-full rounded-2xl border border-black/[0.06] bg-[#fafafa] px-4 py-3 text-sm text-[#000000] file:mr-4 file:rounded-full file:border-0 file:bg-black/5 file:px-4 file:py-2 file:text-sm file:font-medium file:text-[#000000] hover:file:bg-black/10"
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
                <p className="text-sm text-[#6F6F6F]">Upload an image to begin detection.</p>
                <Button type="submit" isLoading={mutation.status === "pending"} size="lg" variant="secondary">
                  {isResearcher ? "Run Classification" : "Scan leaf disease"}
                </Button>
              </div>
            </form>

            {preview ? (
              <div className="rounded-2xl border border-black/[0.06] bg-[#fafafa] p-4">
                <p className="mb-3 text-sm font-semibold text-[#000000]">Preview</p>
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
              <p className="text-xs font-semibold uppercase tracking-[0.24em] text-[#6F6F6F]">What to expect</p>
              <p className="mt-3 text-sm leading-7 text-[#6F6F6F]">
                The model returns the likely disease, how confident the detection is, and practical pesticide recommendations with safety guidelines.
              </p>
            </div>

            {mutation.status === "error" ? (
              <div className="rounded-2xl border border-red-200 bg-red-50 p-5 text-sm text-red-600">
                The image could not be processed. Try a different photo with visible leaf details.
              </div>
            ) : null}

            {mutation.data ? (
              <motion.div initial={{ opacity: 1, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.3 }} className="space-y-5">
                <div className="space-y-3 rounded-2xl border border-black/[0.06] bg-[#fafafa] p-5">
                  <p className="text-sm font-semibold text-[#6F6F6F]">Detected disease</p>
                  <p className="font-display text-2xl text-[#000000]">{mutation.data.disease}</p>
                  <p className="text-sm text-[#6F6F6F]">Confidence: {Math.round(mutation.data.confidence * 100)}%</p>
                </div>
                <div className="rounded-2xl border border-black/[0.06] bg-[#fafafa] p-5">
                  <div className="flex items-center justify-between gap-3">
                    <p className="text-sm font-semibold text-[#6F6F6F]">Recommended pesticides</p>
                    <ShieldCheck className="h-5 w-5 text-[#000000]" />
                  </div>
                  <ul className="mt-4 space-y-2 text-sm text-[#000000]">
                    {mutation.data.pesticides.length ? (
                      mutation.data.pesticides.map((item, index) => (
                        <li key={index} className="rounded-xl bg-white border border-black/[0.06] p-3">{item}</li>
                      ))
                    ) : (
                      <li className="rounded-xl bg-white border border-black/[0.06] p-3 text-[#6F6F6F]">No pesticide recommendation available.</li>
                    )}
                  </ul>
                  {mutation.data.safety && (
                    <div className="mt-4 rounded-xl bg-amber-50 border border-amber-200/50 p-3 flex gap-3">
                      <AlertTriangle className="h-5 w-5 text-amber-600 shrink-0" />
                      <p className="text-sm text-amber-700">{mutation.data.safety}</p>
                    </div>
                  )}
                </div>
              </motion.div>
            ) : (
              <div className="rounded-2xl border border-black/[0.06] bg-[#fafafa] p-6 text-sm leading-7 text-[#6F6F6F]">
                After scanning, results will appear here with a disease name and treatment guidance.
              </div>
            )}
            {isResearcher && (
              <motion.div initial={{ opacity: 1, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.3, delay: 0.2 }} className="space-y-5">
                <div className="rounded-2xl border border-black/[0.06] bg-[#fafafa] p-6">
                  <p className="text-xs font-semibold uppercase tracking-[0.24em] text-[#6F6F6F] mb-4">Benchmark Results (Validation Set)</p>
                  <img src="http://localhost:8000/saved_model/confusion_matrix.png" alt="Confusion Matrix Benchmark" className="w-full h-auto rounded-xl border border-black/10" />
                  <p className="mt-4 text-sm leading-6 text-[#6F6F6F]">
                    The confusion matrix visualizes the model's performance on the hold-out validation dataset.
                  </p>
                </div>
              </motion.div>
            )}
          </GlassCard>
        </motion.div>
      </div>
    </motion.div>
  );
}

