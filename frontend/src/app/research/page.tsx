"use client";

import { useState, useEffect } from "react";
import { motion } from "framer-motion";
import { Activity, Cpu, Box, Database, FileText, Settings, FlaskConical, BarChart2 } from "lucide-react";
import { GlassCard } from "@/components/ui/GlassCard";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { useModeStore } from "@/lib/store";

export default function ResearchDashboard() {
  const { mode } = useModeStore();
  const [metrics, setMetrics] = useState<any>(null);
  const [status, setStatus] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const fetchMetrics = async () => {
      try {
        const [metricsRes, statusRes] = await Promise.all([
          fetch("http://localhost:8000/api/evaluation/metrics"),
          fetch("http://localhost:8000/api/models/status")
        ]);
        const metricsData = await metricsRes.json();
        const statusData = await statusRes.json();
        setMetrics(metricsData);
        setStatus(statusData.status);
      } catch (err) {
        console.error("Failed to fetch evaluation metrics:", err);
      } finally {
        setLoading(false);
      }
    };
    fetchMetrics();
  }, []);

  if (mode !== "researcher") {
    return (
      <div className="flex min-h-[50vh] flex-col items-center justify-center p-8 text-center">
        <div className="flex h-16 w-16 items-center justify-center rounded-full bg-black/5 mb-6">
          <FlaskConical className="h-8 w-8 text-[#6F6F6F]" />
        </div>
        <h2 className="mb-2 font-display text-2xl text-[#000000]">Researcher Access Only</h2>
        <p className="text-[#6F6F6F]">Please switch to Research Mode to view model evaluation metrics.</p>
      </div>
    );
  }

  return (
    <div className="mx-auto flex w-full max-w-7xl flex-col gap-10 px-6 py-10 xl:px-10">
      <SectionHeader
        title="Model Evaluation & Metrics"
        description="Comprehensive analysis of the multi-task 3D CNN and baselines (5-Fold CV)"
        icon={<div className="flex h-8 w-8 items-center justify-center rounded-full bg-black/5"><Activity className="h-4 w-4 text-[#000000]" /></div>}
      />

      {loading ? (
        <div className="flex h-64 items-center justify-center rounded-2xl border border-black/[0.06] bg-[#fafafa]">
          <div className="h-8 w-8 animate-spin rounded-full border-b-2 border-[#000000]"></div>
        </div>
      ) : (
        <div className="flex flex-col gap-8">
          
          {/* Model Status Overview */}
          <div className="grid gap-4 sm:grid-cols-3">
            {["hyperspectral", "disease", "fertilizer"].map((model) => (
              <GlassCard key={model} className="flex items-center gap-4 p-5">
                <div className={`flex h-12 w-12 items-center justify-center rounded-full ${status?.[model] === "Loaded" ? "bg-emerald-50 text-emerald-600" : "bg-red-50 text-red-500"}`}>
                  <Cpu className="h-6 w-6" />
                </div>
                <div>
                  <h3 className="text-sm font-semibold capitalize text-[#000000]">{model} Model</h3>
                  <p className="text-xs text-[#6F6F6F]">{status?.[model] || "Unknown"}</p>
                </div>
              </GlassCard>
            ))}
          </div>

          {/* Benchmark Results */}
          {metrics?.benchmark && (
            <motion.div initial={{ opacity: 1, y: 20 }} animate={{ opacity: 1, y: 0 }} className="space-y-6">
              <h3 className="flex items-center gap-3 font-display text-xl text-[#000000]">
                <div className="flex h-8 w-8 items-center justify-center rounded-full bg-black/5">
                  <BarChart2 className="h-4 w-4 text-[#000000]" />
                </div>
                Benchmark Comparison
              </h3>
              <div className="overflow-hidden rounded-2xl border border-black/[0.06] bg-white shadow-sm">
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-sm text-[#000000]">
                    <thead className="bg-[#fafafa] text-xs uppercase text-[#6F6F6F]">
                      <tr>
                        <th className="px-6 py-4 font-semibold">Model</th>
                        <th className="px-6 py-4 font-semibold">Params</th>
                        <th className="px-6 py-4 font-semibold">Crop Acc (± std)</th>
                        <th className="px-6 py-4 font-semibold">Health Acc (± std)</th>
                        <th className="px-6 py-4 font-semibold">Train Time (s)</th>
                        <th className="px-6 py-4 font-semibold">Inf. Time (ms)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-black/[0.06]">
                      {Object.entries(metrics.benchmark).map(([name, data]: [string, any]) => (
                        <tr key={name} className="hover:bg-[#fafafa] transition-colors">
                          <td className="px-6 py-4 font-medium text-[#000000]">{name}</td>
                          <td className="px-6 py-4">{data.params === "N/A" ? "N/A" : data.params.toLocaleString()}</td>
                          <td className="px-6 py-4">
                            {(data.crop.accuracy_mean * 100).toFixed(1)}% <span className="text-[#6F6F6F] text-xs">±{(data.crop.accuracy_std * 100).toFixed(1)}</span>
                          </td>
                          <td className="px-6 py-4">
                            {(data.health.accuracy_mean * 100).toFixed(1)}% <span className="text-[#6F6F6F] text-xs">±{(data.health.accuracy_std * 100).toFixed(1)}</span>
                          </td>
                          <td className="px-6 py-4">{data.train_time_sec_mean.toFixed(2)}s</td>
                          <td className="px-6 py-4">{data.infer_time_ms_mean.toFixed(2)}ms</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </motion.div>
          )}

          {/* Ablation Study */}
          {metrics?.ablation && (
             <motion.div initial={{ opacity: 1, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.1 }} className="space-y-6">
               <h3 className="flex items-center gap-3 font-display text-xl text-[#000000]">
                 <div className="flex h-8 w-8 items-center justify-center rounded-full bg-black/5">
                   <Settings className="h-4 w-4 text-[#000000]" />
                 </div>
                 Ablation Study
               </h3>
               <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                 {metrics.ablation.map((item: any, idx: number) => (
                   <GlassCard key={idx} className="p-5">
                     <p className="mb-3 text-sm font-semibold capitalize tracking-wide text-[#6F6F6F]">{item.Configuration.replace("_", " ")}</p>
                     <div className="flex justify-between border-b border-black/[0.06] pb-2">
                       <span className="text-sm text-[#6F6F6F]">Crop Acc</span>
                       <span className="font-mono text-sm text-[#000000]">{item["Crop Accuracy"] ? (item["Crop Accuracy"] * 100).toFixed(2) + "%" : "N/A"}</span>
                     </div>
                     <div className="flex justify-between pt-2">
                       <span className="text-sm text-[#6F6F6F]">Health Acc</span>
                       <span className="font-mono text-sm text-[#000000]">{item["Health Accuracy"] ? (item["Health Accuracy"] * 100).toFixed(2) + "%" : "N/A"}</span>
                     </div>
                   </GlassCard>
                 ))}
               </div>
             </motion.div>
          )}

          {/* Disease & Fertilizer classification reports */}
          <div className="grid gap-8 lg:grid-cols-2">
             {metrics?.disease && (
               <motion.div initial={{ opacity: 1, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.2 }} className="space-y-4">
                 <h3 className="flex items-center gap-3 font-display text-lg text-[#000000]">
                   <div className="flex h-8 w-8 items-center justify-center rounded-full bg-black/5">
                     <Box className="h-4 w-4 text-[#000000]" />
                   </div>
                   Disease Model Metrics
                 </h3>
                 <GlassCard className="p-6">
                    <div className="flex justify-between items-center mb-6">
                      <span className="font-display text-3xl text-[#000000]">{(metrics.disease.accuracy * 100).toFixed(1)}%</span>
                      <span className="text-sm text-[#6F6F6F]">Overall Accuracy</span>
                    </div>
                    <div className="space-y-3">
                      <div className="flex justify-between text-sm">
                        <span className="text-[#6F6F6F]">Macro Avg F1</span>
                        <span className="font-medium text-[#000000]">{metrics.disease["macro avg"]?.["f1-score"].toFixed(3)}</span>
                      </div>
                      <div className="flex justify-between text-sm">
                        <span className="text-[#6F6F6F]">Weighted Avg F1</span>
                        <span className="font-medium text-[#000000]">{metrics.disease["weighted avg"]?.["f1-score"].toFixed(3)}</span>
                      </div>
                    </div>
                 </GlassCard>
               </motion.div>
             )}

             {metrics?.fertilizer && (
               <motion.div initial={{ opacity: 1, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: 0.3 }} className="space-y-4">
                 <h3 className="flex items-center gap-3 font-display text-lg text-[#000000]">
                   <div className="flex h-8 w-8 items-center justify-center rounded-full bg-black/5">
                     <Database className="h-4 w-4 text-[#000000]" />
                   </div>
                   Fertilizer Model Metrics
                 </h3>
                 <GlassCard className="p-6">
                    <div className="flex justify-between items-center mb-6">
                      <span className="font-display text-3xl text-[#000000]">{(metrics.fertilizer.accuracy * 100).toFixed(1)}%</span>
                      <span className="text-sm text-[#6F6F6F]">Overall Accuracy</span>
                    </div>
                    <div className="space-y-3">
                      <div className="flex justify-between text-sm">
                        <span className="text-[#6F6F6F]">Macro Avg F1</span>
                        <span className="font-medium text-[#000000]">{metrics.fertilizer["macro avg"]?.["f1-score"].toFixed(3)}</span>
                      </div>
                      <div className="flex justify-between text-sm">
                        <span className="text-[#6F6F6F]">Weighted Avg F1</span>
                        <span className="font-medium text-[#000000]">{metrics.fertilizer["weighted avg"]?.["f1-score"].toFixed(3)}</span>
                      </div>
                    </div>
                 </GlassCard>
               </motion.div>
             )}
          </div>
        </div>
      )}
    </div>
  );
}

