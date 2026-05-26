import { GlassCard } from "@/components/ui/GlassCard";
import { SectionHeader } from "@/components/ui/SectionHeader";
import { ShieldCheck, Sparkles, BookOpen } from "lucide-react";

const helpTopics = [
  {
    title: "Field analysis",
    description: "Use NIR, red, and red edge inputs or upload a leaf image to receive crop health readings and vegetation index insight.",
  },
  {
    title: "Disease detection",
    description: "Upload a clear leaf photo. AgriAI identifies the most likely disease and recommends the right pesticide guidance.",
  },
  {
    title: "Fertilizer planning",
    description: "Enter soil type, crop, and NPK values plus local moisture and humidity to receive fertilizer recommendations you can apply today.",
  },
];

export default function HelpPage() {
  return (
    <div className="mx-auto flex w-full max-w-7xl flex-col gap-8 px-6 py-8 xl:px-10">
      <SectionHeader
        badge="Help"
        title="How AgriAI supports farm decisions"
        description="Simple, practical guidance for every workflow step. Use this page if you need a quick explanation or want to understand tool behavior."
      />

      <div className="grid gap-6 xl:grid-cols-3">
        {helpTopics.map((topic) => (
          <GlassCard key={topic.title} className="space-y-4">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-full bg-black/5">
                <BookOpen className="h-5 w-5 text-[#000000]" />
              </div>
              <h3 className="font-display text-lg text-[#000000]">{topic.title}</h3>
            </div>
            <p className="text-sm leading-7 text-[#6F6F6F]">{topic.description}</p>
          </GlassCard>
        ))}
      </div>

      <GlassCard className="space-y-6 p-8">
        <div className="flex items-center gap-4">
          <div className="flex h-10 w-10 items-center justify-center rounded-full bg-black/5">
            <Sparkles className="h-5 w-5 text-[#000000]" />
          </div>
          <div>
            <p className="font-display text-lg text-[#000000]">Quick tips for field users</p>
            <p className="text-sm text-[#6F6F6F]">Follow these best practices to make each analysis count.</p>
          </div>
        </div>
        <ul className="grid gap-3 text-sm leading-7 text-[#6F6F6F] sm:grid-cols-2">
          <li className="rounded-2xl bg-[#fafafa] p-4">Use clean, well-lit images for disease detection to improve accuracy.</li>
          <li className="rounded-2xl bg-[#fafafa] p-4">Keep NPK values up to date from your soil test reports.</li>
          <li className="rounded-2xl bg-[#fafafa] p-4">Check the health score trend after each scan to catch problems early.</li>
          <li className="rounded-2xl bg-[#fafafa] p-4">Download the report after field work to share with advisors and teams.</li>
        </ul>
      </GlassCard>

      <GlassCard className="rounded-2xl border border-black/[0.06] bg-[#fafafa] p-8">
        <div className="flex items-start gap-4">
          <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-black/5">
            <ShieldCheck className="h-5 w-5 text-[#000000]" />
          </div>
          <div>
            <p className="font-display text-lg text-[#000000]">Practical guidance, not jargon</p>
            <p className="mt-2 text-sm leading-7 text-[#6F6F6F]">All user flows are designed for on-farm decisions. If you are unsure about a result, use the latest field scan and compare recommendations before applying treatment.</p>
          </div>
        </div>
      </GlassCard>
    </div>
  );
}
