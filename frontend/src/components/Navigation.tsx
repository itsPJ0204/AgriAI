"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import { ArrowRight, Leaf, BarChart3, ShieldCheck, Droplet, Sparkles } from "lucide-react";
import { Button } from "@/components/ui/Button";

const navItems = [
  { href: "/dashboard", label: "Dashboard" },
  { href: "/analyze-field", label: "Field Analysis" },
  { href: "/detect-disease", label: "Disease" },
  { href: "/recommend-fertilizer", label: "Fertilizer" },
  { href: "/results", label: "Results" },
];

export function Navigation() {
  return (
    <motion.header
      initial={{ opacity: 0, y: -16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, ease: "easeOut" }}
      className="sticky top-0 z-40 w-full border-b border-slate-200/40 bg-white/70 backdrop-blur-xl"
    >
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-6 py-4 xl:px-10">
        <Link href="/dashboard" className="inline-flex items-center gap-3 rounded-2xl border border-slate-200/70 bg-white/80 px-4 py-3 text-sm font-semibold text-foreground shadow-sm shadow-slate-800/5 transition hover:border-secondary/50 hover:bg-secondary/10">
          <Leaf className="h-5 w-5 text-secondary" />
          <span>AgriAI</span>
        </Link>

        <nav className="hidden items-center gap-2 md:flex">
          {navItems.map((item) => (
            <Link
              key={item.href}
              href={item.href}
              className="rounded-full px-4 py-2 text-sm font-medium text-foreground/80 transition hover:bg-secondary/10 hover:text-secondary"
            >
              {item.label}
            </Link>
          ))}
        </nav>

        <div className="flex items-center gap-3">
          <Link href="/help" className="text-sm font-medium text-foreground/70 hover:text-foreground">
            Help
          </Link>
          <Link href="/analyze-field" className="inline-flex">
            <Button size="sm" variant="secondary">
              Start Analysis <ArrowRight className="ml-2 h-4 w-4" />
            </Button>
          </Link>
        </div>
      </div>
    </motion.header>
  );
}
