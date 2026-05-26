"use client";

import Link from "next/link";
import { motion } from "framer-motion";
import { ArrowRight, Leaf, FlaskConical, Beaker, Menu, X } from "lucide-react";
import { useModeStore } from "@/lib/store";
import { useEffect, useState } from "react";

const farmerNavItems = [
  { href: "/", label: "Home", active: true },
  { href: "/dashboard", label: "Dashboard" },
  { href: "/detect-disease", label: "Disease" },
  { href: "/recommend-fertilizer", label: "Fertilizer" },
  { href: "/results", label: "Results" },
];

const researcherNavItems = [
  { href: "/", label: "Home", active: true },
  { href: "/dashboard", label: "Dashboard" },
  { href: "/research", label: "Evaluation" },
  { href: "/analyze-field", label: "Model Testing" },
];

export function Navigation() {
  const { mode, toggleMode } = useModeStore();
  const [mounted, setMounted] = useState(false);
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => {
    setMounted(true);
  }, []);

  const navItems = mode === "researcher" ? researcherNavItems : farmerNavItems;

  return (
    <motion.header
      initial={{ opacity: 1, y: -16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, ease: "easeOut" }}
      className="sticky top-0 z-40 w-full bg-white/80 backdrop-blur-xl"
    >
      <div className="mx-auto flex max-w-7xl items-center justify-between px-8 py-6">
        {/* Logo */}
        <Link href="/" className="flex items-center gap-2">
          <span className="font-display text-3xl tracking-tight text-[#000000]">
            AgriAI<sup className="text-xs relative -top-3">®</sup>
          </span>
        </Link>

        {/* Desktop Nav */}
        <nav className="hidden items-center gap-8 md:flex">
          {mounted &&
            navItems.map((item) => (
              <Link
                key={item.href}
                href={item.href}
                className={`text-sm transition-colors hover:text-[#000000] ${
                  item.active ? "text-[#000000] font-medium" : "text-[#6F6F6F]"
                }`}
              >
                {item.label}
              </Link>
            ))}
        </nav>

        {/* Right side: Mode toggle + CTA */}
        <div className="flex items-center gap-4">
          {mounted && (
            <button
              onClick={toggleMode}
              className="hidden sm:flex items-center gap-2 rounded-full border border-black/10 bg-white px-3 py-1.5 text-xs font-semibold uppercase tracking-wider text-[#6F6F6F] transition hover:border-black/20 hover:text-[#000000]"
            >
              {mode === "researcher" ? (
                <Beaker className="h-3.5 w-3.5" />
              ) : (
                <Leaf className="h-3.5 w-3.5" />
              )}
              {mode === "researcher" ? "Research" : "Farmer"}
            </button>
          )}

          <Link href="/analyze-field" className="hidden sm:inline-flex">
            <button className="rounded-full bg-[#000000] px-6 py-2.5 text-sm font-medium text-white transition-transform hover:scale-[1.03] active:scale-[0.98]">
              Begin Journey
            </button>
          </Link>

          {/* Mobile menu toggle */}
          <button
            className="md:hidden p-2 text-[#000000]"
            onClick={() => setMobileOpen(!mobileOpen)}
          >
            {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
          </button>
        </div>
      </div>

      {/* Mobile Nav */}
      {mobileOpen && (
        <motion.div
          initial={{ opacity: 1, y: -10 }}
          animate={{ opacity: 1, y: 0 }}
          className="border-t border-black/5 bg-white px-8 py-6 md:hidden"
        >
          <nav className="flex flex-col gap-4">
            {mounted &&
              navItems.map((item) => (
                <Link
                  key={item.href}
                  href={item.href}
                  onClick={() => setMobileOpen(false)}
                  className={`text-sm transition-colors ${
                    item.active ? "text-[#000000] font-medium" : "text-[#6F6F6F]"
                  }`}
                >
                  {item.label}
                </Link>
              ))}
            {mounted && (
              <button
                onClick={() => {
                  toggleMode();
                  setMobileOpen(false);
                }}
                className="flex items-center gap-2 text-sm text-[#6F6F6F] mt-2"
              >
                {mode === "researcher" ? (
                  <Beaker className="h-3.5 w-3.5" />
                ) : (
                  <Leaf className="h-3.5 w-3.5" />
                )}
                Switch to {mode === "researcher" ? "Farmer" : "Research"} Mode
              </button>
            )}
            <Link href="/analyze-field" onClick={() => setMobileOpen(false)}>
              <button className="mt-2 w-full rounded-full bg-[#000000] px-6 py-2.5 text-sm font-medium text-white transition-transform hover:scale-[1.03]">
                Begin Journey
              </button>
            </Link>
          </nav>
        </motion.div>
      )}
    </motion.header>
  );
}

