import { HTMLAttributes } from "react";
import { cn } from "@/lib/utils";

interface StatusBadgeProps extends HTMLAttributes<HTMLSpanElement> {
  variant?: "success" | "warning" | "neutral";
}

const variants = {
  success: "bg-secondary/15 text-secondary border border-secondary/20",
  warning: "bg-[#F6A33E]/15 text-[#8B4E0B] border border-[#F6A33E]/20",
  neutral: "bg-slate-100 text-foreground/80 border border-slate-200",
};

export function StatusBadge({ variant = "neutral", className, children, ...props }: StatusBadgeProps) {
  return (
    <span
      className={cn(
        "inline-flex rounded-full px-3 py-1 text-xs font-semibold tracking-wide",
        variants[variant],
        className
      )}
      {...props}
    >
      {children}
    </span>
  );
}
