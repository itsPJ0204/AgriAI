import { HTMLAttributes } from "react";
import { cn } from "@/lib/utils";

interface StatusBadgeProps extends HTMLAttributes<HTMLSpanElement> {
  variant?: "success" | "warning" | "neutral";
}

const variants = {
  success: "bg-black/5 text-[#000000] border border-black/10",
  warning: "bg-amber-50 text-amber-800 border border-amber-200/50",
  neutral: "bg-[#f5f5f5] text-[#6F6F6F] border border-black/5",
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
