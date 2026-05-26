import { HTMLAttributes, ReactNode } from "react"
import { cn } from "@/lib/utils"

interface GlassCardProps extends HTMLAttributes<HTMLDivElement> {
  children: ReactNode
}

export function GlassCard({ children, className, ...props }: GlassCardProps) {
  return (
    <div 
      className={cn(
        "rounded-2xl border border-black/[0.06] bg-white/90 p-6 relative overflow-hidden backdrop-blur-sm shadow-[0_1px_3px_rgba(0,0,0,0.04),0_4px_24px_-4px_rgba(0,0,0,0.06)]",
        className
      )} 
      {...props}
    >
      {/* Subtle inner highlight */}
      <div className="absolute inset-0 bg-gradient-to-br from-white/60 to-transparent pointer-events-none rounded-2xl" />
      <div className="relative z-10">
        {children}
      </div>
    </div>
  )
}
