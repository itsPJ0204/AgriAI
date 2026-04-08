import { HTMLAttributes, ReactNode } from "react"
import { cn } from "@/lib/utils"

interface GlassCardProps extends HTMLAttributes<HTMLDivElement> {
  children: ReactNode
}

export function GlassCard({ children, className, ...props }: GlassCardProps) {
  return (
    <div 
      className={cn("glass-panel rounded-2xl p-6 relative overflow-hidden", className)} 
      {...props}
    >
      {/* Optional: Add very subtle inner glow typical in high-end glassmorphism */}
      <div className="absolute inset-0 bg-gradient-to-br from-white/30 to-transparent pointer-events-none rounded-2xl" />
      <div className="relative z-10">
        {children}
      </div>
    </div>
  )
}
