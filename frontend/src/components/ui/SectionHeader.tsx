import { ReactNode } from "react";

interface SectionHeaderProps {
  title: string;
  description?: string;
  badge?: string;
  icon?: ReactNode;
  children?: ReactNode;
}

export function SectionHeader({ title, description, badge, icon, children }: SectionHeaderProps) {
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-3">
        {icon}
        {badge ? (
          <span className="rounded-full bg-black/5 px-3 py-1 text-xs font-semibold uppercase tracking-[0.16em] text-[#6F6F6F]">
            {badge}
          </span>
        ) : null}
        <h2 className="font-display text-2xl tracking-tight text-[#000000] sm:text-3xl">{title}</h2>
      </div>
      {description ? <p className="max-w-3xl text-sm leading-7 text-[#6F6F6F] sm:text-base">{description}</p> : null}
      {children}
    </div>
  );
}
