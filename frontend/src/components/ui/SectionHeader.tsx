import { ReactNode } from "react";

interface SectionHeaderProps {
  title: string;
  description?: string;
  badge?: string;
  children?: ReactNode;
}

export function SectionHeader({ title, description, badge, children }: SectionHeaderProps) {
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-3">
        {badge ? (
          <span className="rounded-full bg-secondary/10 px-3 py-1 text-xs font-semibold uppercase tracking-[0.16em] text-secondary">
            {badge}
          </span>
        ) : null}
        <h2 className="text-2xl font-semibold tracking-tight text-foreground sm:text-3xl">{title}</h2>
      </div>
      {description ? <p className="max-w-3xl text-sm leading-7 text-muted-foreground sm:text-base">{description}</p> : null}
      {children}
    </div>
  );
}
