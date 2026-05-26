import { ReactNode } from "react";

interface FormFieldProps {
  label: string;
  hint?: string;
  children: ReactNode;
}

export function FormField({ label, hint, children }: FormFieldProps) {
  return (
    <label className="grid gap-2 text-sm font-medium text-[#000000]">
      <span>{label}</span>
      {children}
      {hint ? <span className="text-xs text-[#6F6F6F]">{hint}</span> : null}
    </label>
  );
}
