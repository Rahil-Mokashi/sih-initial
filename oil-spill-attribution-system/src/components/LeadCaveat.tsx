import React from 'react';
import { TriangleAlert } from 'lucide-react';

/** Shown wherever a vessel is named as a lead. The text comes from the API. */
export const LeadCaveat: React.FC<{ text: string; className?: string }> = ({ text, className = '' }) => (
  <p role="note" className={`flex gap-2 items-start text-sm bg-caution-wash border border-caution/30 rounded-md px-3 py-2 ${className}`}>
    <TriangleAlert className="w-4 h-4 mt-0.5 shrink-0 text-caution" aria-hidden />
    <span>{text}</span>
  </p>
);
