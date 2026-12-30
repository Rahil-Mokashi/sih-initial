import React from 'react';
import { Activity, CircleHelp, Download, FileText } from 'lucide-react';
import type { CaseRecord } from '../types';

interface HeaderProps {
  currentCase: CaseRecord;
  cases: CaseRecord[];
  onSelectCase: (caseId: string) => void;
  onOpenPdfReport: () => void;
  onExportCaseFile: () => void;
  onOpenSystemStatus: () => void;
  onOpenHelp: () => void;
}

export const Header: React.FC<HeaderProps> = (p) => (
  <header className="flex-none bg-ink text-white px-4 sm:px-6 py-2.5 flex flex-wrap items-center justify-between gap-x-6 gap-y-2">
    <div>
      <p className="font-serif text-lg sm:text-xl font-semibold leading-tight">Oil Spill Attribution System</p>
      <p className="text-xs text-white/75">Student prototype for SIH26143</p>
    </div>
    <div className="flex items-center gap-2 grow sm:grow-0">
      <div role="group" aria-label="Case" className="flex rounded-md border border-white/40 overflow-hidden mr-auto sm:mr-0">
        {p.cases.map((c) => (
          <button
            key={c.id}
            onClick={() => p.onSelectCase(c.id)}
            aria-pressed={c.id === p.currentCase.id}
            className={`min-h-10 px-3 text-sm num ${c.id === p.currentCase.id ? 'bg-white text-ink font-semibold' : 'hover:bg-white/15'}`}
          >
            {c.code}
          </button>
        ))}
      </div>
      <button onClick={p.onOpenPdfReport} className="btn border-white/40 hover:bg-white/15" aria-label="Report">
        <FileText className="w-4 h-4" aria-hidden /><span className="hidden sm:inline">Report</span>
      </button>
      {/* The sidebar holds these three on wider screens. */}
      <div className="flex gap-1 md:hidden">
        <button onClick={p.onExportCaseFile} aria-label="Export case file" className="btn px-0 w-10 border-transparent"><Download className="w-4 h-4" aria-hidden /></button>
        <button onClick={p.onOpenHelp} aria-label="How it works" className="btn px-0 w-10 border-transparent"><CircleHelp className="w-4 h-4" aria-hidden /></button>
        <button onClick={p.onOpenSystemStatus} aria-label="System status" className="btn px-0 w-10 border-transparent"><Activity className="w-4 h-4" aria-hidden /></button>
      </div>
    </div>
  </header>
);
