import React from 'react';
import { Activity, CircleHelp, Download, FolderOpen, Radar, Ship, Waves } from 'lucide-react';
import type { ActiveTab } from '../types';

interface SidebarProps {
  activeTab: ActiveTab;
  onTabChange: (tab: ActiveTab) => void;
  onExportCaseFile: () => void;
  onOpenHelp: () => void;
  onOpenSystemStatus: () => void;
}

const TABS = [
  { id: 'drift', label: 'Drift', icon: Waves },
  { id: 'attribution', label: 'Leads', icon: Ship },
  { id: 'evidence', label: 'Evidence', icon: FolderOpen },
  { id: 'detection', label: 'Detection', icon: Radar },
] as const;

/** A left rail on wide screens, a row of tabs under the header on phones. */
export const Sidebar: React.FC<SidebarProps> = ({ activeTab, onTabChange, onExportCaseFile, onOpenHelp, onOpenSystemStatus }) => {
  const tools = [
    { label: 'Export case file', icon: Download, run: onExportCaseFile },
    { label: 'How it works', icon: CircleHelp, run: onOpenHelp },
    { label: 'System status', icon: Activity, run: onOpenSystemStatus },
  ];
  return (
    <div className="flex-none md:w-48 border-b md:border-b-0 md:border-r border-rule bg-card md:py-4 md:px-3 md:flex md:flex-col md:justify-between">
      <nav aria-label="Views" className="flex md:flex-col md:gap-1">
        {TABS.map(({ id, label, icon: Icon }) => {
          const active = id === activeTab;
          return (
            <button
              key={id}
              onClick={() => onTabChange(id)}
              aria-current={active ? 'page' : undefined}
              className={`flex-1 md:flex-none flex items-center justify-center md:justify-start gap-2.5 min-h-11 px-2 md:px-3 text-sm md:rounded-md border-b-3 md:border-b-0 ${
                active ? 'border-magenta md:bg-magenta-wash text-magenta-dark font-semibold' : 'border-transparent text-muted hover:text-ink'}`}
            >
              <Icon className="w-4 h-4 hidden sm:block" aria-hidden />{label}
            </button>
          );
        })}
      </nav>
      <div className="hidden md:block border-t border-rule pt-3">
        {tools.map(({ label, icon: Icon, run }) => (
          <button key={label} onClick={run} className="w-full flex items-center gap-2.5 min-h-10 px-3 text-sm text-muted hover:text-ink">
            <Icon className="w-4 h-4" aria-hidden />{label}
          </button>
        ))}
      </div>
    </div>
  );
};
