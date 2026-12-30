import React, { useState } from 'react';
import type { ActiveTab, VesselLead } from './types';
import { fetchCases } from './lib/api';
import { useFetch } from './lib/useFetch';
import { Header } from './components/Header';
import { Sidebar } from './components/Sidebar';
import { KpiStrip } from './components/KpiStrip';
import { DriftMapWorkspace } from './components/DriftMapWorkspace';
import { TopLeadPanel } from './components/TopLeadPanel';
import { RankingStability } from './components/RankingStability';
import { RankedLeadsTable } from './components/RankedLeadsTable';
import { SarDetectionModule } from './components/SarDetectionModule';
import { CaseComparisonSection } from './components/CaseComparisonSection';
import { DataProvenanceGrid } from './components/DataProvenanceGrid';
import { EvidenceHubView } from './components/EvidenceHubView';
import { VesselDossierModal } from './components/VesselDossierModal';
import { PdfReportModal } from './components/PdfReportModal';
import { HelpCenterModal } from './components/HelpCenterModal';
import { SystemStatusModal } from './components/SystemStatusModal';

type Dialog = 'report' | 'help' | 'status' | null;

const Message: React.FC<{ title: string; children?: React.ReactNode }> = ({ title, children }) => (
  <main className="min-h-dvh grid place-items-center p-6">
    <div className="max-w-lg space-y-3">
      <h1 className="font-serif text-2xl font-semibold">{title}</h1>
      <div className="text-sm space-y-2">{children}</div>
    </div>
  </main>
);

export function App() {
  const { data: cases, error } = useFetch(fetchCases);
  const [caseId, setCaseId] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<ActiveTab>('drift');
  const [dossier, setDossier] = useState<VesselLead | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [dialog, setDialog] = useState<Dialog>(null);

  if (error) {
    return (
      <Message title="The backend is not answering">
        <p>{error}</p>
        <p>Start it from the repo root, then reload this page:</p>
        <pre className="num bg-buff rounded-md p-3 overflow-x-auto">python -m uvicorn backend.main:app --port 8000</pre>
      </Message>
    );
  }
  if (!cases) return <Message title="Loading cases…" />;
  if (cases.length === 0) {
    return (
      <Message title="No case files found">
        <p>The backend is running but has no drift or ranking files to show.</p>
      </Message>
    );
  }

  const currentCase = cases.find((c) => c.id === caseId) ?? cases[0];
  const selectCase = (id: string) => {
    setCaseId(id);
    setSelectedId(null);
  };

  const exportCaseFile = () => {
    const url = URL.createObjectURL(new Blob([JSON.stringify(currentCase, null, 2)], { type: 'application/json' }));
    const a = document.createElement('a');
    a.href = url;
    a.download = `${currentCase.dataMode === 'demo' ? 'demo' : 'prototype'}_case_${currentCase.code}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const leads = (
    <RankedLeadsTable
      key={currentCase.id}
      candidates={currentCase.rankedCandidates}
      nCandidatesTotal={currentCase.nCandidatesTotal}
      selectedId={selectedId}
      onOpenDossier={setDossier}
      onSelectVessel={(v) => setSelectedId(v.id)}
    />
  );
  const comparison = <CaseComparisonSection cases={cases} currentCaseId={currentCase.id} onSelectCase={selectCase} />;
  const stability = <RankingStability currentCase={currentCase} onOpenDossier={setDossier} />;
  const provenance = <DataProvenanceGrid currentCase={currentCase} />;
  const topLead = <TopLeadPanel currentCase={currentCase} onOpenDossier={setDossier} />;

  return (
    <>
      <div className="app-shell flex flex-col h-dvh">
        <Header
          currentCase={currentCase}
          cases={cases}
          onSelectCase={selectCase}
          onOpenPdfReport={() => setDialog('report')}
          onExportCaseFile={exportCaseFile}
          onOpenSystemStatus={() => setDialog('status')}
          onOpenHelp={() => setDialog('help')}
        />
        {currentCase.notice && (
          <p role="status" className="flex-none bg-buff border-b border-rule px-4 sm:px-6 py-2 text-sm font-semibold">{currentCase.notice}</p>
        )}
        <div className="flex flex-col md:flex-row flex-1 min-h-0">
          <Sidebar
            activeTab={activeTab}
            onTabChange={setActiveTab}
            onExportCaseFile={exportCaseFile}
            onOpenHelp={() => setDialog('help')}
            onOpenSystemStatus={() => setDialog('status')}
          />
          <main className="relative flex-1 min-w-0 overflow-y-auto" tabIndex={-1}>
            <div className="max-w-[1500px] mx-auto pb-10">
              <KpiStrip currentCase={currentCase} />
              <div className="px-4 sm:px-6 pt-5 space-y-5">
                {activeTab === 'drift' && (
                  <>
                    <div className="flex flex-col lg:flex-row gap-5 items-stretch">
                      <DriftMapWorkspace
                        key={currentCase.id}
                        currentCase={currentCase}
                        selectedId={selectedId}
                        onSelectVessel={(v) => setSelectedId(v.id)}
                        onOpenDossier={setDossier}
                      />
                      {topLead}
                    </div>
                    {stability}
                    {leads}
                    {comparison}
                    {provenance}
                  </>
                )}
                {activeTab === 'attribution' && (
                  <>
                    <div className="flex flex-col lg:flex-row gap-5 items-start">
                      <div className="flex-1 min-w-0 w-full space-y-5">{stability}{leads}</div>
                      {topLead}
                    </div>
                    {comparison}
                  </>
                )}
                {activeTab === 'evidence' && (
                  <>
                    <EvidenceHubView currentCase={currentCase} onOpenDossier={setDossier} />
                    {provenance}
                  </>
                )}
                {activeTab === 'detection' && (
                  <>
                    <SarDetectionModule currentCase={currentCase} />
                    {provenance}
                  </>
                )}
              </div>
            </div>
          </main>
        </div>
      </div>

      {dossier && <VesselDossierModal vessel={dossier} currentCase={currentCase} onClose={() => setDossier(null)} />}
      {dialog === 'report' && <PdfReportModal currentCase={currentCase} onClose={() => setDialog(null)} />}
      {dialog === 'help' && <HelpCenterModal onClose={() => setDialog(null)} />}
      {dialog === 'status' && <SystemStatusModal onClose={() => setDialog(null)} />}
    </>
  );
}

export default App;
