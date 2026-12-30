import React from 'react';
import { Check, CircleDashed, Minus } from 'lucide-react';
import type { StatusCheck } from '../types';
import { fetchStatus } from '../lib/api';
import { useFetch } from '../lib/useFetch';
import { Modal } from './Modal';

const LOOK = {
  ok: { Icon: Check, text: 'Present', cls: 'text-ok' },
  missing: { Icon: Minus, text: 'Missing', cls: 'text-caution' },
  not_checked: { Icon: CircleDashed, text: 'Not checked', cls: 'text-muted' },
} as const;

const List: React.FC<{ title: string; items: StatusCheck[] }> = ({ title, items }) => (
  <section>
    <h3 className="font-serif text-lg font-semibold mb-1">{title}</h3>
    <ul className="divide-y divide-rule border-y border-rule">
      {items.map((c) => {
        const { Icon, text, cls } = LOOK[c.state];
        return (
          <li key={c.name} className="py-2.5 flex items-start justify-between gap-4 text-sm">
            <div className="min-w-0">
              <p className="font-semibold">{c.name}</p>
              <p className="label break-words">{c.detail}</p>
            </div>
            <span className={`flex items-center gap-1.5 shrink-0 font-semibold ${cls}`}>
              <Icon className="w-4 h-4" aria-hidden /> {text}
            </span>
          </li>
        );
      })}
    </ul>
  </section>
);

export const SystemStatusModal: React.FC<{ onClose: () => void }> = ({ onClose }) => {
  const { data, error } = useFetch(fetchStatus);
  return (
    <Modal title="System status" subtitle="What the backend found when you opened this" onClose={onClose}>
      {error && <p className="text-sm text-caution">{error}</p>}
      {!data && !error && <p className="text-sm text-muted">Checking…</p>}
      {data && (
        <div className="space-y-6">
          <List title="On this machine" items={data.checks} />
          <List title="Outside services" items={data.external} />
          <p className="label">Only the offline pipeline scripts use the outside services. This app never contacts them.</p>
        </div>
      )}
    </Modal>
  );
};
