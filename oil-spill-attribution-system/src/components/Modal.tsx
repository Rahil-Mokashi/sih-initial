import React, { useEffect, useRef } from 'react';
import { X } from 'lucide-react';

interface ModalProps {
  title: string;
  subtitle?: string;
  actions?: React.ReactNode;
  wide?: boolean;
  onClose: () => void;
  children: React.ReactNode;
}

export const Modal: React.FC<ModalProps> = ({ title, subtitle, actions, wide, onClose, children }) => {
  const ref = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dialog = ref.current;
    dialog?.showModal();
    return () => dialog?.close();
  }, []);

  return (
    <dialog
      ref={ref}
      aria-label={title}
      onCancel={(e) => { e.preventDefault(); onClose(); }}
      onClick={(e) => e.target === e.currentTarget && onClose()}
      className={`bg-card rounded-xl border border-rule p-0 w-[calc(100vw-1.5rem)] max-h-[92dvh] ${wide ? 'max-w-4xl' : 'max-w-2xl'} overflow-hidden open:flex flex-col`}
    >
      <header className="no-print flex items-center justify-between gap-3 px-4 sm:px-6 py-3 border-b border-rule bg-paper shrink-0">
        <div className="min-w-0">
          <h2 className="font-serif text-lg sm:text-xl font-semibold leading-tight">{title}</h2>
          {subtitle && <p className="label mt-0.5">{subtitle}</p>}
        </div>
        <div className="flex items-center gap-2 shrink-0">
          {actions}
          <button onClick={onClose} aria-label="Close" className="btn-quiet w-10 px-0">
            <X className="w-4 h-4" aria-hidden />
          </button>
        </div>
      </header>
      <div className="dialog-body px-4 sm:px-6 py-5 overflow-y-auto">{children}</div>
    </dialog>
  );
};
