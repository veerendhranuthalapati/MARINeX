import React, { useEffect, useMemo, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { SHELL_NAV } from '../../config/shellNav';
import { PIPELINE_EVENT } from '../../config/theme';

type Action = { id: string; label: string; hint: string; run: () => void };

export const CommandPalette: React.FC<{ open: boolean; onClose: () => void }> = ({ open, onClose }) => {
  const navigate = useNavigate();
  const [query, setQuery] = useState('');
  const [active, setActive] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);

  const actions = useMemo<Action[]>(() => {
    const views = SHELL_NAV.map((item) => ({
      id: item.to,
      label: item.label,
      hint: item.to,
      run: () => navigate(item.to),
    }));
    return [
      {
        id: 'run-pipeline',
        label: 'Run pipeline',
        hint: 'Demonstration pipeline',
        run: () => window.dispatchEvent(new Event(PIPELINE_EVENT)),
      },
      ...views,
    ];
  }, [navigate]);

  const filtered = actions.filter((action) => {
    const q = query.trim().toLowerCase();
    if (!q) return true;
    return action.label.toLowerCase().includes(q) || action.hint.toLowerCase().includes(q);
  });

  useEffect(() => {
    if (!open) return;
    setQuery('');
    setActive(0);
    const id = window.setTimeout(() => inputRef.current?.focus(), 0);
    return () => window.clearTimeout(id);
  }, [open]);

  useEffect(() => {
    setActive(0);
  }, [query]);

  if (!open) return null;

  const choose = (action: Action) => {
    action.run();
    onClose();
  };

  return (
    <div className="cmdk-backdrop" onClick={onClose} role="presentation">
      <div
        className="cmdk"
        role="dialog"
        aria-modal="true"
        aria-label="Command palette"
        onClick={(event) => event.stopPropagation()}
      >
        <input
          ref={inputRef}
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="Jump to a view or run the pipeline"
          aria-label="Search commands"
          onKeyDown={(event) => {
            if (event.key === 'Escape') onClose();
            if (event.key === 'ArrowDown') {
              event.preventDefault();
              setActive((n) => Math.min(filtered.length - 1, n + 1));
            }
            if (event.key === 'ArrowUp') {
              event.preventDefault();
              setActive((n) => Math.max(0, n - 1));
            }
            if (event.key === 'Enter' && filtered[active]) {
              event.preventDefault();
              choose(filtered[active]);
            }
          }}
        />
        <ul>
          {filtered.map((action, index) => (
            <li key={action.id}>
              <button
                type="button"
                className={index === active ? 'is-active' : ''}
                onMouseEnter={() => setActive(index)}
                onClick={() => choose(action)}
              >
                <span>{action.label}</span>
                <small>{action.hint}</small>
              </button>
            </li>
          ))}
          {filtered.length === 0 && <li className="cmdk-empty">No matching view.</li>}
        </ul>
      </div>
    </div>
  );
};
