import React, { useState } from 'react';
import { PanelRightClose, PanelRightOpen } from 'lucide-react';
import '../../styles/map-workbench.css';

export const MapWorkbench: React.FC<{ map: React.ReactNode; children: React.ReactNode; title: string }> = ({ map, children, title }) => {
  const [open, setOpen] = useState(true);
  return <div className={`map-workbench${open ? ' has-panel' : ''}`}>
    <div className="map-workbench-map">{map}</div>
    <button type="button" className="map-workbench-toggle" onClick={() => setOpen(!open)} aria-expanded={open} aria-controls="map-workbench-panel">
      {open ? <PanelRightClose size={16} /> : <PanelRightOpen size={16} />}{open ? 'Hide controls' : 'Show controls'}
    </button>
    <aside id="map-workbench-panel" className="map-workbench-panel" aria-label={title} hidden={!open}>{children}</aside>
  </div>;
};
