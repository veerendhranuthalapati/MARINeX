import React from 'react';
import { cn } from '../../utils/cn';

interface PageShellProps {
  kicker?: string;
  title: string;
  subtitle?: string;
  actions?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}

export const PageShell: React.FC<PageShellProps> = ({
  kicker,
  title,
  subtitle,
  actions,
  children,
  className,
}) => (
  <div className={cn('space-y-8', className)}>
    <header className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 pb-6 border-b border-mx-border">
      <div className="space-y-2 max-w-3xl">
        {kicker && (
          <span className="text-[10px] font-mono uppercase tracking-widest text-mx-muted">{kicker}</span>
        )}
        <h1 className="text-3xl sm:text-4xl font-heading font-bold tracking-tight text-mx-text">{title}</h1>
        {subtitle && <p className="text-sm text-mx-secondary font-light leading-relaxed">{subtitle}</p>}
      </div>
      {actions && <div className="shrink-0">{actions}</div>}
    </header>
    {children}
  </div>
);
