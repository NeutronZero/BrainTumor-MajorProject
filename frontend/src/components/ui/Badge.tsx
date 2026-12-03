import React from 'react';
import { cn } from '../../lib/utils';

type BadgeVariant = 'default' | 'mint' | 'amber' | 'rose';

interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  variant?: BadgeVariant;
}

const VARIANT_CLASSES: Record<BadgeVariant, string> = {
  default: 'bg-surface-elevated border-border-subtle text-ink-secondary',
  mint: 'bg-mint-surface border-mint-dim text-mint',
  amber: 'bg-amber-950/35 border-amber-500/35 text-amber-300',
  rose: 'bg-rose-950/35 border-rose-500/35 text-rose-300',
};

export const Badge: React.FC<BadgeProps> = ({
  variant = 'default',
  className,
  children,
  ...props
}) => {
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1.5 px-2 py-0.5 rounded border text-[10px] font-mono font-medium uppercase tracking-[0.06em]',
        VARIANT_CLASSES[variant],
        className
      )}
      {...props}
    >
      {children}
    </span>
  );
};
