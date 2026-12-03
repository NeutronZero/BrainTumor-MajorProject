import React from 'react';
import { cn } from '../../lib/utils';

type ButtonVariant = 'primary' | 'secondary' | 'ghost';
type ButtonSize = 'sm' | 'md' | 'icon';

interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: ButtonSize;
}

const VARIANT_CLASSES: Record<ButtonVariant, string> = {
  primary:
    'bg-mint hover:bg-mint-bright text-mint-ink font-semibold disabled:opacity-40',
  secondary:
    'bg-surface-elevated hover:bg-surface-hover text-ink border border-border-subtle hover:border-border-hover font-medium disabled:opacity-40',
  ghost:
    'bg-transparent hover:bg-surface-elevated text-ink-muted hover:text-ink font-medium',
};

const SIZE_CLASSES: Record<ButtonSize, string> = {
  sm: 'min-h-[34px] px-3 py-1.5 text-xs rounded-lg',
  md: 'min-h-[40px] px-4 py-2.5 text-xs rounded-xl',
  icon: 'min-w-[32px] min-h-[32px] p-1 rounded-md',
};

export const Button: React.FC<ButtonProps> = ({
  variant = 'secondary',
  size = 'md',
  type = 'button',
  className,
  children,
  ...props
}) => {
  return (
    <button
      type={type}
      className={cn(
        'inline-flex items-center justify-center gap-2 tracking-wide transition-all cursor-pointer active:scale-[0.98] disabled:cursor-not-allowed disabled:active:scale-100',
        VARIANT_CLASSES[variant],
        SIZE_CLASSES[size],
        className
      )}
      {...props}
    >
      {children}
    </button>
  );
};
