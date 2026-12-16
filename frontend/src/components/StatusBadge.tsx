import React from 'react';

type BadgeTone = 'green' | 'blue' | 'amber' | 'red' | 'grey';

interface StatusBadgeProps {
  tone: BadgeTone;
  children: React.ReactNode;
}

export const StatusBadge: React.FC<StatusBadgeProps> = ({ tone, children }) => (
  <span className={`badge badge-${tone}`}>{children}</span>
);
