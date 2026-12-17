import React from 'react';
import { api } from '../api/client';
import { Card } from '../components/Card';
import { DataTable, type Column } from '../components/DataTable';
import { StatusBadge } from '../components/StatusBadge';
import type { GenerationJob } from '../types/api';

interface GenerationHistoryPageProps {
  jobs: GenerationJob[];
  onRefresh: () => void;
}

export const GenerationHistoryPage: React.FC<GenerationHistoryPageProps> = ({
  jobs,
  onRefresh,
}) => {
  const columns: Column<GenerationJob>[] = [
    { key: 'job_id', header: 'Job ID', render: (r) => <code>{r.job_id}</code> },
    {
      key: 'scenario',
      header: 'Scenario',
      render: (r) => <span style={{ textTransform: 'capitalize' }}>{r.scenario}</span>,
    },
    {
      key: 'num_sequences',
      header: 'Sequences',
      render: (r) => r.num_sequences.toLocaleString(),
    },
    {
      key: 'row_count',
      header: 'Rows',
      render: (r) => (r.row_count !== null ? r.row_count.toLocaleString() : '—'),
    },
    {
      key: 'status',
      header: 'Status',
      render: (r) => (
        <StatusBadge
          tone={
            r.status === 'completed'
              ? 'green'
              : r.status === 'failed'
                ? 'red'
                : 'amber'
          }
        >
          {r.status}
        </StatusBadge>
      ),
    },
    {
      key: 'created_at',
      header: 'Created (UTC)',
      render: (r) => new Date(r.created_at).toLocaleString(),
    },
    {
      key: 'download',
      header: 'Output',
      render: (r) =>
        r.dataset_name ? (
          <a
            className="btn btn-secondary"
            style={{ padding: '6px 12px', fontSize: 12.5 }}
            href={api.downloadUrl(r.dataset_name)}
            download={r.dataset_name}
          >
            Download CSV
          </a>
        ) : (
          <span>{r.error_message ?? '—'}</span>
        ),
    },
  ];

  return (
    <Card
      title="Generation History"
      subtitle="Persisted SQLite jobs from backend/flowsynth.db"
      action={
        <button className="btn btn-secondary" onClick={onRefresh}>
          Refresh
        </button>
      }
    >
      <DataTable
        columns={columns}
        rows={jobs}
        emptyText="No generation jobs recorded yet. Use Generate Data to create synthetic sequences."
      />
    </Card>
  );
};
