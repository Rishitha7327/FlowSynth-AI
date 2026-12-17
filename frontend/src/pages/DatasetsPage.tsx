import React, { useMemo, useState } from 'react';
import { api } from '../api/client';
import { Card } from '../components/Card';
import { DataTable, type Column } from '../components/DataTable';
import { StatusBadge } from '../components/StatusBadge';
import type { DatasetInfo } from '../types/api';
import { formatBytes } from '../utils/csv';

interface DatasetsPageProps {
  datasets: DatasetInfo[];
  onRefresh: () => void;
}

export const DatasetsPage: React.FC<DatasetsPageProps> = ({ datasets, onRefresh }) => {
  const [categoryFilter, setCategoryFilter] = useState<string>('all');
  const [query, setQuery] = useState<string>('');

  const filtered = useMemo(
    () =>
      datasets.filter((d) => {
        const matchesCat = categoryFilter === 'all' || d.category === categoryFilter;
        const matchesQuery = d.dataset_name.toLowerCase().includes(query.toLowerCase());
        return matchesCat && matchesQuery;
      }),
    [datasets, categoryFilter, query]
  );

  const columns: Column<DatasetInfo>[] = [
    { key: 'name', header: 'Dataset', render: (r) => <strong>{r.dataset_name}</strong> },
    {
      key: 'category',
      header: 'Category',
      render: (r) => (
        <StatusBadge
          tone={
            r.category === 'synthetic'
              ? 'green'
              : r.category === 'real_baseline'
                ? 'blue'
                : 'grey'
          }
        >
          {r.category}
        </StatusBadge>
      ),
    },
    { key: 'rows', header: 'Rows', render: (r) => r.row_count.toLocaleString() },
    { key: 'size', header: 'Size', render: (r) => formatBytes(r.size_bytes) },
    { key: 'path', header: 'Relative Path', render: (r) => r.relative_path },
    {
      key: 'action',
      header: 'Download',
      render: (r) => (
        <a
          className="btn btn-secondary"
          style={{ padding: '6px 12px', fontSize: 12.5 }}
          href={api.downloadUrl(r.dataset_name)}
          download={r.dataset_name}
        >
          CSV
        </a>
      ),
    },
  ];

  return (
    <Card
      title="Datasets Registry"
      subtitle={`${filtered.length} of ${datasets.length} available CSV datasets`}
      action={
        <button className="btn btn-secondary" onClick={onRefresh}>
          Refresh
        </button>
      }
    >
      <div className="form-grid" style={{ marginBottom: 18 }}>
        <div className="field">
          <label htmlFor="dataset-search">Search Filename</label>
          <input
            id="dataset-search"
            className="input"
            placeholder="Filter by name..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>
        <div className="field">
          <label htmlFor="dataset-cat">Category</label>
          <select
            id="dataset-cat"
            className="select"
            value={categoryFilter}
            onChange={(e) => setCategoryFilter(e.target.value)}
          >
            <option value="all">All Categories</option>
            <option value="real_baseline">real_baseline</option>
            <option value="real_seeded">real_seeded</option>
            <option value="synthetic">synthetic</option>
          </select>
        </div>
      </div>

      <DataTable columns={columns} rows={filtered} emptyText="No matching datasets found." />
    </Card>
  );
};
