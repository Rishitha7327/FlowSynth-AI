import React, { useEffect, useMemo, useState } from 'react';
import { api } from '../api/client';
import { Card } from '../components/Card';
import { PlotlyChart } from '../components/PlotlyChart';
import { DESIGN_TOKENS } from '../styles/tokens';
import type { DatasetInfo } from '../types/api';
import { parseCsv, type CsvRow } from '../utils/csv';

interface TrafficAnalyticsPageProps {
  datasets: DatasetInfo[];
}

const FEATURES = [
  'vehicle_count',
  'average_speed',
  'traffic_flow',
  'density',
  'occupancy',
  'waiting_time',
] as const;

export const TrafficAnalyticsPage: React.FC<TrafficAnalyticsPageProps> = ({ datasets }) => {
  const [selectedName, setSelectedName] = useState<string>('');
  const [selectedFeature, setSelectedFeature] = useState<string>('vehicle_count');
  const [rows, setRows] = useState<CsvRow[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!selectedName && datasets.length > 0) {
      const preferred =
        datasets.find((d) => d.dataset_name === 'synthetic_full_v1.csv') ?? datasets[0];
      setSelectedName(preferred.dataset_name);
    }
  }, [datasets, selectedName]);

  useEffect(() => {
    if (!selectedName) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    api
      .fetchDatasetCsv(selectedName)
      .then((text) => {
        if (!cancelled) setRows(parseCsv(text));
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Failed to load CSV');
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedName]);

  const timeCol = useMemo(() => {
    if (rows.length === 0) return 'simulation_time';
    return 'simulation_time' in rows[0] ? 'simulation_time' : 'timestep';
  }, [rows]);

  const seriesByScenario = useMemo(() => {
    const grouped = new Map<string, Map<number, number[]>>();
    for (const r of rows) {
      const scen = String(r.scenario ?? 'unknown');
      const t = Number(r[timeCol] ?? 0);
      const val = Number(r[selectedFeature] ?? 0);
      if (!grouped.has(scen)) grouped.set(scen, new Map());
      const tMap = grouped.get(scen)!;
      if (!tMap.has(t)) tMap.set(t, []);
      tMap.get(t)!.push(val);
    }
    return Array.from(grouped.entries()).map(([scen, tMap], idx) => {
      const times = Array.from(tMap.keys()).sort((a, b) => a - b);
      const means = times.map((t) => {
        const vals = tMap.get(t)!;
        return vals.reduce((acc, v) => acc + v, 0) / vals.length;
      });
      return {
        type: 'scatter' as const,
        mode: 'lines' as const,
        name: scen,
        x: times,
        y: means,
        line: {
          color: DESIGN_TOKENS.chartPalette[idx % DESIGN_TOKENS.chartPalette.length],
          width: 2.2,
        },
      };
    });
  }, [rows, timeCol, selectedFeature]);

  const histogramTraces = useMemo(() => {
    const byScen = new Map<string, number[]>();
    for (const r of rows) {
      const scen = String(r.scenario ?? 'unknown');
      if (!byScen.has(scen)) byScen.set(scen, []);
      byScen.get(scen)!.push(Number(r[selectedFeature] ?? 0));
    }
    return Array.from(byScen.entries()).map(([scen, vals], idx) => ({
      type: 'histogram' as const,
      name: scen,
      x: vals,
      opacity: 0.65,
      marker: {
        color: DESIGN_TOKENS.chartPalette[idx % DESIGN_TOKENS.chartPalette.length],
      },
    }));
  }, [rows, selectedFeature]);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      <Card
        title="Traffic Analytics"
        subtitle="Inspect real SUMO runs or generated TimeGAN CSVs directly from /datasets"
      >
        <div className="form-grid">
          <div className="field">
            <label htmlFor="analytics-dataset">Dataset CSV</label>
            <select
              id="analytics-dataset"
              className="select"
              value={selectedName}
              onChange={(e) => setSelectedName(e.target.value)}
            >
              {datasets.map((d) => (
                <option key={d.dataset_name} value={d.dataset_name}>
                  {d.dataset_name} ({d.category})
                </option>
              ))}
            </select>
          </div>
          <div className="field">
            <label htmlFor="analytics-feature">Traffic Metric</label>
            <select
              id="analytics-feature"
              className="select"
              value={selectedFeature}
              onChange={(e) => setSelectedFeature(e.target.value)}
            >
              {FEATURES.map((f) => (
                <option key={f} value={f}>
                  {f}
                </option>
              ))}
            </select>
          </div>
          <div className="field">
            <label>Loaded Observations</label>
            <div className="input" style={{ backgroundColor: 'var(--color-bg)' }}>
              {loading ? 'Loading...' : `${rows.length.toLocaleString()} rows`}
            </div>
          </div>
        </div>
        {error && (
          <div className="alert-error" style={{ marginTop: 14 }}>
            {error}
          </div>
        )}
      </Card>

      <div className="grid-2">
        <Card title={`Mean ${selectedFeature} Over Time`} subtitle={`Grouped by ${timeCol}`}>
          <PlotlyChart
            data={seriesByScenario}
            layout={{
              xaxis: { title: timeCol },
              yaxis: { title: selectedFeature },
            }}
          />
        </Card>
        <Card title={`${selectedFeature} Distribution`} subtitle="Value histogram by scenario">
          <PlotlyChart
            data={histogramTraces}
            layout={{
              barmode: 'overlay',
              xaxis: { title: selectedFeature },
              yaxis: { title: 'Count' },
            }}
          />
        </Card>
      </div>
    </div>
  );
};
