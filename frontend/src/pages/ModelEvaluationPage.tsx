import React, { useMemo, useState } from 'react';
import { Card } from '../components/Card';
import { DataTable, type Column } from '../components/DataTable';
import { PlotlyChart } from '../components/PlotlyChart';
import { StatusBadge } from '../components/StatusBadge';
import { DESIGN_TOKENS } from '../styles/tokens';
import type {
  ExperimentsResponse,
  MetricsResponse,
  StatisticalMetricRow,
  TstrV2MetricRow,
} from '../types/api';

interface ModelEvaluationPageProps {
  metrics: MetricsResponse | null;
  experiments: ExperimentsResponse | null;
}

export const ModelEvaluationPage: React.FC<ModelEvaluationPageProps> = ({
  metrics,
  experiments,
}) => {
  const [scenarioFilter, setScenarioFilter] = useState<string>('normal');

  const statRows = metrics?.statistical_metrics ?? [];
  const tstrRows = metrics?.tstr_v2_metrics ?? [];

  const filteredStat = useMemo(
    () => statRows.filter((r) => r.scenario === scenarioFilter),
    [statRows, scenarioFilter]
  );

  const tstrMacroRows = useMemo(
    () => tstrRows.filter((r) => r.scenario === 'macro_avg'),
    [tstrRows]
  );

  const statColumns: Column<StatisticalMetricRow>[] = [
    { key: 'feature', header: 'Feature', render: (r) => <strong>{r.feature}</strong> },
    { key: 'real_mean', header: 'Real Mean', render: (r) => r.real_mean.toFixed(3) },
    { key: 'syn_mean', header: 'Syn Mean', render: (r) => r.syn_mean.toFixed(3) },
    { key: 'wasserstein', header: 'Wasserstein', render: (r) => r.wasserstein.toFixed(3) },
    { key: 'ks_stat', header: 'KS Stat', render: (r) => r.ks_stat.toFixed(3) },
    { key: 'real_lag1', header: 'Real Lag-1', render: (r) => r.real_lag1_corr.toFixed(3) },
    { key: 'syn_lag1', header: 'Syn Lag-1', render: (r) => r.syn_lag1_corr.toFixed(3) },
  ];

  const tstrColumns: Column<TstrV2MetricRow>[] = [
    { key: 'experiment', header: 'Experiment', render: (r) => r.experiment },
    { key: 'regime', header: 'Regime', render: (r) => <strong>{r.regime}</strong> },
    { key: 'scenario', header: 'Split', render: (r) => r.scenario },
    { key: 'n_train', header: 'Train Seqs', render: (r) => r.n_train.toLocaleString() },
    { key: 'updates', header: 'Updates', render: (r) => r.gradient_updates.toLocaleString() },
    { key: 'mae', header: 'MAE', render: (r) => r.mae.toFixed(4) },
    { key: 'rmse', header: 'RMSE', render: (r) => r.rmse.toFixed(4) },
    {
      key: 'r2',
      header: 'R²',
      render: (r) => (
        <StatusBadge tone={r.r2 >= 0.85 ? 'green' : r.r2 >= 0.7 ? 'blue' : 'amber'}>
          {r.r2.toFixed(4)}
        </StatusBadge>
      ),
    },
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      <div className="grid-2">
        <Card
          title="Lag-1 Temporal Autocorrelation (Real vs. Synthetic)"
          subtitle="Evaluated on unseen validation runs"
          action={
            <select
              className="select"
              value={scenarioFilter}
              onChange={(e) => setScenarioFilter(e.target.value)}
            >
              <option value="normal">normal</option>
              <option value="congestion">congestion</option>
              <option value="incident">incident</option>
            </select>
          }
        >
          <PlotlyChart
            data={[
              {
                type: 'bar',
                name: 'Real Val',
                x: filteredStat.map((r) => r.feature),
                y: filteredStat.map((r) => r.real_lag1_corr),
                marker: { color: DESIGN_TOKENS.colors.charcoal },
              },
              {
                type: 'bar',
                name: 'Synthetic',
                x: filteredStat.map((r) => r.feature),
                y: filteredStat.map((r) => r.syn_lag1_corr),
                marker: { color: DESIGN_TOKENS.colors.primaryGreen },
              },
            ]}
            layout={{
              barmode: 'group',
              yaxis: { title: 'Lag-1 Correlation', range: [0, 1.05] },
            }}
          />
        </Card>

        <Card
          title="TSTR v2 Macro-Averaged R² & MAE"
          subtitle="Persistence vs. Size-Matched (3k) vs. Full-Data Budget-Matched"
        >
          <PlotlyChart
            data={[
              {
                type: 'bar',
                name: 'Macro R²',
                x: tstrMacroRows.map((r) => r.regime),
                y: tstrMacroRows.map((r) => r.r2),
                marker: { color: DESIGN_TOKENS.colors.primaryGreen },
              },
              {
                type: 'bar',
                name: 'Macro MAE',
                x: tstrMacroRows.map((r) => r.regime),
                y: tstrMacroRows.map((r) => r.mae),
                marker: { color: DESIGN_TOKENS.colors.infoBlue },
              },
            ]}
            layout={{
              barmode: 'group',
              margin: { t: 28, r: 20, b: 74, l: 50 },
            }}
          />
        </Card>
      </div>

      <Card
        title={`Statistical Fidelity Metrics (${scenarioFilter})`}
        subtitle={`Source: ${metrics?.statistical_source ?? 'evaluation/metrics.csv'}`}
      >
        <DataTable columns={statColumns} rows={filteredStat} />
      </Card>

      <Card
        title="TSTR v2 Downstream Utility Metrics"
        subtitle={`Source: ${metrics?.tstr_v2_source ?? 'evaluation/tstr_v2_metrics.csv'}`}
      >
        <DataTable columns={tstrColumns} rows={tstrRows} />
      </Card>

      {experiments && experiments.training_experiments.length > 0 && (
        <Card
          title="Trained Model Experiments"
          subtitle="Checkpoints and recorded training histories"
        >
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            {experiments.training_experiments.map((exp) => (
              <div
                key={exp.name}
                style={{
                  padding: 14,
                  borderRadius: 8,
                  border: '1px solid var(--color-border)',
                  backgroundColor: 'var(--color-bg)',
                  display: 'flex',
                  justifyContent: 'space-between',
                  flexWrap: 'wrap',
                  gap: 12,
                }}
              >
                <div>
                  <strong>{exp.name}</strong>
                  <div style={{ fontSize: 13, color: 'var(--color-grey)' }}>
                    {exp.relative_path} · Total params:{' '}
                    {exp.parameter_summary?.total?.toLocaleString() ?? 'N/A'}
                  </div>
                </div>
                <div style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
                  <StatusBadge tone="green">
                    Best Val Moment: {exp.best_val_moment_loss?.toFixed(4) ?? 'N/A'}
                  </StatusBadge>
                  <StatusBadge tone="blue">
                    Duration: {exp.training_duration_sec?.toFixed(1) ?? 'N/A'}s
                  </StatusBadge>
                </div>
              </div>
            ))}
          </div>
        </Card>
      )}
    </div>
  );
};
