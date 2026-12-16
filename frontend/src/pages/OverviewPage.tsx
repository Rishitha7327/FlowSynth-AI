import React from 'react';
import { Card, StatCard } from '../components/Card';
import { PlotlyChart } from '../components/PlotlyChart';
import { StatusBadge } from '../components/StatusBadge';
import { DESIGN_TOKENS } from '../styles/tokens';
import type {
  DatasetInfo,
  GenerationJob,
  HealthResponse,
  MetricsResponse,
  ScenarioInfo,
} from '../types/api';

interface OverviewPageProps {
  health: HealthResponse | null;
  scenarios: ScenarioInfo[];
  datasets: DatasetInfo[];
  metrics: MetricsResponse | null;
  jobs: GenerationJob[];
  onNavigate: (tab: 'generate' | 'evaluation' | 'datasets') => void;
}

export const OverviewPage: React.FC<OverviewPageProps> = ({
  health,
  scenarios,
  datasets,
  metrics,
  jobs,
  onNavigate,
}) => {
  const realCount = datasets.filter((d) => d.category !== 'synthetic').length;
  const synCount = datasets.filter((d) => d.category === 'synthetic').length;

  const macroRows = (metrics?.tstr_v2_metrics ?? []).filter(
    (r) => r.scenario === 'macro_avg'
  );

  return (
    <>
      <div className="grid-4">
        <StatCard
          label="Model Checkpoint"
          value={health?.model_available ? 'Ready' : 'Unavailable'}
          hint={health?.checkpoint_path ?? 'Checking...'}
          badge={
            <StatusBadge tone={health?.model_available ? 'green' : 'red'}>
              {health?.model_available ? 'TimeGAN v1' : 'Offline'}
            </StatusBadge>
          }
        />
        <StatCard
          label="SQLite Job Store"
          value={health?.database_ok ? 'Connected' : 'Error'}
          hint={`${jobs.length} recorded generation job(s)`}
          badge={
            <StatusBadge tone={health?.database_ok ? 'blue' : 'red'}>
              {health?.database_ok ? 'Healthy' : 'Check DB'}
            </StatusBadge>
          }
        />
        <StatCard
          label="Real SUMO Datasets"
          value={realCount}
          hint="Baseline + multi-seed runs"
          badge={<StatusBadge tone="green">0–100% Occ</StatusBadge>}
        />
        <StatCard
          label="Synthetic Datasets"
          value={synCount}
          hint="Generated via TimeGAN"
          badge={<StatusBadge tone="grey">CSV Ready</StatusBadge>}
        />
      </div>

      <div className="grid-2">
        <Card
          title="Traffic Scenarios"
          subtitle="SUMO 1.25.0 arterial network scenarios"
          action={
            <button className="btn btn-primary" onClick={() => onNavigate('generate')}>
              Generate Data
            </button>
          }
        >
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            {scenarios.map((s) => (
              <div
                key={s.name}
                style={{
                  padding: 14,
                  borderRadius: 8,
                  border: '1px solid var(--color-border)',
                  backgroundColor: 'var(--color-bg)',
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  gap: 12,
                }}
              >
                <div>
                  <div style={{ fontWeight: 600, textTransform: 'capitalize' }}>
                    {s.name}
                  </div>
                  <div style={{ fontSize: 13, color: 'var(--color-grey)', marginTop: 2 }}>
                    {s.description}
                  </div>
                </div>
                <StatusBadge tone={s.has_incident ? 'amber' : 'green'}>
                  Seed {s.seed}
                </StatusBadge>
              </div>
            ))}
          </div>
        </Card>

        <Card
          title="Downstream Utility (TSTR v2 Macro R²)"
          subtitle="Real-trained vs. synthetic-trained next-step vehicle prediction"
          action={
            <button className="btn btn-secondary" onClick={() => onNavigate('evaluation')}>
              Full Evaluation
            </button>
          }
        >
          {macroRows.length > 0 ? (
            <PlotlyChart
              height={280}
              data={[
                {
                  type: 'bar',
                  x: macroRows.map((r) => r.regime),
                  y: macroRows.map((r) => r.r2),
                  marker: {
                    color: macroRows.map((r) =>
                      r.regime.includes('TSTR')
                        ? DESIGN_TOKENS.colors.primaryGreen
                        : r.regime.includes('Persistence')
                          ? DESIGN_TOKENS.colors.infoBlue
                          : DESIGN_TOKENS.colors.charcoal
                    ),
                  },
                  text: macroRows.map((r) => r.r2.toFixed(3)),
                  textposition: 'outside',
                },
              ]}
              layout={{
                yaxis: { title: 'Macro-Averaged R²', range: [0, 1.08] },
                margin: { t: 20, r: 16, b: 68, l: 52 },
              }}
            />
          ) : (
            <p>Loading TSTR v2 evaluation metrics...</p>
          )}
        </Card>
      </div>
    </>
  );
};
