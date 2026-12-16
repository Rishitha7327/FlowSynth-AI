import React, { useState } from 'react';
import { api } from '../api/client';
import { Card } from '../components/Card';
import { StatusBadge } from '../components/StatusBadge';
import type { GenerationJob, ScenarioInfo, ScenarioName } from '../types/api';

interface GeneratePageProps {
  scenarios: ScenarioInfo[];
  onGenerated: (job: GenerationJob) => void;
}

export const GeneratePage: React.FC<GeneratePageProps> = ({ scenarios, onGenerated }) => {
  const [scenario, setScenario] = useState<ScenarioName>('normal');
  const [numSequences, setNumSequences] = useState<number>(50);
  const [seed, setSeed] = useState<number>(42);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<GenerationJob | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const job = await api.generateSynthetic({
        scenario,
        num_sequences: numSequences,
        seed,
      });
      setResult(job);
      onGenerated(job);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Generation request failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      <Card
        title="Generate Synthetic Traffic Sequences"
        subtitle="Samples conditional sequences (24 timesteps × 6 features) from models/checkpoints/timegan_full_v1.pt"
      >
        <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
          <div className="form-grid">
            <div className="field">
              <label htmlFor="scenario-select">Scenario</label>
              <select
                id="scenario-select"
                className="select"
                value={scenario}
                onChange={(e) => setScenario(e.target.value as ScenarioName)}
              >
                {(scenarios.length > 0
                  ? scenarios
                  : [{ name: 'normal' }, { name: 'congestion' }, { name: 'incident' }]
                ).map((s) => (
                  <option key={s.name} value={s.name}>
                    {s.name}
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label htmlFor="seq-count">Number of Sequences (1 – 5,000)</label>
              <input
                id="seq-count"
                type="number"
                min={1}
                max={5000}
                className="input"
                value={numSequences}
                onChange={(e) => setNumSequences(Number(e.target.value))}
              />
            </div>

            <div className="field">
              <label htmlFor="seed-input">Random Seed</label>
              <input
                id="seed-input"
                type="number"
                min={0}
                className="input"
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value))}
              />
            </div>
          </div>

          {error && <div className="alert-error">{error}</div>}

          <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
            <button type="submit" className="btn btn-primary" disabled={loading}>
              {loading ? 'Generating...' : 'Generate Synthetic Dataset'}
            </button>
            <span style={{ fontSize: 13, color: 'var(--color-grey)' }}>
              Expected rows: {(numSequences * 24).toLocaleString()}
            </span>
          </div>
        </form>
      </Card>

      {result && (
        <Card
          title="Generation Completed"
          subtitle={`Persisted to SQLite (job_id: ${result.job_id})`}
          action={<StatusBadge tone="green">{result.status}</StatusBadge>}
        >
          <div className="grid-3">
            <div>
              <div className="stat-label">Scenario</div>
              <div style={{ fontWeight: 600, marginTop: 4 }}>{result.scenario}</div>
            </div>
            <div>
              <div className="stat-label">Rows Generated</div>
              <div style={{ fontWeight: 600, marginTop: 4 }}>
                {result.row_count?.toLocaleString() ?? 0}
              </div>
            </div>
            <div>
              <div className="stat-label">Output File</div>
              <div style={{ fontWeight: 600, marginTop: 4 }}>{result.output_file}</div>
            </div>
          </div>
          {result.dataset_name && (
            <div style={{ marginTop: 18 }}>
              <a
                className="btn btn-secondary"
                href={api.downloadUrl(result.dataset_name)}
                download={result.dataset_name}
              >
                Download CSV ({result.dataset_name})
              </a>
            </div>
          )}
        </Card>
      )}
    </div>
  );
};
