import React, { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  BarChart3,
  Database,
  History,
  LayoutDashboard,
  Sparkles,
} from 'lucide-react';
import { api } from './api/client';
import { StatusBadge } from './components/StatusBadge';
import { DatasetsPage } from './pages/DatasetsPage';
import { GeneratePage } from './pages/GeneratePage';
import { GenerationHistoryPage } from './pages/GenerationHistoryPage';
import { ModelEvaluationPage } from './pages/ModelEvaluationPage';
import { OverviewPage } from './pages/OverviewPage';
import { TrafficAnalyticsPage } from './pages/TrafficAnalyticsPage';
import type {
  DatasetInfo,
  ExperimentsResponse,
  GenerationJob,
  HealthResponse,
  MetricsResponse,
  ScenarioInfo,
} from './types/api';

type TabKey =
  | 'overview'
  | 'generate'
  | 'analytics'
  | 'evaluation'
  | 'datasets'
  | 'history';

const NAV_ITEMS: Array<{ key: TabKey; label: string; icon: React.ReactNode }> = [
  { key: 'overview', label: 'Overview', icon: <LayoutDashboard size={17} /> },
  { key: 'generate', label: 'Generate Data', icon: <Sparkles size={17} /> },
  { key: 'analytics', label: 'Traffic Analytics', icon: <Activity size={17} /> },
  { key: 'evaluation', label: 'Model Evaluation', icon: <BarChart3 size={17} /> },
  { key: 'datasets', label: 'Datasets', icon: <Database size={17} /> },
  { key: 'history', label: 'Generation History', icon: <History size={17} /> },
];

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<TabKey>('overview');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [scenarios, setScenarios] = useState<ScenarioInfo[]>([]);
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [jobs, setJobs] = useState<GenerationJob[]>([]);
  const [experiments, setExperiments] = useState<ExperimentsResponse | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setApiError(null);
    try {
      const [h, s, d, m, j, e] = await Promise.all([
        api.getHealth(),
        api.getScenarios(),
        api.getDatasets(),
        api.getMetrics(),
        api.getJobs(),
        api.getExperiments(),
      ]);
      setHealth(h);
      setScenarios(s);
      setDatasets(d);
      setMetrics(m);
      setJobs(j);
      setExperiments(e);
    } catch (err) {
      setApiError(
        err instanceof Error
          ? `Backend unreachable: ${err.message}`
          : 'Failed to connect to FastAPI backend.'
      );
    }
  }, []);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const currentLabel = NAV_ITEMS.find((n) => n.key === activeTab)?.label ?? 'Overview';

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">FS</div>
          <div>
            <div className="brand-title">FlowSynth AI</div>
            <div className="brand-sub">Synthetic Traffic Lab</div>
          </div>
        </div>

        <nav className="nav-list" aria-label="Dashboard Navigation">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.key}
              className={`nav-item ${activeTab === item.key ? 'active' : ''}`}
              onClick={() => setActiveTab(item.key)}
            >
              {item.icon}
              <span>{item.label}</span>
            </button>
          ))}
        </nav>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div>
            <h1 style={{ fontSize: 20 }}>{currentLabel}</h1>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <StatusBadge tone={health?.status === 'ok' ? 'green' : 'red'}>
              API: {health?.status === 'ok' ? 'Connected' : 'Disconnected'}
            </StatusBadge>
            <button className="btn btn-secondary" onClick={() => void loadAll()}>
              Sync
            </button>
          </div>
        </header>

        <main className="content">
          {apiError && <div className="alert-error">{apiError}</div>}

          {activeTab === 'overview' && (
            <OverviewPage
              health={health}
              scenarios={scenarios}
              datasets={datasets}
              metrics={metrics}
              jobs={jobs}
              onNavigate={setActiveTab}
            />
          )}
          {activeTab === 'generate' && (
            <GeneratePage
              scenarios={scenarios}
              onGenerated={() => {
                void loadAll();
              }}
            />
          )}
          {activeTab === 'analytics' && <TrafficAnalyticsPage datasets={datasets} />}
          {activeTab === 'evaluation' && (
            <ModelEvaluationPage metrics={metrics} experiments={experiments} />
          )}
          {activeTab === 'datasets' && (
            <DatasetsPage datasets={datasets} onRefresh={() => void loadAll()} />
          )}
          {activeTab === 'history' && (
            <GenerationHistoryPage jobs={jobs} onRefresh={() => void loadAll()} />
          )}
        </main>
      </div>
    </div>
  );
};
