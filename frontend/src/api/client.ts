import type {
  DatasetInfo,
  ExperimentsResponse,
  GenerateRequest,
  GenerationJob,
  HealthResponse,
  MetricsResponse,
  ScenarioInfo,
} from '../types/api';

export const API_BASE_URL =
  (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? 'http://localhost:8000';

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, init);
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const body = (await response.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // keep status text
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export const api = {
  getHealth: () => requestJson<HealthResponse>('/health'),
  getScenarios: () =>
    requestJson<{ scenarios: ScenarioInfo[] }>('/scenarios').then((r) => r.scenarios),
  getMetrics: () => requestJson<MetricsResponse>('/metrics'),
  getDatasets: () =>
    requestJson<{ datasets: DatasetInfo[] }>('/datasets').then((r) => r.datasets),
  getJobs: () => requestJson<GenerationJob[]>('/jobs'),
  getExperiments: () => requestJson<ExperimentsResponse>('/experiments'),
  generateSynthetic: (payload: GenerateRequest) =>
    requestJson<GenerationJob>('/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  downloadUrl: (datasetName: string) =>
    `${API_BASE_URL}/datasets/${encodeURIComponent(datasetName)}/download`,
  fetchDatasetCsv: async (datasetName: string): Promise<string> => {
    const response = await fetch(
      `${API_BASE_URL}/datasets/${encodeURIComponent(datasetName)}/download`
    );
    if (!response.ok) {
      throw new Error(`Failed to download ${datasetName} (HTTP ${response.status})`);
    }
    return response.text();
  },
};
