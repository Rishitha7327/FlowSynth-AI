export type ScenarioName = 'normal' | 'congestion' | 'incident';

export interface HealthResponse {
  status: string;
  checkpoint_path: string;
  model_available: boolean;
  database_path: string;
  database_ok: boolean;
}

export interface ScenarioInfo {
  name: ScenarioName;
  seed: number;
  description: string;
  sumocfg_path: string;
  output_filename: string;
  has_incident: boolean;
}

export interface StatisticalMetricRow {
  scenario: string;
  feature: string;
  real_mean: number;
  syn_mean: number;
  mean_diff: number;
  real_std: number;
  syn_std: number;
  real_median: number;
  syn_median: number;
  wasserstein: number;
  ks_stat: number;
  real_lag1_corr: number;
  syn_lag1_corr: number;
}

export interface TstrV2MetricRow {
  experiment: string;
  regime: string;
  n_train: number;
  gradient_updates: number;
  scenario: string;
  n_test: number;
  mae: number;
  rmse: number;
  r2: number;
}

export interface MetricsResponse {
  statistical_metrics: StatisticalMetricRow[];
  tstr_v2_metrics: TstrV2MetricRow[];
  statistical_source: string;
  tstr_v2_source: string;
}

export interface GenerateRequest {
  scenario: ScenarioName;
  num_sequences: number;
  seed: number;
}

export interface GenerationJob {
  job_id: string;
  scenario: string;
  num_sequences: number;
  status: string;
  created_at: string;
  output_file: string | null;
  dataset_name: string | null;
  row_count: number | null;
  error_message: string | null;
}

export interface DatasetInfo {
  dataset_name: string;
  category: 'real_baseline' | 'real_seeded' | 'synthetic' | string;
  relative_path: string;
  size_bytes: number;
  row_count: number;
}

export interface TrainingExperiment {
  name: string;
  relative_path: string;
  config: Record<string, unknown> | null;
  parameter_summary: Record<string, number> | null;
  training_duration_sec: number | null;
  best_val_moment_loss: number | null;
  final_joint: Record<string, number> | null;
}

export interface ExperimentsResponse {
  checkpoints: Array<{ name: string; relative_path: string; size_bytes: number }>;
  training_experiments: TrainingExperiment[];
  evaluation_reports: Array<{ name: string; relative_path: string; size_bytes: number }>;
}
