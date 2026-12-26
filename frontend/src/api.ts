const BASE = import.meta.env.VITE_API_BASE ?? "";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? `${res.status} ${res.statusText}`);
  }
  return res.json() as Promise<T>;
}

export interface ModelInfo {
  id: string;
  name: string;
  algorithm: string;
  warehouse: string;
  state_size: number;
  success_rate: number | null;
  mean_steps: number | null;
  checkpoint?: string;
  parameters?: number;
  trained_with?: string;
}

export interface Snapshot {
  id: string;
  model_id: string;
  warehouse: string;
  layout_seed: number;
  width: number;
  height: number;
  shelves: number[][];
  robot: number[];
  pickup: number[];
  drop: number[];
  charger: number[] | null;
  carrying: boolean;
  battery: number | null;
  steps: number;
  collisions: number;
  total_reward: number;
  done: boolean;
  delivered: boolean;
  event: string;
  last_action: string | null;
  q_values: number[];
  action_names: string[];
  planned_path: number[][] | null;
  executed_path: number[][];
  playing: boolean;
  safety: {
    enabled: boolean;
    interventions: number;
    in_loop: boolean;
    battery: {
      steps_of_battery_left: number;
      can_reach_charger: boolean;
      can_complete_delivery: boolean;
      delivery_steps_needed: number | null;
    } | null;
  };
}

export const api = {
  health: () => request<{ status: string }>("/api/health"),
  models: () => request<{ models: ModelInfo[] }>("/api/models"),
  summary: () => request<any>("/api/analytics/summary"),
  createSimulation: (body: Record<string, unknown>) =>
    request<Snapshot>("/api/simulation/create", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  resetSimulation: (id: string, body: Record<string, unknown>) =>
    request<Snapshot>(`/api/simulation/${id}/reset`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
  stepSimulation: (id: string) =>
    request<Snapshot>(`/api/simulation/${id}/step`, { method: "POST" }),
  pathPlanning: (layoutSeed = 336, seed = 50000) =>
    request<any>(
      `/api/path-planning/compare?layout_seed=${layoutSeed}&seed=${seed}`,
    ),
  experiments: () => request<{ experiments: any[] }>("/api/experiments"),
  startTraining: (episodes: number, seed = 336) =>
    request<{ run_id: string; status: string }>("/api/training/start", {
      method: "POST",
      body: JSON.stringify({ episodes, seed, domain_randomization: true }),
    }),
  trainingStatus: (runId: string) =>
    request<any>(`/api/training/${runId}`),
  trainingControl: (runId: string, action: "pause" | "resume" | "cancel") =>
    request<any>(`/api/training/${runId}/${action}`, { method: "POST" }),
  startEvaluation: (modelId: string, suite: string) =>
    request<any>("/api/evaluation/start", {
      method: "POST",
      body: JSON.stringify({ model_id: modelId, suite }),
    }),
  evaluationStatus: (id: string) => request<any>(`/api/evaluation/${id}`),
};
