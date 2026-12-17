import type {
  BenchmarksResponse,
  HealthResponse,
  PredictRequest,
  PredictResponse,
  TeamsResponse,
  UpcomingFixturesResponse,
} from '../types/api';

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '');

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

async function requestJson<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers: {
      Accept: 'application/json',
      ...(options.body ? { 'Content-Type': 'application/json' } : {}),
      ...(options.headers ?? {}),
    },
  });

  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const body = (await response.json()) as { detail?: string | Array<{ msg?: string }> };
      if (typeof body.detail === 'string') {
        detail = body.detail;
      } else if (Array.isArray(body.detail) && body.detail[0]?.msg) {
        detail = body.detail[0].msg;
      }
    } catch {
      // Keep generic error detail when response body is not JSON
    }
    throw new ApiError(detail, response.status);
  }

  return (await response.json()) as T;
}

export function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/api/health', { method: 'GET', signal });
}

export function fetchTeams(signal?: AbortSignal): Promise<TeamsResponse> {
  return requestJson<TeamsResponse>('/api/teams', { method: 'GET', signal });
}

export function fetchBenchmarks(signal?: AbortSignal): Promise<BenchmarksResponse> {
  return requestJson<BenchmarksResponse>('/api/benchmarks', { method: 'GET', signal });
}

export function fetchUpcomingFixtures(
  signal?: AbortSignal,
): Promise<UpcomingFixturesResponse> {
  return requestJson<UpcomingFixturesResponse>('/api/upcoming-fixtures', {
    method: 'GET',
    signal,
  });
}

export function postPredict(
  payload: PredictRequest,
  signal?: AbortSignal,
): Promise<PredictResponse> {
  return requestJson<PredictResponse>('/api/predict', {
    method: 'POST',
    body: JSON.stringify(payload),
    signal,
  });
}
