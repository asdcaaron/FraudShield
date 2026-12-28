// Thin API client for the FraudShield backend.
//
// The Vite dev server proxies /api -> the FastAPI service, so relative paths
// work in development; VITE_API_URL overrides for production builds.
//
// The JWT is kept in module-level memory only — never written to localStorage
// or a cookie — so it cannot be exfiltrated by XSS.

const BASE = "/api";

let _token: string | null = null;

export function setToken(token: string | null): void {
  _token = token;
}

export function clearToken(): void {
  _token = null;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...(init?.headers as Record<string, string> ?? {}),
  };
  if (_token) {
    headers["Authorization"] = `Bearer ${_token}`;
  }
  const resp = await fetch(`${BASE}${path}`, { ...init, headers });
  if (resp.status === 401) {
    // Token expired or revoked — clear it so the app falls back to login.
    _token = null;
    throw new AuthError(resp.status, await resp.text());
  }
  if (!resp.ok) {
    throw new Error(`${resp.status} ${resp.statusText}: ${await resp.text()}`);
  }
  return (await resp.json()) as T;
}

export class AuthError extends Error {
  constructor(public readonly status: number, detail: string) {
    super(detail);
    this.name = "AuthError";
  }
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  username: string;
  role: "analyst" | "admin";
  expires_in_minutes: number;
}

export async function login(username: string, password: string): Promise<TokenResponse> {
  const resp = await fetch(`${BASE}/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });
  if (!resp.ok) {
    const detail = await resp.text();
    throw new Error(resp.status === 401 ? "Invalid username or password." : detail);
  }
  const data = (await resp.json()) as TokenResponse;
  setToken(data.access_token);
  return data;
}

export function getStats() {
  return request<import("./types").Stats>("/stats");
}

export function listAlerts(params: Record<string, string | number>) {
  const qs = new URLSearchParams(
    Object.entries(params).map(([k, v]) => [k, String(v)]),
  ).toString();
  return request<{ items: import("./types").AlertListItem[] }>(`/alerts?${qs}`);
}

export function getAlert(id: number) {
  return request<import("./types").AlertDetail>(`/alerts/${id}`);
}

export function patchAlert(id: number, status: "Fraud" | "False Alarm", notes: string | null) {
  return request<import("./types").AlertDetail>(`/alerts/${id}`, {
    method: "PATCH",
    body: JSON.stringify({ status, notes }),
  });
}
