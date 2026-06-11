/**
 * GeoREE AI — API Layer
 * Centralized Axios-style fetch wrapper for all backend calls.
 */

const API_BASE = import.meta.env.VITE_API_URL || "http://localhost:8000/api/v1";

async function apiFetch(path, options = {}) {
  const url = `${API_BASE}${path}`;
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...options.headers },
    ...options,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `API error ${res.status}`);
  }
  return res.json();
}

/** POST /predict — single location prediction */
export async function predictLocation(payload) {
  return apiFetch("/predict", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

/** GET /feature-options — dropdown option lists */
export async function getFeatureOptions() {
  return apiFetch("/feature-options");
}

/** POST /batch-predict — CSV file upload */
export async function batchPredict(file) {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_BASE}/batch-predict`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `Batch API error ${res.status}`);
  }
  return res.json();
}

/** GET /batch-predict/template — CSV column template */
export function getBatchTemplateUrl() {
  return `${API_BASE}/batch-predict/template`;
}

/** GET /health */
export async function checkHealth() {
  return apiFetch("/health");
}
