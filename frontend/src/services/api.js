import * as local from "./localHistory";

const API_BASE_URL = import.meta.env.VITE_API_URL || "http://localhost:5000";

// random per-browser ID so each visitor only sees their own history
function getClientId() {
  try {
    let id = localStorage.getItem("fakedetect-client-id");
    if (!id) {
      id = crypto.randomUUID();
      localStorage.setItem("fakedetect-client-id", id);
    }
    return id;
  } catch {
    return "";
  }
}

const CLIENT_ID = getClientId();

function apiFetch(path, options = {}) {
  return fetch(`${API_BASE_URL}${path}`, {
    ...options,
    headers: { ...options.headers, "X-Client-ID": CLIENT_ID },
  });
}

class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

async function handleResponse(res) {
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body?.error) message = body.error;
    } catch {
      // not json, keep the default message
    }
    throw new ApiError(message, res.status);
  }
  return res;
}

async function withNetworkErrors(fn) {
  try {
    return await fn();
  } catch (err) {
    if (err instanceof ApiError) throw err;
    throw new ApiError(
      "Could not reach the detector. It may be waking up, so try again in a minute.",
      0
    );
  }
}

export function healthCheck() {
  return withNetworkErrors(async () => {
    const res = await apiFetch(`/api/health`);
    await handleResponse(res);
    return res.json();
  });
}

export function analyzeImage(file, { normalizeDomain = false } = {}) {
  return withNetworkErrors(async () => {
    const formData = new FormData();
    formData.append("image", file);
    if (normalizeDomain) formData.append("normalize_domain", "true");
    const res = await apiFetch(`/api/analyze`, {
      method: "POST",
      body: formData,
    });
    await handleResponse(res);
    const data = await res.json();
    await local.save(data, file).catch(() => {}); // storage may be blocked or full
    return data;
  });
}

export function generateReport({ file, analysisId }) {
  return withNetworkErrors(async () => {
    const formData = new FormData();
    if (analysisId) {
      formData.append("analysis_id", analysisId);
    } else if (file) {
      formData.append("image", file);
    }
    const res = await apiFetch(`/api/report`, {
      method: "POST",
      body: formData,
    });
    await handleResponse(res);
    const blob = await res.blob();
    return blob;
  });
}

export function downloadReportById(analysisId) {
  return withNetworkErrors(async () => {
    const res = await apiFetch(`/api/report/${analysisId}`);
    if (res.status === 404) {
      // the server restarted: build the report again from the saved picture
      const item = await local.get(analysisId);
      if (item?.file) return generateReport({ file: item.file });
    }
    await handleResponse(res);
    return res.blob();
  });
}

export const getHistory = (options) => local.list(options);
export const getDashboard = () => local.dashboard();

export async function getAnalysis(analysisId) {
  const item = await local.get(analysisId);
  if (!item) throw new ApiError("This analysis is no longer saved.", 404);
  return item.data;
}

export async function deleteAnalysis(analysisId) {
  await local.remove(analysisId);
  // also remove the server's copy; it may already be gone after a restart
  await apiFetch(`/api/history/${analysisId}`, { method: "DELETE" }).catch(() => {});
  return { deleted: true, analysis_id: analysisId };
}

export function getModelInfo() {
  return withNetworkErrors(async () => {
    const res = await apiFetch(`/api/model-info`);
    await handleResponse(res);
    return res.json();
  });
}

export function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export { ApiError, API_BASE_URL };

export async function stressTest(file) {
  const body = new FormData();
  body.append("image", file);
  const res = await apiFetch("/api/robustness", { method: "POST", body });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || "Stress test failed. Try again.");
  return data;
}
