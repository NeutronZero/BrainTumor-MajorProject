import type { AnalyzeResponse, ExplainResponse, HealthResponse } from './types';

const BASE_URL = '/api';

export async function checkHealth(): Promise<HealthResponse> {
  const res = await fetch(`${BASE_URL}/health`);
  if (!res.ok) {
    throw new Error(`Health check failed: HTTP ${res.status}`);
  }
  return res.json();
}

export async function analyzeImage(file: File | Blob): Promise<AnalyzeResponse> {
  const formData = new FormData();
  formData.append('file', file, file instanceof File ? file.name : 'upload.jpg');

  const res = await fetch(`${BASE_URL}/analyze`, {
    method: 'POST',
    body: formData,
  });

  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.detail || data.error || `HTTP ${res.status}`);
  }
  return data;
}

export async function explainImage(file: File | Blob): Promise<ExplainResponse> {
  const formData = new FormData();
  formData.append('file', file, file instanceof File ? file.name : 'upload.jpg');

  const res = await fetch(`${BASE_URL}/explain`, {
    method: 'POST',
    body: formData,
  });

  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.detail || data.error || `HTTP ${res.status}`);
  }
  return data;
}
