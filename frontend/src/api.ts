import type { AskTextRequest, AskTextResponse } from "./types";

const API_BASE = (
  import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000"
).replace(/\/+$/, "");

export function apiBaseUrl(): string {
  return API_BASE;
}

export async function askText(
  payload: AskTextRequest
): Promise<AskTextResponse> {
  const response = await fetch(`${API_BASE}/ask-text`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });

  const data: unknown = await response.json().catch(() => null);

  if (!response.ok) {
    const detail =
      data !== null &&
      typeof data === "object" &&
      "detail" in data &&
      typeof (data as { detail: unknown }).detail === "string"
        ? (data as { detail: string }).detail
        : `HTTP ${response.status}`;
    throw new Error(detail);
  }

  return data as AskTextResponse;
}
