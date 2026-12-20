import type {
  AccountDeletionResponse,
  AskTextRequest,
  AskTextResponse,
  AskVoiceResponse,
  AuthSession,
  AuthStatus,
  LoginPasswordRequest,
  LoginPinRequest
} from "./types";

const API_BASE = (
  import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000"
).replace(/\/+$/, "");

export class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export function apiBaseUrl(): string {
  return API_BASE;
}

async function parseResponse<T>(response: Response): Promise<T> {
  const data: unknown = await response.json().catch(() => null);

  if (!response.ok) {
    const detail =
      data !== null &&
      typeof data === "object" &&
      "detail" in data &&
      typeof (data as { detail: unknown }).detail === "string"
        ? (data as { detail: string }).detail
        : `HTTP ${response.status}`;
    throw new ApiError(detail, response.status);
  }

  return data as T;
}

async function postJson<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body)
  });
  return parseResponse<T>(response);
}

async function postForm<T>(path: string, body: FormData): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    body
  });
  return parseResponse<T>(response);
}

export function loginPassword(
  payload: LoginPasswordRequest
): Promise<AuthSession> {
  return postJson<AuthSession>("/auth/login-password", payload);
}

export function loginPin(payload: LoginPinRequest): Promise<AuthSession> {
  return postJson<AuthSession>("/auth/login-pin", payload);
}

export function loginVoice(form: FormData): Promise<AuthSession> {
  return postForm<AuthSession>("/auth/login-voice", form);
}

export function enroll(form: FormData): Promise<AuthSession & { enrolled: boolean }> {
  return postForm<AuthSession & { enrolled: boolean }>("/auth/enroll", form);
}

export async function getSession(token: string): Promise<AuthStatus> {
  const response = await fetch(`${API_BASE}/auth/session`, {
    headers: { Authorization: `Bearer ${token}` }
  });
  return parseResponse<AuthStatus>(response);
}

export async function logout(token: string): Promise<void> {
  await fetch(`${API_BASE}/auth/logout`, {
    method: "POST",
    headers: { Authorization: `Bearer ${token}` }
  });
}

export async function deleteAccount(
  token: string
): Promise<AccountDeletionResponse> {
  const response = await fetch(`${API_BASE}/auth/account`, {
    method: "DELETE",
    headers: { Authorization: `Bearer ${token}` }
  });
  return parseResponse<AccountDeletionResponse>(response);
}

export async function askText(
  token: string,
  payload: AskTextRequest
): Promise<AskTextResponse> {
  const response = await fetch(`${API_BASE}/ask-text`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${token}`
    },
    body: JSON.stringify(payload)
  });

  return parseResponse<AskTextResponse>(response);
}

export async function askVoice(
  token: string,
  form: FormData
): Promise<AskVoiceResponse> {
  const response = await fetch(`${API_BASE}/ask`, {
    method: "POST",
    headers: { Authorization: `Bearer ${token}` },
    body: form
  });

  return parseResponse<AskVoiceResponse>(response);
}

function hasTraversalSegments(value: string): boolean {
  const path = value.split(/[?#]/, 1)[0];
  return path.split(/[\\/]/).some((segment) => {
    let decoded: string;
    try {
      decoded = decodeURIComponent(segment);
    } catch {
      return true;
    }
    return (
      decoded === "." ||
      decoded === ".." ||
      decoded.includes("/") ||
      decoded.includes("\\")
    );
  });
}

export function resolveAudioUrl(audioUrl: string | null | undefined): string | null {
  if (!audioUrl || hasTraversalSegments(audioUrl)) {
    return null;
  }

  try {
    const base = new URL(`${API_BASE || ""}/`, window.location.origin);
    if (base.protocol !== "http:" && base.protocol !== "https:") {
      return null;
    }

    const resolved = new URL(audioUrl, base);
    if (resolved.protocol !== "http:" && resolved.protocol !== "https:") {
      return null;
    }
    if (resolved.origin !== base.origin) {
      return null;
    }
    if (resolved.username || resolved.password) {
      return null;
    }
    if (!resolved.pathname.startsWith("/audio/")) {
      return null;
    }

    const encodedName = resolved.pathname.slice("/audio/".length);
    if (!encodedName || encodedName.includes("/")) {
      return null;
    }
    const name = decodeURIComponent(encodedName);
    if (
      !name ||
      name === "." ||
      name === ".." ||
      name.includes("/") ||
      name.includes("\\") ||
      name.includes("\0")
    ) {
      return null;
    }

    return resolved.href;
  } catch {
    return null;
  }
}
