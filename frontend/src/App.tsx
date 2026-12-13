import { useEffect, useState } from "react";
import type { FormEvent, KeyboardEvent } from "react";
import {
  ApiError,
  apiBaseUrl,
  askText,
  deleteAccount,
  enroll,
  getSession,
  loginPassword,
  loginPin,
  loginVoice,
  logout
} from "./api";
import type {
  AskTextResponse,
  AuthSession,
  ChatMessage,
  Confirmation,
  PendingAction
} from "./types";

const SPEAKERS = ["user_001", "user_002"] as const;
const DEVICE_STORAGE_KEY = "verispeak_device_id";
const TOKEN_STORAGE_KEY = "verispeak_access_token";

const PRIORITY_LABELS: Record<string, string> = {
  low: "کم",
  medium: "متوسط",
  high: "بالا",
  urgent: "فوری"
};

const AUTH_MODE_LABELS = {
  password: "گذرواژه",
  pin: "رمز چهاررقمی",
  voice: "صدا",
  enrollment: "ثبت‌نام"
} as const;

const SUGGESTIONS = [
  "موجودی حساب من چقدر است؟",
  "شرایط بازپرداخت وجه چیست؟",
  "تیکت‌های من را نشان بده",
  "برای قطعی صدا یک تیکت با اولویت بالا ثبت کن"
];

export function createId(): string {
  return crypto.randomUUID();
}

function getOrCreateDeviceId(): string {
  const existing = localStorage.getItem(DEVICE_STORAGE_KEY);
  if (existing) {
    return existing;
  }
  const created = crypto.randomUUID();
  localStorage.setItem(DEVICE_STORAGE_KEY, created);
  return created;
}

function ConfirmationCard({
  confirmation,
  disabled,
  onConfirm,
  onCancel
}: {
  confirmation: Confirmation;
  disabled: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  const action: PendingAction = confirmation.pendingAction;
  return (
    <div className="confirmation-card">
      <p>
        ثبت تیکت با موضوع «{action.subject}» و اولویت «
        {PRIORITY_LABELS[action.priority] ?? action.priority}» تأیید می‌شود؟
      </p>
      <div className="confirmation-actions">
        <button type="button" onClick={onConfirm} disabled={disabled}>
          تأیید و ثبت تیکت
        </button>
        <button
          type="button"
          className="secondary"
          onClick={onCancel}
          disabled={disabled}
        >
          لغو
        </button>
      </div>
    </div>
  );
}

function DebugBadges({ response }: { response: AskTextResponse }) {
  return (
    <div className="debug-badges" dir="ltr">
      <span className="badge route">route: {response.route_used}</span>
      <span className="badge">
        tools: {response.tools_called.length ? response.tools_called.join(", ") : "—"}
      </span>
      <span className="badge">
        sources: {response.sources.length ? response.sources.join(", ") : "—"}
      </span>
      <span className="badge latency">{response.latency_ms.toFixed(0)} ms</span>
    </div>
  );
}

export default function App() {
  const [deviceId] = useState<string>(getOrCreateDeviceId);
  const [auth, setAuth] = useState<AuthSession | null>(null);
  const [authChecking, setAuthChecking] = useState(true);
  const [authMode, setAuthMode] = useState<keyof typeof AUTH_MODE_LABELS>(
    "password"
  );
  const [authView, setAuthView] = useState<"login" | "enroll">("login");
  const [authSpeaker, setAuthSpeaker] = useState<string>(SPEAKERS[0]);
  const [password, setPassword] = useState("");
  const [pin, setPin] = useState("");
  const [voiceFile, setVoiceFile] = useState<File | null>(null);
  const [authError, setAuthError] = useState<string | null>(null);
  const [authNotice, setAuthNotice] = useState<string | null>(null);
  const [authLoading, setAuthLoading] = useState(false);

  const [sessionId, setSessionId] = useState<string>(createId);
  const [debugMode, setDebugMode] = useState(false);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deletingAccount, setDeletingAccount] = useState(false);

  useEffect(() => {
    const stored = sessionStorage.getItem(TOKEN_STORAGE_KEY);
    if (!stored) {
      setAuthChecking(false);
      return;
    }
    let active = true;
    getSession(stored)
      .then((status) => {
        if (!active) {
          return;
        }
        setAuth({
          access_token: stored,
          token_type: "bearer",
          speaker_id: status.speaker_id,
          is_verified: status.is_verified,
          auth_method: status.auth_method,
          device_id: status.device_id,
          expires_at: status.expires_at
        });
      })
      .catch(() => {
        sessionStorage.removeItem(TOKEN_STORAGE_KEY);
      })
      .finally(() => {
        if (active) {
          setAuthChecking(false);
        }
      });
    return () => {
      active = false;
    };
  }, []);

  function completeAuthentication(nextAuth: AuthSession): void {
    sessionStorage.setItem(TOKEN_STORAGE_KEY, nextAuth.access_token);
    setAuth(nextAuth);
    setAuthError(null);
    setAuthNotice(null);
    setPassword("");
    setPin("");
    setVoiceFile(null);
    setMessages([]);
    setError(null);
    setConfirmDelete(false);
    setSessionId(createId());
  }

  function clearAuthentication(): void {
    sessionStorage.removeItem(TOKEN_STORAGE_KEY);
    setAuth(null);
    setAuthView("login");
    setMessages([]);
    setInput("");
    setError(null);
    setConfirmDelete(false);
  }

  async function handleLogout(): Promise<void> {
    const token = auth?.access_token;
    clearAuthentication();
    if (token) {
      await logout(token).catch(() => undefined);
    }
  }

  async function handleDeleteAccount(): Promise<void> {
    if (!auth || deletingAccount) {
      return;
    }
    setDeletingAccount(true);
    setError(null);
    try {
      const result = await deleteAccount(auth.access_token);
      clearAuthentication();
      setAuthNotice(result.message);
    } catch (caught) {
      const message =
        caught instanceof Error ? caught.message : "حذف حساب کاربری انجام نشد.";
      if (caught instanceof ApiError && caught.status === 401) {
        clearAuthentication();
        setAuthError(message);
      } else {
        setError(message);
      }
    } finally {
      setDeletingAccount(false);
      setConfirmDelete(false);
    }
  }

  async function handleAuthSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    if (authLoading) {
      return;
    }
    setAuthError(null);
    setAuthNotice(null);
    setAuthLoading(true);

    try {
      let nextAuth: AuthSession;
      if (authMode === "password") {
        nextAuth = await loginPassword({
          speaker_id: authSpeaker,
          password,
          device_id: deviceId
        });
      } else if (authMode === "pin") {
        nextAuth = await loginPin({
          speaker_id: authSpeaker,
          pin,
          device_id: deviceId
        });
      } else {
        if (!voiceFile) {
          throw new Error("برای ورود صوتی یک فایل صوتی انتخاب کنید.");
        }
        const form = new FormData();
        form.append("speaker_id", authSpeaker);
        form.append("voice_sample", voiceFile);
        form.append("device_id", deviceId);
        nextAuth = await loginVoice(form);
      }
      completeAuthentication(nextAuth);
    } catch (caught) {
      setAuthError(
        caught instanceof Error ? caught.message : "ورود ناموفق بود."
      );
    } finally {
      setAuthLoading(false);
    }
  }

  async function handleEnrollSubmit(
    event: FormEvent<HTMLFormElement>
  ): Promise<void> {
    event.preventDefault();
    if (authLoading) {
      return;
    }
    setAuthError(null);
    setAuthNotice(null);

    if (password.length < 4) {
      setAuthError("گذرواژه باید دست‌کم ۴ کاراکتر باشد.");
      return;
    }
    if (!/^\d{4}$/.test(pin)) {
      setAuthError("رمز باید دقیقاً چهار رقم باشد.");
      return;
    }
    if (!voiceFile) {
      setAuthError("برای ثبت‌نام یک نمونه صوتی انتخاب کنید.");
      return;
    }

    setAuthLoading(true);
    try {
      const form = new FormData();
      form.append("speaker_id", authSpeaker);
      form.append("password", password);
      form.append("pin", pin);
      form.append("voice_sample", voiceFile);
      const nextAuth = await enroll(form);
      completeAuthentication(nextAuth);
    } catch (caught) {
      setAuthError(
        caught instanceof Error ? caught.message : "ثبت‌نام ناموفق بود."
      );
    } finally {
      setAuthLoading(false);
    }
  }

  function updateMessage(id: string, patch: Partial<ChatMessage>): void {
    setMessages((current) =>
      current.map((message) =>
        message.id === id ? { ...message, ...patch } : message
      )
    );
  }

  async function send(
    rawQuery: string,
    options?: { confirmation?: Confirmation }
  ): Promise<void> {
    const query = rawQuery.trim();
    if (!query || sending || !auth) {
      return;
    }

    const assistantId = createId();
    const userMessage: ChatMessage = {
      id: createId(),
      role: "user",
      text: options?.confirmation ? "تأیید ثبت تیکت" : query
    };
    const assistantMessage: ChatMessage = {
      id: assistantId,
      role: "assistant",
      text: "",
      pending: true
    };

    setError(null);
    setSending(true);
    setInput("");
    setMessages((current) => [...current, userMessage, assistantMessage]);

    try {
      const response = await askText(auth.access_token, {
        query,
        session_id: sessionId,
        confirm_action: Boolean(options?.confirmation),
        idempotency_key:
          options?.confirmation?.pendingAction.idempotency_key ?? null
      });

      const confirmation: Confirmation | undefined =
        response.confirmation_required && response.pending_action
          ? { query, pendingAction: response.pending_action }
          : undefined;

      updateMessage(assistantId, {
        text: response.answer,
        pending: false,
        response,
        confirmation
      });
    } catch (caught) {
      const message =
        caught instanceof Error ? caught.message : "خطای نامشخص در ارتباط با سرور";
      updateMessage(assistantId, {
        text: `درخواست انجام نشد: ${message}`,
        pending: false
      });
      if (caught instanceof ApiError && caught.status === 401) {
        clearAuthentication();
        setAuthError(message);
      } else {
        setError(message);
      }
    } finally {
      setSending(false);
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault();
    void send(input);
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>): void {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void send(input);
    }
  }

  function cancelConfirmation(messageId: string): void {
    updateMessage(messageId, { confirmation: undefined });
  }

  if (authChecking) {
    return (
      <div className="auth-shell">
        <div className="auth-card">
          <div className="auth-brand">
            <div className="brand-mark">و</div>
            <div>
              <h1>وری‌اسپیک</h1>
              <p>در حال بررسی نشست…</p>
            </div>
          </div>
        </div>
      </div>
    );
  }

  if (!auth) {
    const demoVisible = import.meta.env.MODE !== "production";
    return (
      <div className="auth-shell">
        <div className="auth-card">
          <div className="auth-brand">
            <div className="brand-mark">و</div>
            <div>
              <h1>وری‌اسپیک</h1>
              <p>دستیار امن فارسی با احراز هویت چندعاملی</p>
            </div>
          </div>

          {authNotice && (
            <div className="auth-notice" role="status">
              {authNotice}
            </div>
          )}

          <div className="auth-tabs" role="tablist" aria-label="روش ورود">
            {(["password", "pin", "voice"] as const).map((mode) => (
              <button
                key={mode}
                type="button"
                role="tab"
                aria-selected={authMode === mode}
                className={authMode === mode ? "active" : ""}
                onClick={() => {
                  setAuthMode(mode);
                  setAuthError(null);
                }}
                disabled={authLoading}
              >
                {AUTH_MODE_LABELS[mode]}
              </button>
            ))}
          </div>

          {authView === "login" ? (
            <form className="auth-form" onSubmit={handleAuthSubmit}>
              <label className="auth-field">
                <span>شناسه کاربری</span>
                <input
                  type="text"
                  value={authSpeaker}
                  onChange={(event) => setAuthSpeaker(event.target.value)}
                  list="verispeak-demo-speakers"
                  pattern="[A-Za-z0-9_-]+"
                  required
                  disabled={authLoading}
                />
                <datalist id="verispeak-demo-speakers">
                  {SPEAKERS.map((speaker) => (
                    <option key={speaker} value={speaker} />
                  ))}
                </datalist>
              </label>

              {authMode === "password" && (
                <label className="auth-field">
                  <span>گذرواژه</span>
                  <input
                    type="password"
                    value={password}
                    onChange={(event) => setPassword(event.target.value)}
                    autoComplete="current-password"
                    minLength={4}
                    required
                    disabled={authLoading}
                  />
                </label>
              )}

              {authMode === "pin" && (
                <label className="auth-field">
                  <span>رمز چهاررقمی</span>
                  <input
                    type="password"
                    inputMode="numeric"
                    pattern="\d{4}"
                    maxLength={4}
                    value={pin}
                    onChange={(event) => setPin(event.target.value)}
                    autoComplete="one-time-code"
                    required
                    disabled={authLoading}
                  />
                  <small>رمز فقط روی دستگاهی کار می‌کند که با گذرواژه تأیید شده باشد.</small>
                </label>
              )}

              {authMode === "voice" && (
                <label className="auth-field">
                  <span>نمونه صوتی</span>
                  <input
                    type="file"
                    accept="audio/*"
                    onChange={(event) =>
                      setVoiceFile(event.target.files?.[0] ?? null)
                    }
                    required
                    disabled={authLoading}
                  />
                </label>
              )}

              {authError && <div className="auth-error" role="alert">{authError}</div>}

              <button className="auth-submit" type="submit" disabled={authLoading}>
                {authLoading ? "در حال بررسی…" : "ورود"}
              </button>

              <button
                type="button"
                className="link-button"
                onClick={() => {
                  setAuthView("enroll");
                  if (SPEAKERS.some((speaker) => speaker === authSpeaker)) {
                    setAuthSpeaker("user_003");
                  }
                  setAuthError(null);
                }}
                disabled={authLoading}
              >
                ثبت‌نام / ثبت هویت صوتی تازه
              </button>
            </form>
          ) : (
            <form className="auth-form" onSubmit={handleEnrollSubmit}>
              <label className="auth-field">
                <span>شناسه کاربری</span>
                <input
                  type="text"
                  value={authSpeaker}
                  onChange={(event) => setAuthSpeaker(event.target.value)}
                  placeholder="user_003"
                  pattern="[A-Za-z0-9_-]+"
                  required
                  disabled={authLoading}
                />
              </label>
              <label className="auth-field">
                <span>گذرواژه (حداقل ۴ کاراکتر)</span>
                <input
                  type="password"
                  value={password}
                  onChange={(event) => setPassword(event.target.value)}
                  autoComplete="new-password"
                  minLength={4}
                  required
                  disabled={authLoading}
                />
              </label>
              <label className="auth-field">
                <span>رمز چهاررقمی</span>
                <input
                  type="password"
                  inputMode="numeric"
                  pattern="\d{4}"
                  maxLength={4}
                  value={pin}
                  onChange={(event) => setPin(event.target.value)}
                  required
                  disabled={authLoading}
                />
              </label>
              <label className="auth-field">
                <span>نمونه صوتی</span>
                <input
                  type="file"
                  accept="audio/*"
                  onChange={(event) =>
                    setVoiceFile(event.target.files?.[0] ?? null)
                  }
                  required
                  disabled={authLoading}
                />
              </label>

              {authError && <div className="auth-error" role="alert">{authError}</div>}

              <button className="auth-submit" type="submit" disabled={authLoading}>
                {authLoading ? "در حال ثبت…" : "ثبت‌نام و ورود"}
              </button>

              <button
                type="button"
                className="link-button"
                onClick={() => {
                  setAuthView("login");
                  if (!SPEAKERS.some((speaker) => speaker === authSpeaker)) {
                    setAuthSpeaker(SPEAKERS[0]);
                  }
                  setAuthError(null);
                }}
                disabled={authLoading}
              >
                بازگشت به ورود
              </button>
            </form>
          )}

          {demoVisible && (
            <div className="demo-hint" dir="rtl">
              <strong>حساب‌های نمایشی (فقط محیط توسعه)</strong>
              <span>user_001 / demo1234 / PIN: 1234</span>
              <span>user_002 / demo5678 / PIN: 5678</span>
            </div>
          )}

          <div className="device-note" dir="ltr">
            device: {deviceId.slice(0, 8)}…
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">و</div>
          <div>
            <h1>وری‌اسپیک</h1>
            <p>دستیار امن فارسی</p>
          </div>
        </div>

        <div className="topbar-actions">
          <div className="auth-user">
            <span>{auth.speaker_id}</span>
            <small>{AUTH_MODE_LABELS[auth.auth_method] ?? auth.auth_method}</small>
          </div>

          <label className="debug-toggle" title="نمایش مسیر، ابزارها و زمان پاسخ">
            <input
              type="checkbox"
              checked={debugMode}
              onChange={(event) => setDebugMode(event.target.checked)}
            />
            <span>حالت دیباگ</span>
          </label>

          <button
            type="button"
            className="logout-button"
            onClick={() => void handleLogout()}
            disabled={sending || deletingAccount}
          >
            خروج
          </button>

          {confirmDelete ? (
            <div
              className="delete-confirm"
              role="alertdialog"
              aria-label="تأیید حذف حساب کاربری"
            >
              <span>حساب و داده‌های صوتی حذف شوند؟</span>
              <button
                type="button"
                className="danger"
                onClick={() => void handleDeleteAccount()}
                disabled={deletingAccount}
              >
                {deletingAccount ? "در حال حذف…" : "تأیید حذف"}
              </button>
              <button
                type="button"
                className="secondary"
                onClick={() => setConfirmDelete(false)}
                disabled={deletingAccount}
              >
                لغو
              </button>
            </div>
          ) : (
            <button
              type="button"
              className="delete-account-button"
              onClick={() => setConfirmDelete(true)}
              disabled={sending || deletingAccount}
            >
              حذف حساب کاربری
            </button>
          )}
        </div>
      </header>

      {debugMode && (
        <section className="debug-panel" aria-label="تنظیمات دیباگ">
          <span className="debug-meta" dir="ltr">
            API: {apiBaseUrl()}
          </span>
          <span className="debug-meta" dir="ltr">
            session: {sessionId.slice(0, 8)}…
          </span>
          <span className="debug-meta" dir="ltr">
            auth: {auth.auth_method} / verified={String(auth.is_verified)}
          </span>
          <span className="debug-meta" dir="ltr">
            device: {deviceId.slice(0, 8)}…
          </span>
        </section>
      )}

      <main className="chat" aria-live="polite">
        {messages.length === 0 && (
          <div className="empty-state">
            <h2>چطور می‌توانم کمک کنم؟</h2>
            <p>
              دربارهٔ حساب، تیکت‌ها، سیاست‌های بازپرداخت یا امنیت وری‌اسپیک
              بپرسید.
            </p>
            <div className="suggestions">
              {SUGGESTIONS.map((suggestion) => (
                <button
                  type="button"
                  key={suggestion}
                  onClick={() => void send(suggestion)}
                  disabled={sending}
                >
                  {suggestion}
                </button>
              ))}
            </div>
          </div>
        )}

        {messages.map((message) => (
          <div
            key={message.id}
            className={`message-row ${message.role}`}
          >
            <div className="message-stack">
              <div className="bubble">
                {message.pending ? (
                  <span className="typing" aria-label="در حال پردازش">
                    <i />
                    <i />
                    <i />
                  </span>
                ) : (
                  <p>{message.text}</p>
                )}

                {message.confirmation && (
                  <ConfirmationCard
                    confirmation={message.confirmation}
                    disabled={sending}
                    onConfirm={() =>
                      void send(message.confirmation!.query, {
                        confirmation: message.confirmation
                      })
                    }
                    onCancel={() => cancelConfirmation(message.id)}
                  />
                )}
              </div>

              {debugMode && message.role === "assistant" && message.response && (
                <DebugBadges response={message.response} />
              )}
            </div>
          </div>
        ))}
      </main>

      <form className="composer" onSubmit={handleSubmit}>
        <textarea
          value={input}
          onChange={(event) => setInput(event.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="پرسش خود را بنویسید…"
          rows={1}
          maxLength={4000}
          disabled={sending}
        />
        <button type="submit" disabled={sending || !input.trim()}>
          {sending ? "در حال ارسال…" : "ارسال"}
        </button>
      </form>

      {error && (
        <div className="error-bar" role="alert">
          {error}
        </div>
      )}

      <footer className="footer">
        پاسخ‌ها از دانش‌نامهٔ رسمی و سامانهٔ حساب/تیکت وری‌اسپیک می‌آیند.
        {debugMode && " حالت دیباگ روشن است."}
      </footer>
    </div>
  );
}
