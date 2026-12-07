import { useState } from "react";
import type { FormEvent, KeyboardEvent } from "react";
import { apiBaseUrl, askText } from "./api";
import type {
  AskTextResponse,
  ChatMessage,
  Confirmation,
  PendingAction
} from "./types";

const SPEAKERS = ["user_001", "user_002"] as const;

const PRIORITY_LABELS: Record<string, string> = {
  low: "کم",
  medium: "متوسط",
  high: "بالا",
  urgent: "فوری"
};

const SUGGESTIONS = [
  "موجودی حساب من چقدر است؟",
  "شرایط بازپرداخت وجه چیست؟",
  "تیکت‌های من را نشان بده",
  "برای قطعی صدا یک تیکت با اولویت بالا ثبت کن"
];

function createId(): string {
  return crypto.randomUUID();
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
  const [speakerId, setSpeakerId] = useState<string>(SPEAKERS[0]);
  const [sessionId, setSessionId] = useState<string>(createId);
  const [debugMode, setDebugMode] = useState(false);
  const [isVerified, setIsVerified] = useState(true);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);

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
    if (!query || sending) {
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
      const response = await askText({
        query,
        speaker_id: speakerId,
        session_id: sessionId,
        is_verified: isVerified,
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
      setError(message);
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

  function handleSpeakerChange(nextSpeaker: string): void {
    setSpeakerId(nextSpeaker);
    setSessionId(createId());
    setMessages([]);
    setError(null);
  }

  function cancelConfirmation(messageId: string): void {
    updateMessage(messageId, { confirmation: undefined });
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
          <label className="field">
            <span>کاربر</span>
            <select
              value={speakerId}
              onChange={(event) => handleSpeakerChange(event.target.value)}
              disabled={sending}
            >
              {SPEAKERS.map((speaker) => (
                <option key={speaker} value={speaker}>
                  {speaker}
                </option>
              ))}
            </select>
          </label>

          <label className="debug-toggle" title="نمایش مسیر، ابزارها و زمان پاسخ">
            <input
              type="checkbox"
              checked={debugMode}
              onChange={(event) => setDebugMode(event.target.checked)}
            />
            <span>حالت دیباگ</span>
          </label>
        </div>
      </header>

      {debugMode && (
        <section className="debug-panel" aria-label="تنظیمات دیباگ">
          <label className="field inline">
            <input
              type="checkbox"
              checked={isVerified}
              onChange={(event) => setIsVerified(event.target.checked)}
            />
            <span>هویت تأییدشده (is_verified)</span>
          </label>
          <span className="debug-meta" dir="ltr">
            API: {apiBaseUrl()}
          </span>
          <span className="debug-meta" dir="ltr">
            session: {sessionId.slice(0, 8)}…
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
