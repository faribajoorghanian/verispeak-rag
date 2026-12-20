const TARGET_SAMPLE_RATE = 16000;
const PROCESSOR_BUFFER = 4096;
const TICK_INTERVAL_MS = 200;

const MAX_RECORDING_BYTES = 4 * 1024 * 1024;

export class RecorderError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "RecorderError";
  }
}

export interface VoiceRecorderHandle {
  stop(): void;
  cancel(): void;
}

export interface StartRecordingOptions {
  maxDurationSec?: number;
  onTick?: (elapsedSec: number, remainingSec: number) => void;
  onComplete: (file: File) => void;
  onError?: (message: string) => void;
}

export function isRecordingSupported(): boolean {
  return (
    typeof navigator !== "undefined" &&
    typeof navigator.mediaDevices?.getUserMedia === "function" &&
    typeof window.AudioContext === "function"
  );
}

export function formatSeconds(value: number): string {
  const total = Math.max(0, Math.ceil(value));
  const minutes = Math.floor(total / 60);
  const seconds = total % 60;
  return minutes > 0 ? `${minutes}:${String(seconds).padStart(2, "0")}` : `${seconds} ثانیه`;
}

function microphoneErrorMessage(error: unknown): string {
  const name = error instanceof DOMException ? error.name : "";
  switch (name) {
    case "NotAllowedError":
    case "PermissionDeniedError":
      return "دسترسی به میکروفون داده نشد. اجازهٔ دسترسی را در تنظیمات مرورگر فعال کنید.";
    case "NotFoundError":
    case "DevicesNotFoundError":
      return "میکروفونی یافت نشد. یک میکروفون متصل کنید.";
    case "NotReadableError":
    case "TrackStartError":
      return "میکروفون در دسترس نیست یا برنامهٔ دیگری از آن استفاده می‌کند.";
    case "OverconstrainedError":
      return "میکروفون با تنظیمات موردنیاز سازگار نیست.";
    case "SecurityError":
      return "ضبط صدا فقط روی HTTPS یا localhost فعال است.";
    default:
      return "شروع ضبط صدا ممکن نشد.";
  }
}

export async function startVoiceRecording(
  options: StartRecordingOptions
): Promise<VoiceRecorderHandle> {
  const { maxDurationSec = 30, onTick, onComplete, onError } = options;

  if (!isRecordingSupported()) {
    throw new RecorderError("مرورگر شما از ضبط صدا پشتیبانی نمی‌کند.");
  }

  let stream: MediaStream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true
      }
    });
  } catch (error) {
    throw new RecorderError(microphoneErrorMessage(error));
  }

  const context = new AudioContext();
  if (typeof context.createScriptProcessor !== "function") {
    stream.getTracks().forEach((track) => track.stop());
    void context.close().catch(() => undefined);
    throw new RecorderError("مرورگر شما از ضبط صدا پشتیبانی نمی‌کند.");
  }
  const sampleRate = context.sampleRate;
  const source = context.createMediaStreamSource(stream);
  const processor = context.createScriptProcessor(PROCESSOR_BUFFER, 1, 1);
  const silent = context.createGain();
  silent.gain.value = 0;

  const chunks: Float32Array[] = [];
  let frameCount = 0;
  let finished = false;
  let lastTick = 0;

  function cleanup(): void {
    processor.onaudioprocess = null;
    try {
      processor.disconnect();
    } catch {
      /* already disconnected */
    }
    try {
      source.disconnect();
    } catch {
      /* already disconnected */
    }
    try {
      silent.disconnect();
    } catch {
      /* already disconnected */
    }
    stream.getTracks().forEach((track) => track.stop());
    void context.close().catch(() => undefined);
  }

  async function finalize(cancelled: boolean): Promise<void> {
    if (finished) {
      return;
    }
    finished = true;
    cleanup();

    if (cancelled) {
      return;
    }

    try {
      const blob = await encodeWav(chunks, sampleRate);
      if (blob.size > MAX_RECORDING_BYTES) {
        throw new RecorderError("حجم صدای ضبط‌شده بیش از حد مجاز است.");
      }
      const file = new File([blob], `voice-${Date.now()}.wav`, {
        type: "audio/wav"
      });
      onComplete(file);
    } catch (error) {
      onError?.(
        error instanceof Error ? error.message : "پردازش صدای ضبط‌شده ناموفق بود."
      );
    }
  }

  processor.onaudioprocess = (event) => {
    if (finished) {
      return;
    }
    const input = event.inputBuffer;
    const channels = input.numberOfChannels;
    const mono = new Float32Array(input.length);
    for (let channel = 0; channel < channels; channel += 1) {
      const data = input.getChannelData(channel);
      for (let index = 0; index < data.length; index += 1) {
        mono[index] += data[index] / channels;
      }
    }
    chunks.push(mono);
    frameCount += mono.length;

    const elapsed = frameCount / sampleRate;
    const now = Date.now();
    if (now - lastTick >= TICK_INTERVAL_MS) {
      lastTick = now;
      onTick?.(elapsed, Math.max(0, maxDurationSec - elapsed));
    }

    if (elapsed >= maxDurationSec) {
      void finalize(false);
    }
  };

  source.connect(processor);
  processor.connect(silent);
  silent.connect(context.destination);

  if (context.state === "suspended") {
    try {
      await context.resume();
    } catch {
      cleanup();
      throw new RecorderError("راه‌اندازی ضبط صدا ممکن نشد.");
    }
  }

  return {
    stop: () => {
      void finalize(false);
    },
    cancel: () => {
      void finalize(true);
    }
  };
}

async function encodeWav(
  chunks: Float32Array[],
  inputRate: number
): Promise<Blob> {
  const total = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
  if (total === 0) {
    throw new RecorderError("صدایی ضبط نشد. دوباره تلاش کنید.");
  }

  const merged = new Float32Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.length;
  }

  const samples = await resample(merged, inputRate, TARGET_SAMPLE_RATE);
  return new Blob([encodePcm16(samples)], { type: "audio/wav" });
}

async function resample(
  samples: Float32Array,
  inputRate: number,
  targetRate: number
): Promise<Float32Array> {
  if (inputRate === targetRate) {
    return samples;
  }

  const length = Math.max(1, Math.ceil((samples.length * targetRate) / inputRate));
  const offline = new OfflineAudioContext(1, length, targetRate);
  const buffer = offline.createBuffer(1, samples.length, inputRate);
  buffer.copyToChannel(samples, 0);

  const source = offline.createBufferSource();
  source.buffer = buffer;
  source.connect(offline.destination);
  source.start(0);

  const rendered = await offline.startRendering();
  return rendered.getChannelData(0).slice();
}

function encodePcm16(samples: Float32Array): ArrayBuffer {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);

  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeAscii(view, 8, "WAVE");
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, TARGET_SAMPLE_RATE, true);
  view.setUint32(28, TARGET_SAMPLE_RATE * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(view, 36, "data");
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let index = 0; index < samples.length; index += 1) {
    const clamped = Math.max(-1, Math.min(1, samples[index]));
    view.setInt16(
      offset,
      clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff,
      true
    );
    offset += 2;
  }

  return buffer;
}

function writeAscii(view: DataView, offset: number, text: string): void {
  for (let index = 0; index < text.length; index += 1) {
    view.setUint8(offset + index, text.charCodeAt(index));
  }
}
