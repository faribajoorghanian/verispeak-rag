export type RouteName = "rag" | "mcp_tool" | "hybrid" | "refusal";

export interface PendingAction {
  tool: string;
  speaker_id: string;
  subject: string;
  priority: string;
  idempotency_key: string;
}

export interface AskTextRequest {
  query: string;
  session_id?: string | null;
  prior_query_id?: string | null;
  confirm_action?: boolean;
  idempotency_key?: string | null;
}

export interface AskTextResponse {
  status: string;
  query_id?: string | null;
  answer: string;
  route_used: RouteName;
  tools_called: string[];
  sources: string[];
  latency_ms: number;
  confirmation_required: boolean;
  pending_action: PendingAction | null;
}

export interface AskVoiceResponse {
  status: string;
  transcript?: string | null;
  answer?: string | null;
  ai_response?: string | null;
  audio_url?: string | null;
  query_id?: string | null;
  route_used?: RouteName | null;
  tools_called?: string[];
  sources?: string[];
  latency_ms?: number | null;
  confirmation_required?: boolean;
  pending_action?: PendingAction | null;
}

export type AskResponse = AskTextResponse | AskVoiceResponse;

export interface AuthSession {
  access_token: string;
  token_type: string;
  speaker_id: string;
  is_verified: boolean;
  auth_method: "voice" | "password" | "pin" | "enrollment";
  device_id?: string | null;
  expires_at: number;
}

export interface AuthStatus {
  speaker_id: string;
  is_verified: boolean;
  auth_method: "voice" | "password" | "pin" | "enrollment";
  device_id?: string | null;
  expires_at: number;
}

export interface AccountDeletionResponse {
  status: string;
  speaker_id: string;
  message: string;
  deleted: Record<string, number>;
  voice_files_deleted: number;
  graph_data_deleted: boolean;
}

export interface LoginPasswordRequest {
  speaker_id: string;
  password: string;
  device_id: string;
}

export interface LoginPinRequest {
  speaker_id: string;
  pin: string;
  device_id: string;
}

export interface Confirmation {
  query: string;
  pendingAction: PendingAction;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  response?: AskResponse;
  confirmation?: Confirmation;
  pending?: boolean;
  audioUrl?: string | null;
}
