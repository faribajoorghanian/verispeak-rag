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
  speaker_id: string;
  session_id?: string | null;
  prior_query_id?: string | null;
  is_verified?: boolean;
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

export interface Confirmation {
  query: string;
  pendingAction: PendingAction;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  response?: AskTextResponse;
  confirmation?: Confirmation;
  pending?: boolean;
}
