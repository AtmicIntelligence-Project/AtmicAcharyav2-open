// POST /auth/session. user_id is a random per-visit id, not an account: there is no
// email, name or any other personal field anywhere in this response.
export interface SessionResponse {
  token: string;
  user_id: string;
  session_id: string;
}

export interface TurnHistory {
  question: string;
  answer: string;
}

export interface Chunk {
  text: string;
  collection: string;
  source_file: string;
  source_label?: string;   // book/chapter header from the corpus; falls back to source_file
  rrf_score: number;
  themes: string[];
  chunk_id: string;
}

export interface QueryResponse {
  answer: string;      // fallback: CITATIONS:/EXPLANATION: layout
  chunks: Chunk[];
  quotes?: { text: string; source: string }[];  // structured Layer-1 quotes (max 2); fall back to parsing `answer`
  confidence: number;
  retrieval_conf: number;
  generation_conf: number;
  latency_ms: number;
  topic: string;
  emotion: string;
  is_cached?: boolean;
  is_oos?: boolean;
  is_smalltalk?: boolean;   // greeting / thanks / goodbye: fixed reply, shown without header or Understood
  // Optional: older backends omit these
  notice?: string | null;
  reliability?: 'Very High' | 'High' | 'Medium' | 'Low' | null;
  reliability_score?: number | null;
  explanation_header?: string | null;
  quote_label?: string | null;
  explanation?: string | null;
}

export interface SessionStatus {
  active: boolean;
  idle_seconds: number;
  remaining_seconds: number;
}

export interface UnderstoodPayload {
  session_id: string;
  turn: number;
  timestamp: string;
  query: string;
  answer_snippet: string;
  confidence: number;
  emotion: string;
  allow_publish: boolean;
}

// The stored row carries no session or visitor id, so the age band is a bucket with
// nothing attached to it: it shows which age groups the app is working for, no more.
export interface LogoutFeedbackPayload {
  age_group?: 'kid' | 'teenager' | 'youth' | 'middle_age' | 'old_age';
  rating?: number;
  comment?: string;
}

export interface Turn {
  question: string;
  answer: string;       // clean answer only — quotes never stored here
  timestamp: Date;
  chunks?: Chunk[];
  confidence?: number;
  quotes?: string[];    // Feature 2: stored separately so archive display can show them
  explanationHeader?: string;
  reliability?: string;
  reliabilityScore?: number;
  quoteLabel?: string;
}

// One item of the expert-reviewed list published in the side panel every three months
// (frontend/public/published.json, built by utils/scripts/publish_review.py).
export interface PublishedConversation {
  id: string;
  title: string;
  published_at: string;
  reviewed_by: string;
  reviewed_at: string;
  turns: { question: string; answer: string; quotes?: string[]; confidence?: number }[];
}