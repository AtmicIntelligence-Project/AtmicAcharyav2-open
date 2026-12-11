import { Injectable } from '@angular/core';
import { HttpClient, HttpHeaders } from '@angular/common/http';
import { Observable } from 'rxjs';
import {
  LogoutFeedbackPayload,
  QueryResponse,
  SessionResponse,
  SessionStatus,
  TurnHistory,
  UnderstoodPayload,
} from '../models/api.models';

// Single source of truth for sessionStorage key names.
// AuthService, ApiService, and ChatComponent all import from here.
// A key rename is a one-line change in one file.
export const SESSION_TOKEN_KEY = 'srm_token';
export const SESSION_ID_KEY    = 'srm_session_id';
export const SESSION_USER_KEY  = 'srm_user_id';   // random per visit; not an account

@Injectable({ providedIn: 'root' })
export class ApiService {
  constructor(private http: HttpClient) {}

  private authHeaders(): HttpHeaders {
    const token = sessionStorage.getItem(SESSION_TOKEN_KEY);
    let headers = new HttpHeaders({ 'Content-Type': 'application/json' });
    if (token) {
      headers = headers.set('Authorization', `Bearer ${token}`);
    }
    return headers;
  }

  // ── Session (no accounts) ────────────────────────────────────

  // One click in: the server hands back a random anonymous session token.
  // turnstile_token: the bot check (login.component.ts); '' when it is off.
  startSession(turnstile_token = ''): Observable<SessionResponse> {
    return this.http.post<SessionResponse>('/auth/session', { turnstile_token });
  }

  // Sends { session_id } so the backend LogoutRequest is satisfied and the
  // server-side session is actually invalidated (not just the local token).
  logout(): Observable<void> {
    const sessionId = sessionStorage.getItem(SESSION_ID_KEY);
    return this.http.post<void>(
      '/auth/logout',
      { session_id: sessionId, logout_token: sessionStorage.getItem(SESSION_TOKEN_KEY) },
      { headers: this.authHeaders() }
    );
  }

  // ── Query ─────────────────────────────────────────────────────

  // allowPublish false = the visitor switched off "my conversation may be published";
  // the backend then never caches the turn and it never reaches the quarterly review.
  postQuery(
    query: string,
    sessionId: string,
    turn: number,
    history?: TurnHistory[],
    allowPublish = true
  ): Observable<QueryResponse> {
    const body: any = { query, session_id: sessionId, turn, allow_publish: allowPublish };
    if (history && history.length > 0) {
      body.history = history;
    }
    return this.http.post<QueryResponse>('/query', body, { headers: this.authHeaders() });
  }

  // ── Session ───────────────────────────────────────────────────

  fetchSessionStatus(sessionId: string): Observable<SessionStatus> {
    return this.http.get<SessionStatus>(
      `/session/status?session_id=${sessionId}`,
      { headers: this.authHeaders() }
    );
  }

  sendHeartbeat(sessionId: string): Observable<void> {
    return this.http.post<void>(
      `/session/heartbeat?session_id=${sessionId}`,
      {},
      { headers: this.authHeaders() }
    );
  }

  // ── Understood ────────────────────────────────────────────────

  postUnderstood(payload: UnderstoodPayload): Observable<void> {
    return this.http.post<void>('/understood', payload, { headers: this.authHeaders() });
  }

  // ── Logout feedback ──────────────────────────────────────────
  // Must be called while the JWT is still valid — i.e. before
  // AuthService.clearSession() runs. See AuthService.logout().

  postLogoutFeedback(payload: LogoutFeedbackPayload): Observable<void> {
    return this.http.post<void>('/auth/logout/feedback', payload, { headers: this.authHeaders() });
  }
}