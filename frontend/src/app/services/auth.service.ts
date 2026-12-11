import { Injectable } from '@angular/core';
import { Router } from '@angular/router';
import {
  ApiService,
  SESSION_TOKEN_KEY,
  SESSION_ID_KEY,
  SESSION_USER_KEY,
} from './api.service';
import { LogoutFeedbackPayload, SessionResponse } from '../models/api.models';
import { firstValueFrom } from 'rxjs';

@Injectable({ providedIn: 'root' })
export class AuthService {
  constructor(private api: ApiService, private router: Router) {}

  // ── Session ───────────────────────────────────────────────────

  get token(): string | null {
    return sessionStorage.getItem(SESSION_TOKEN_KEY);
  }

  get sessionId(): string | null {
    return sessionStorage.getItem(SESSION_ID_KEY);
  }

  get isLoggedIn(): boolean {
    return !!this.token;
  }

  // sessionStorage only: the token dies with the tab and is never written to a
  // cookie or to localStorage, so nothing links this visit to the next one.
  storeSession(data: SessionResponse): void {
    sessionStorage.setItem(SESSION_TOKEN_KEY, data.token);
    sessionStorage.setItem(SESSION_ID_KEY,    data.session_id);
    sessionStorage.setItem(SESSION_USER_KEY,  data.user_id);
  }

  clearSession(): void {
    sessionStorage.removeItem(SESSION_TOKEN_KEY);
    sessionStorage.removeItem(SESSION_ID_KEY);
    sessionStorage.removeItem(SESSION_USER_KEY);
  }

  // ── Session ───────────────────────────────────────────────────

  // One click in. Nothing is asked for and nothing is carried over from a past visit.
  async startSession(turnstileToken = ''): Promise<SessionResponse> {
    const data = await firstValueFrom(this.api.startSession(turnstileToken));
    this.storeSession(data);
    return data;
  }

  // Session-end token: JSON body so no Authorization header is needed.
  // sendBeacon survives page unload; fall back to fetch keepalive.
  sendLogoutToken(): void {
    const token = this.token, sessionId = this.sessionId;
    if (!token || !sessionId) return;
    const body = JSON.stringify({ session_id: sessionId, logout_token: token, reason: 'client_idle' });
    try {
      if (navigator.sendBeacon?.('/auth/logout', new Blob([body], { type: 'application/json' }))) return;
      fetch('/auth/logout', { method: 'POST', keepalive: true, headers: { 'Content-Type': 'application/json' }, body }).catch(() => {});
    } catch { /* best effort */ }
  }

  async logout(feedback?: LogoutFeedbackPayload): Promise<void> {
    if (feedback) {
      // Must run before clearSession() below — the endpoint is authenticated
      // and needs the still-valid JWT. Best-effort: a failed submission
      // must never block the actual logout.
      try {
        await firstValueFrom(this.api.postLogoutFeedback(feedback));
      } catch (err) {
        console.warn('[AuthService] logout feedback submission failed — continuing with logout anyway', err);
      }
    }
    try {
      await firstValueFrom(this.api.logout());
    } catch (err) {
      // Always clear local session regardless of server response.
      // Log so failures are visible during development.
      console.warn('[AuthService] logout server call failed — clearing local session anyway', err);
    }
    this.clearSession();
    this.router.navigate(['/login']);
  }
}