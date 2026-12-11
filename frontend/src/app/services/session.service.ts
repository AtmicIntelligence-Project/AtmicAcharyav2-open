import { Injectable, NgZone } from '@angular/core';
import { Router } from '@angular/router';
import { Subject } from 'rxjs';
import { ApiService } from './api.service';
import { AuthService } from './auth.service';

@Injectable({ providedIn: 'root' })
export class SessionService {
  private pollTimer: any = null;
  private countdownTimer: any = null;
  private lastHeartbeat = 0;
  private readonly POLL_MS = 30_000;
  private readonly HEARTBEAT_DEBOUNCE_MS = 10_000;
  private readonly BANNER_THRESHOLD = 120;
  private readonly MODAL_THRESHOLD = 60;
  private activityBound = this.onActivity.bind(this);
  private visibleBound = () => { if (!document.hidden) this.poll(); };
  private readonly EVENTS = ['mousemove', 'keydown', 'click', 'scroll', 'touchstart'];

  bannerSeconds$ = new Subject<number | null>();
  modalSeconds$ = new Subject<number | null>();

  constructor(
    private api: ApiService,
    private auth: AuthService,
    private router: Router,
    private zone: NgZone
  ) {}

  start(): void {
    this.attachListeners();
    this.zone.runOutsideAngular(() => {
      this.pollTimer = setInterval(() => this.poll(), this.POLL_MS);
      setTimeout(() => this.poll(), 2000);
    });
  }

  stop(): void {
    this.detachListeners();
    if (this.pollTimer)     { clearInterval(this.pollTimer);     this.pollTimer = null; }
    if (this.countdownTimer){ clearInterval(this.countdownTimer); this.countdownTimer = null; }
    this.bannerSeconds$.next(null);
    this.modalSeconds$.next(null);
  }

  extendSession(): void {
    this.bannerSeconds$.next(null);
    this.modalSeconds$.next(null);
    if (this.countdownTimer) { clearInterval(this.countdownTimer); this.countdownTimer = null; }
    const sid = this.auth.sessionId;
    if (sid) { this.api.sendHeartbeat(sid).subscribe({ error: () => {} }); }
  }

  private attachListeners(): void {
    this.EVENTS.forEach(e => document.addEventListener(e, this.activityBound, { passive: true }));
    document.addEventListener('visibilitychange', this.visibleBound);
  }

  private detachListeners(): void {
    this.EVENTS.forEach(e => document.removeEventListener(e, this.activityBound));
    document.removeEventListener('visibilitychange', this.visibleBound);
  }

  private onActivity(): void {
    const now = Date.now();
    if (now - this.lastHeartbeat < this.HEARTBEAT_DEBOUNCE_MS) return;
    this.lastHeartbeat = now;
    const sid = this.auth.sessionId;
    if (sid) { this.api.sendHeartbeat(sid).subscribe({ error: () => {} }); }
  }

  private async poll(): Promise<void> {
    const sid = this.auth.sessionId;
    if (!sid) return;

    this.api.fetchSessionStatus(sid).subscribe({
      next: (status) => {
        if (!status.active) {
          this.doLogout();
          return;
        }
        if (status.remaining_seconds <= this.MODAL_THRESHOLD) {
          this.bannerSeconds$.next(null);
          this.startCountdown(status.remaining_seconds);
        } else if (status.remaining_seconds <= this.BANNER_THRESHOLD) {
          this.modalSeconds$.next(null);
          this.bannerSeconds$.next(status.remaining_seconds);
        } else {
          this.bannerSeconds$.next(null);
          this.modalSeconds$.next(null);
        }
      },
      error: () => {},
    });
  }

  private startCountdown(secs: number): void {
    if (this.countdownTimer) clearInterval(this.countdownTimer);
    const deadline = Date.now() + secs * 1000;
    this.modalSeconds$.next(secs);
    this.countdownTimer = setInterval(() => {
      const remaining = Math.round((deadline - Date.now()) / 1000);
      this.modalSeconds$.next(Math.max(0, remaining));
      if (remaining <= 0) {
        clearInterval(this.countdownTimer!);
        this.doLogout();
      }
    }, 1000);
  }

  private doLogout(): void {
    // C5: doLogout() calls auth.clearSession() directly rather than
    // auth.logout(). This is intentional — when the backend session has
    // already expired (poll detected status.active === false, or countdown
    // reached zero), there is no point making a server call to invalidate
    // it again. auth.logout() would fire POST /auth/logout which would
    // return a 404 or 403 for a session the server already cleaned up.
    // clearSession() wipes the local token and session ID, which is all
    // that's needed. The activity listeners in AuthService are NOT removed
    // here — they remain active on the login page (no isLoggedIn guard)
    // to keep HF warm while the user re-enters credentials.
    this.stop();
    // Owner decision: idle auto-logout also sends the logout token (server tolerates an already-expired session).
    this.auth.sendLogoutToken();
    this.auth.clearSession();
    this.zone.run(() => this.router.navigate(['/login']));
  }
}