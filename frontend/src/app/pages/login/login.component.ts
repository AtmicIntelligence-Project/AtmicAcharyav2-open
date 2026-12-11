import { AfterViewInit, Component, ElementRef, NgZone, OnDestroy, ViewChild } from '@angular/core';
import { CommonModule } from '@angular/common';
import { Router, RouterLink } from '@angular/router';
import { AuthService } from '../../services/auth.service';

// Each photo says how it should sit in the panel, because they are different shapes:
//   'width'  — spans the panel edge to edge, trimmed evenly top and bottom if taller
//   'height' — fills the panel's height, the panel's colour showing either side
// login1 and login4 are square crops, so filling the height shows them whole.
const PHOTO_OPTIONS: { src: string; fit: 'width' | 'height' }[] = [
  { src: 'assets/login1.jpg', fit: 'height' },
  { src: 'assets/login2.jpg', fit: 'width' },
  { src: 'assets/login3.jpg', fit: 'width' },
  { src: 'assets/login4.jpg', fit: 'height' },
];

// Bot check (Cloudflare Turnstile): the site key from the Cloudflare dashboard; the secret key goes in
// backend/.env as TURNSTILE_SECRET. Empty = no widget and no token (the backend check is off too).
// A session can /query, so entering the app needs a token.
const TURNSTILE_SITE_KEY = '0x4AAAAAAFmbI0s1ddZS_oIU';
const TURNSTILE_SCRIPT = 'https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit';
const BOT_WAIT_MS = 3000;
declare global {
  interface Window { turnstile?: any; }
}

/**
 * Entry page. One click in — no account, no email, no password, nothing to remember.
 * The only thing between a visitor and a session is the bot check, because a session
 * can run paid queries.
 */
@Component({
  selector: 'app-login',
  standalone: true,
  imports: [CommonModule, RouterLink],
  templateUrl: './login.component.html',
  styleUrl: './login.component.css',
})
export class LoginComponent implements AfterViewInit, OnDestroy {
  @ViewChild('turnstileBox') turnstileBox?: ElementRef<HTMLElement>;
  private turnstileId: string | null = null;
  private turnstileToken = '';
  private tokenWaiters: ((t: string) => void)[] = [];   // ENTER clicked before the check finished

  // Randomly pick one of the entry images each time the page loads.
  photo = PHOTO_OPTIONS[Math.floor(Math.random() * PHOTO_OPTIONS.length)];

  error = '';
  loading = false;
  redirecting = false;

  constructor(private auth: AuthService, private router: Router, private zone: NgZone) {
    if (auth.isLoggedIn) {
      this.router.navigate(['/chat']);
    }
  }

  // ── Bot check ─────────────────────────────────────────────────
  // Loaded only on this page. 'interaction-only': invisible unless Cloudflare wants a click.
  ngAfterViewInit(): void {
    if (!TURNSTILE_SITE_KEY || !this.turnstileBox) return;
    const render = () => {
      this.turnstileId = window.turnstile.render(this.turnstileBox!.nativeElement, {
        sitekey: TURNSTILE_SITE_KEY,
        appearance: 'interaction-only',
        callback: (t: string) => this.zone.run(() => {
          this.turnstileToken = t;
          this.tokenWaiters.splice(0).forEach((w) => w(t));
        }),
        'expired-callback': () => this.zone.run(() => (this.turnstileToken = '')),
        'error-callback': () => this.zone.run(() => (this.turnstileToken = '')),
      });
    };
    if (window.turnstile) { render(); return; }
    const s = document.createElement('script');
    s.src = TURNSTILE_SCRIPT;
    s.async = true;
    s.onload = render;
    document.head.appendChild(s);
  }

  ngOnDestroy(): void {
    if (this.turnstileId && window.turnstile) window.turnstile.remove(this.turnstileId);
  }

  // The token for one request ('' when the check is off). Clicked before the invisible check finished (it takes a
  // second or two after the page opens): wait for it, up to BOT_WAIT_MS, rather than asking for another click.
  // null (and a message) only when it never comes (Cloudflare blocked, or it wants a click on the widget).
  private async botToken(): Promise<string | null> {
    if (!TURNSTILE_SITE_KEY) return '';
    if (this.turnstileToken) return this.turnstileToken;
    const t = await Promise.race([
      new Promise<string>((resolve) => this.tokenWaiters.push(resolve)),
      new Promise<string>((resolve) => setTimeout(() => resolve(''), BOT_WAIT_MS)),
    ]);
    if (t) return t;
    this.error = 'Checking that you are human… please try again in a moment.';
    this.loading = false;
    return null;
  }

  // Tokens are single-use: get a fresh one after every attempt.
  private resetBotCheck(): void {
    this.turnstileToken = '';
    if (this.turnstileId && window.turnstile) window.turnstile.reset(this.turnstileId);
  }

  async onEnter(): Promise<void> {
    this.error = '';
    this.loading = true;
    const token = await this.botToken();
    if (token === null) return;
    try {
      await this.auth.startSession(token);
      this.loading = false;
      this.redirecting = true;
      setTimeout(() => this.router.navigate(['/chat']), 2000);
    } catch (err: any) {
      this.error = err?.error?.detail || err?.message || 'Could not start a session. Please try again.';
      this.loading = false;
    } finally {
      this.resetBotCheck();
    }
  }
}
