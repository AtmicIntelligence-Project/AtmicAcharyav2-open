import { Injectable } from '@angular/core';
import {
  HttpInterceptor,
  HttpRequest,
  HttpHandler,
  HttpEvent,
  HttpErrorResponse,
} from '@angular/common/http';
import { Observable, throwError } from 'rxjs';
import { catchError } from 'rxjs/operators';
import { Router } from '@angular/router';
import { SESSION_TOKEN_KEY, SESSION_ID_KEY } from '../services/api.service';

/**
 * F7: Centralised HTTP error interceptor.
 *
 * Handles three error classes that every component would otherwise need
 * to handle ad-hoc:
 *
 *   401 Unauthorized — token expired or invalid.
 *        Clear local session and redirect to /login.
 *        Happens when the JWT expires (cfg.jwt_expiry_minutes = 60)
 *        while the user still has the tab open.
 *
 *   403 Forbidden — session expired due to inactivity (5-min idle timeout).
 *        Same action: clear and redirect. The backend returns 403 with
 *        detail "Session expired due to inactivity" or
 *        "Session does not belong to the current user".
 *
 *   5xx Server Error — backend or HF inference error.
 *        Do not redirect. Re-throw so the calling component can display
 *        an error message. Logged here for visibility.
 *
 * All other errors (4xx validation, network errors) are re-thrown
 * unchanged so individual components can handle them with context-specific
 * messages (e.g. "Invalid email or password" on the login form).
 *
 * Registration: add to providers in app.config.ts:
 *   import { HTTP_INTERCEPTORS } from '@angular/common/http';
 *   import { AuthInterceptor } from './interceptors/auth.interceptor';
 *   { provide: HTTP_INTERCEPTORS, useClass: AuthInterceptor, multi: true }
 */
@Injectable()
export class AuthInterceptor implements HttpInterceptor {

  constructor(private router: Router) {}

  intercept(
    req: HttpRequest<unknown>,
    next: HttpHandler
  ): Observable<HttpEvent<unknown>> {
    return next.handle(req).pipe(
      catchError((error: HttpErrorResponse) => {

        if (error.status === 401) {
          // Token expired or invalid — force re-login
          this.clearAndRedirect();
          return throwError(() => error);
        }

        if (error.status === 403) {
          // Session expired (idle timeout) or session ownership mismatch
          this.clearAndRedirect();
          return throwError(() => error);
        }

        if (error.status >= 500) {
          // Backend error — log for visibility, let component handle display
          console.error(
            `[AuthInterceptor] Server error ${error.status} on ${req.method} ${req.url}`,
            error.error
          );
          return throwError(() => error);
        }

        // All other errors (400, 404, 409, 422, network) — re-throw unchanged
        return throwError(() => error);
      })
    );
  }

  private clearAndRedirect(): void {
    sessionStorage.removeItem(SESSION_TOKEN_KEY);
    sessionStorage.removeItem(SESSION_ID_KEY);
    sessionStorage.removeItem('srm_user_id');
    this.router.navigate(['/login']);
  }
}