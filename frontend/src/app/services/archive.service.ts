import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { BehaviorSubject, of } from 'rxjs';
import { catchError } from 'rxjs/operators';
import { Chunk, PublishedConversation, Turn } from '../models/api.models';

/**
 * Two things: the expert-reviewed list published every three months, and turning the
 * conversation on screen into a file the visitor can keep.
 *
 * Nothing is stored. There is no chat history, no localStorage copy and no server copy:
 * a list that survived the session would be a cross-session profile, and one stored per
 * person would need an account. What a visitor wants to keep, they download before they
 * leave — HTML with expandable source chips, or plain text, either way carrying the
 * question, the quotes, the explanation, the sources and the confidence score.
 */
const PUBLISHED_URL = 'published.json';

@Injectable({ providedIn: 'root' })
export class ArchiveService {
  published$ = new BehaviorSubject<PublishedConversation[]>([]);

  constructor(private http: HttpClient) {}

  /** The quarterly list. Every item carries its reviewer sign-off; one that does not is
   *  dropped rather than shown, so an unreviewed entry can never reach the panel. */
  loadPublished(): void {
    this.http.get<PublishedConversation[]>(PUBLISHED_URL).pipe(
      catchError(() => of([] as PublishedConversation[]))
    ).subscribe(list => {
      this.published$.next(
        (Array.isArray(list) ? list : []).filter(c => c?.reviewed_by && c?.reviewed_at && c?.turns?.length)
      );
    });
  }

  // ── Download ────────────────────────────────────────────────────
  downloadTurns(turns: Turn[], format: 'html' | 'txt'): void {
    if (turns.length === 0) return;
    const now = new Date();
    const ts = now.toISOString().slice(0, 16).replace('T', '_').replace(':', '-');
    const hdr = turns[0].question
      .slice(0, 40)
      .replace(/[^a-zA-Z0-9 ]/g, '')
      .trim()
      .replace(/\s+/g, '-');
    const filename = `${ts}_${hdr}.${format}`;

    const content = format === 'html'
      ? this.buildHTML(turns, now)
      : this.buildTXT(turns, now);
    const mimeType = format === 'html' ? 'text/html' : 'text/plain';

    const file = new File([content], filename, { type: mimeType });
    // Phones: the share sheet (Save to Files, Drive, WhatsApp) also works in
    // in-app browsers where <a download> silently does nothing. Desktop keeps
    // a plain download rather than the Windows/macOS share dialog.
    if (matchMedia('(pointer: coarse)').matches && navigator.canShare?.({ files: [file] })) {
      navigator.share({ files: [file], title: filename })
        .catch(err => { if (err?.name !== 'AbortError') this.saveViaLink(file); });
      return;
    }
    this.saveViaLink(file);
  }

  // Last resort that works everywhere, including in-app browsers with no
  // downloads or share sheet.
  copyTurns(turns: Turn[]): Promise<boolean> {
    try {
      return navigator.clipboard.writeText(this.buildTXT(turns, new Date()))
        .then(() => true, () => false);
    } catch {
      return Promise.resolve(false);   // no clipboard API (insecure context / old WebView)
    }
  }

  private saveViaLink(file: File): void {
    const url = URL.createObjectURL(file);
    const a = document.createElement('a');
    a.href = url;
    a.download = file.name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
  }

  // download: node-checkable span (start) — utils/tests/test_download.py runs everything
  // down to the matching (end) marker in node and asserts the saved file keeps all four
  // parts. Keep the span free of Angular and of TS beyond the types that test strips.
  private sourceName(c: Chunk): string {
    return c.source_label || c.source_file || c.collection || 'Source';
  }

  private reliabilityLine(t: Turn): string {
    const score = t.reliabilityScore ?? t.confidence;
    if (t.reliability && score != null) return `${t.reliability} (${score.toFixed(2)})`;
    if (t.reliability) return t.reliability;
    return score != null ? score.toFixed(2) : 'not recorded';
  }

  // Plain text: the same four parts the screen shows — question, quotes, explanation,
  // reliability — plus the source list, so the file stands on its own.
  private buildTXT(turns: Turn[], date: Date): string {
    let txt = `Sri Ramana Maharshi Chat — Saved ${date.toLocaleString()}\n`;
    txt += '='.repeat(60) + '\n\n';
    turns.forEach((t, i) => {
      txt += `--- Turn ${i + 1} ---\n`;
      txt += `Question: ${t.question}\n\n`;
      if (t.quotes?.length) {
        txt += `${t.quoteLabel || 'Quotes from Bhagavan/Muruganar'}:\n`;
        t.quotes.forEach(q => { txt += `  ${q}\n`; });
        txt += '\n';
      }
      txt += `${t.explanationHeader || 'Explanation'}:\n${t.answer}\n\n`;
      txt += `Confidence: ${this.reliabilityLine(t)}\n`;
      if (t.chunks?.length) {
        txt += 'Sources:\n';
        t.chunks.forEach((c, n) => {
          txt += `  [${n + 1}] ${this.sourceName(c)}\n`;
          txt += `      ${c.text.replace(/\s+/g, ' ').trim()}\n`;
        });
      }
      txt += '\n';
    });
    txt += '='.repeat(60) + '\n';
    txt += '"Silence is the true teaching." — Sri Ramana Maharshi\n';
    return txt;
  }

  // HTML: source chips expand exactly as they do in the app, using <details> so the
  // saved file needs no JavaScript to behave the same way offline.
  private buildHTML(turns: Turn[], date: Date): string {
    const rows = turns.map((t, i) => {
      const quotes = t.quotes?.length
        ? `<div class="quotes"><div class="label">${this.escapeHtml(t.quoteLabel || 'Quotes from Bhagavan/Muruganar')}</div>`
          + t.quotes.map(q => `<blockquote>${this.escapeHtml(q)}</blockquote>`).join('')
          + '</div>'
        : '';
      const chips = t.chunks?.length
        ? `<div class="sources"><div class="label">Sources (${t.chunks.length}) — tap to expand</div>`
          + t.chunks.map(c => `
        <details class="chip">
          <summary>${this.escapeHtml(this.sourceName(c))}</summary>
          <p>${this.escapeHtml(c.text)}</p>
        </details>`).join('')
          + '</div>'
        : '';
      return `
    <section class="turn">
      <div class="turn-no">Turn ${i + 1}</div>
      <div class="question"><strong>Q:</strong> ${this.escapeHtml(t.question)}</div>
      ${quotes}
      <div class="answer">
        <div class="label">${this.escapeHtml(t.explanationHeader || 'Explanation')}</div>
        ${this.escapeHtml(t.answer).replace(/\n/g, '<br>')}
      </div>
      <div class="conf">Confidence: ${this.escapeHtml(this.reliabilityLine(t))}</div>
      ${chips}
    </section>`;
    }).join('');

    return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Sri Ramana Chat</title>
  <style>
    body { font-family: Verdana, Geneva, 'DejaVu Sans', sans-serif; max-width: 760px; margin: 40px auto; padding: 0 20px; color: #1a1e2e; line-height: 1.6; }
    h1 { color: #1a4fa0; margin-bottom: 4px; }
    .meta { color: #6b7280; font-size: 14px; margin-top: 0; }
    .turn { margin: 28px 0; padding-bottom: 20px; border-bottom: 1px solid #e5e7eb; }
    .turn-no { font-weight: 600; color: #1a4fa0; margin-bottom: 8px; }
    .label { font-size: 12px; text-transform: uppercase; letter-spacing: .04em; color: #6b7280; margin-bottom: 6px; }
    .question { background: #eef4ff; padding: 10px 14px; border-radius: 8px; margin-bottom: 12px; }
    .quotes blockquote { margin: 0 0 8px; padding: 8px 14px; border-left: 3px solid #1a4fa0; background: #fbfcff; font-style: italic; }
    .answer { background: #f8f9fb; padding: 12px 14px; border-radius: 8px; border: 1px solid #e5e7eb; }
    .conf { font-size: 13px; color: #4b5563; margin-top: 10px; }
    .sources { margin-top: 12px; }
    .chip { border: 1px solid #e5e7eb; border-radius: 8px; padding: 8px 12px; margin-bottom: 6px; background: #fff; }
    .chip summary { cursor: pointer; font-size: 13px; color: #1a4fa0; }
    .chip p { font-size: 14px; color: #374151; white-space: pre-wrap; }
    .footer { margin-top: 40px; text-align: center; font-style: italic; color: #6b7280; }
  </style>
</head>
<body>
  <h1>Sri Ramana Maharshi Chat</h1>
  <p class="meta">Saved on ${date.toLocaleString()} — this file is your own copy; nothing is kept for you on the site.</p>
  ${rows}
  <div class="footer">
    <p>"Silence is the true teaching." — Sri Ramana Maharshi</p>
  </div>
</body>
</html>`;
  }

  // download: node-checkable span (end)
  private escapeHtml(text: string): string {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
  }
}
