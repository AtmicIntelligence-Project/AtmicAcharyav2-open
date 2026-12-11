import { Component, OnInit, OnDestroy, ViewChild, ElementRef, AfterViewChecked } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { Router, RouterLink } from '@angular/router';
import { Subscription } from 'rxjs';
import { firstValueFrom } from 'rxjs';
import { marked } from 'marked';

import { ApiService } from '../../services/api.service';
import { AuthService } from '../../services/auth.service';
import { SessionService } from '../../services/session.service';
import { ValidationService } from '../../services/validation.service';
import { ArchiveService } from '../../services/archive.service';
import {
  QueryResponse,
  TurnHistory,
  Turn,
  Chunk,
  LogoutFeedbackPayload,
  PublishedConversation,
} from '../../models/api.models';
// Backend always wraps a successful answer as:
//   CITATIONS:   (shown in the UI as "Quote from Bhagavan/Muruganar")
//   "<citation text>" (<Source Book>, <Chapter/Talk/Page>)
//
//   EXPLANATION:
//   <the generated answer>
// (see backend/postprocess.py:build_final_response). Coherence-gate
// fallbacks and the model-loading message skip this wrapping entirely, so
// both markers are treated as optional here.
const CITATIONS_MARKER = 'CITATIONS:';
const EXPLANATION_MARKER = 'EXPLANATION:';

function parseCitedAnswer(raw: string): { citations: string[]; explanation: string } {
  const explIdx = raw.indexOf(EXPLANATION_MARKER);
  if (explIdx === -1) {
    // No headers (fallback / model-loading message) — the whole string is the explanation.
    return { citations: [], explanation: raw.trim() };
  }

  const explanation = raw.slice(explIdx + EXPLANATION_MARKER.length).trim();

  const citIdx = raw.indexOf(CITATIONS_MARKER);
  const citationsBlock = citIdx !== -1 ? raw.slice(citIdx + CITATIONS_MARKER.length, explIdx).trim() : '';

  // Citation lines are joined with a blank line by the backend (see comment above).
  const citations = citationsBlock ? citationsBlock.split(/\n\s*\n/).map(c => c.trim()).filter(Boolean) : [];

  return { citations, explanation };
}

interface ChatMessage {
  role: 'user' | 'assistant';
  text: string;
  html?: string;
  chunks?: Chunk[];
  quotes?: string[];
  confidence?: number;
  explanationHeader?: string;
  quoteLabel?: string;
  reliabilityScore?: number;
  reliability?: string;
  notice?: string;
  generation_conf?: number;
  isCached?: boolean;
  isOos?: boolean;
  isSmalltalk?: boolean;
  understoodSent?: boolean;
  query?: string;
  turn?: number;
  response?: QueryResponse;
  showSources?: boolean;
}

@Component({
  selector: 'app-chat',
  standalone: true,
  imports: [CommonModule, FormsModule, RouterLink],
  templateUrl: './chat.component.html',
  styleUrl: './chat.component.css',
})
export class ChatComponent implements OnInit, OnDestroy, AfterViewChecked {
  @ViewChild('chatTimeline') chatTimelineRef!: ElementRef<HTMLElement>;
  @ViewChild('queryInput') queryInputRef!: ElementRef<HTMLTextAreaElement>;

  messages: ChatMessage[] = [];
  query = '';
  currentTurn = 0;
  readonly MAX_TURNS = 5;
  readonly turnDots = [1, 2, 3, 4, 5];
  loading = false;
  warning = '';
  // Set when the browser-side validator sees something that identifies a person in
  // what is being typed. Holds the kind only ("an email address"), never the text.
  personalDataNote = '';
  // The conversation is over: the turn limit was reached, or Understood was clicked.
  // It stays on screen with a download prompt — nothing resets by itself, because the
  // reset is the moment the conversation stops existing.
  archived = false;
  finishedReason: 'limit' | 'understood' | null = null;

  // Chat and Published are two views of the same page, toggled from the header.
  view: 'chat' | 'published' = 'chat';

  // "My conversation may be published" — on by default, and the visitor can switch it
  // off for the whole session. Off means the backend never caches the turn, so it never
  // reaches the quarterly expert review. Held in memory only, like everything else here.
  allowPublish = true;
  // Shown in Help, under "Please don't", with the publication and takedown lines.
  readonly takedownContact = 'yashasvi.alladi@gmail.com';

  // Idle
  bannerSeconds: number | null = null;
  modalSeconds: number | null = null;

  // Logout asks nothing: the button opens the feedback form, and closing or
  // submitting it ends the session. Nothing on the form is mandatory.
  showFeedbackModal = false;
  // Random image per page load (chat) / per logout (feedback modal banner).
  chatBgUrl = `url(${this.randomImage('chat', 7)})`;
  logoutImgUrl = this.randomImage('logout', 2);
  feedbackAgeGroup: '' | 'kid' | 'teenager' | 'youth' | 'middle_age' | 'old_age' = '';
  feedbackRating = 0;
  feedbackComment = '';

  // The quarterly expert-reviewed list, and the one being read (null = show the list)
  publishedConversations: PublishedConversation[] = [];
  viewingPublished: PublishedConversation | null = null;
  // Rendered form of viewingPublished: markdown is parsed once on open, not per
  // change-detection pass.
  publishedTurns: { question: string; html: string; quotes: string[]; confidence?: number }[] = [];

  // Collapsible panels: Help on the right, the tool rail on the left. Both start
  // collapsed so the conversation has the screen on arrival; either opens from
  // its own control and stays open for the rest of the session.
  helpCollapsed = true;
  toolsCollapsed = true;


  // Understood confirmation
  showUnderstoodModal = false;
  pendingUnderstoodMsg: ChatMessage | null = null;

  // Download menu for the conversation on screen
  downloadOpen = false;          // the download popup
  downloadThenReset = false;     // opened from the end-of-conversation popup: closing it starts a new chat
  finishedDismissed = false;     // end popup closed with X / outside tap: chat stays, input disabled

  // Full source passage pop-up
  viewingChunk: Chunk | null = null;

  private conversationHistory: TurnHistory[] = [];
  private archiveTurns: Turn[] = [];
  private subs: Subscription[] = [];
  private shouldScroll = false;

  // Saved state for restoring after viewing history
  constructor(
    private api: ApiService,
    private auth: AuthService,
    private sessionService: SessionService,
    private validation: ValidationService,
    private archiveService: ArchiveService,
    private router: Router
  ) {}

  ngOnInit(): void {
    this.sessionService.start();
    this.archiveService.loadPublished();

    this.subs.push(
      this.sessionService.bannerSeconds$.subscribe(s => this.bannerSeconds = s),
      this.sessionService.modalSeconds$.subscribe(s => this.modalSeconds = s),
      this.archiveService.published$.subscribe(list => this.publishedConversations = list),
    );
  }

  ngOnDestroy(): void {
    this.sessionService.stop();
    this.subs.forEach(s => s.unsubscribe());
  }

  ngAfterViewChecked(): void {
    if (this.shouldScroll) {
      this.scrollToBottom();
      this.shouldScroll = false;
    }
  }

  // ── Input handling ────────────────────────────────────────────
  get charCount(): number { return this.query.length; }
  get canSend(): boolean {
    return this.query.trim().length > 0
      && this.currentTurn < this.MAX_TURNS
      && !this.loading
      && !this.archived
      && !this.viewingPublished;
  }

  // True whenever the SLM is generating a response or an auto-archive
  // refresh is in flight — every button outside the active request should
  // be disabled for the duration.
  get busy(): boolean { return this.loading; }

  onInput(): void {
    this.warning = '';
    this.personalDataNote = this.noteFor(this.query);
    this.autoResize();
  }

  // The short note asked for when the validator catches an email, a phone number or
  // another social identifier (Aadhaar in India, SSN in the US).
  private noteFor(text: string): string {
    const kind = this.validation.detectPersonalData(text);
    return kind ? `That looks like ${kind}. Please don\u2019t share personal details.` : '';
  }

  onEnter(e: KeyboardEvent): void {
    if (e.isComposing || e.keyCode === 229) return;
    e.preventDefault();
    this.onSubmit();
  }

  autoResize(): void {
    if (this.queryInputRef) {
      const el = this.queryInputRef.nativeElement;
      el.style.height = 'auto';
      el.style.height = Math.min(el.scrollHeight, 120) + 'px';
    }
  }

  // ── Submit ────────────────────────────────────────────────────
  onSubmit(): void {
    const q = this.query.trim();
    if (!q || this.currentTurn >= this.MAX_TURNS || this.loading) return;

    const toxic = this.validation.detectToxic(q);
    if (toxic) {
      this.warning = 'This message contains inappropriate language and cannot be sent.';
      return;
    }

    // The note is a reminder, not a block: it is the visitor's own information, and
    // they may have a reason to describe their situation. It stays on screen with the
    // question so the next one is typed with it in mind.
    this.personalDataNote = this.noteFor(q);

    this.submitQuery(q);
  }

  private async submitQuery(q: string): Promise<void> {
    this.warning = '';
    this.messages.push({ role: 'user', text: q });
    this.query = '';
    this.loading = true;
    this.shouldScroll = true;

    const sessionId = this.auth.sessionId;
    if (!sessionId) {
      this.warning = 'Session not found. Please log in again.';
      this.loading = false;
      return;
    }

    try {
      const history = this.conversationHistory.length > 0 ? this.conversationHistory : undefined;

      // C1: replaced manual Observable→Promise wrapping with firstValueFrom().
      // The previous pattern (new Promise + subscribe) is fragile when an
      // observable completes without emitting or errors before emitting.
      // firstValueFrom handles those edge cases correctly and is already used
      // consistently throughout auth.service.ts.
      const response = await firstValueFrom(
        this.api.postQuery(q, sessionId, this.currentTurn + 1, history, this.allowPublish)
      );

      this.handleResponse(response, q);
    } catch (err: any) {
      // C2: manual 401 branch removed. AuthInterceptor already catches 401 at
      // the HTTP layer and redirects to /login before the error reaches here.
      // Keeping it would be dead code that confuses future readers.
      this.warning = err?.error?.detail || err?.message || 'Something went wrong. Please try again.';
    } finally {
      this.loading = false;
    }
  }

  private handleResponse(response: QueryResponse, query: string): void {
    // response.answer arrives as "CITATIONS:\n...\n\nEXPLANATION:\n<answer>" —
    // split it so the bubble shows a Citations panel + the explanation text,
    // never the raw headers. response.quotes is [{text, source}] from
    // postprocess.build_final_response; fall back to parsing `answer`.
    const parsed = parseCitedAnswer(response.answer);
    const structured = (response.quotes ?? []).map(q => q.source ? `"${q.text}" (${q.source})` : q.text);
    const citations = (structured.length ? structured : parsed.citations).slice(0, 2);
    const explanation = (response.explanation || parsed.explanation).trim();
    const html = marked.parse(explanation, { async: false }) as string;

    const msg: ChatMessage = {
      role: 'assistant',
      text: explanation,
      html,
      chunks: response.chunks,
      quotes: citations,
      confidence: response.confidence,
      explanationHeader: response.explanation_header || undefined,
      quoteLabel: response.quote_label || undefined,
      reliabilityScore: response.reliability_score ?? undefined,
      reliability: response.reliability || undefined,
      notice: response.notice || undefined,
      generation_conf: response.generation_conf,
      isCached: response.is_cached,
      isOos: response.is_oos,
      isSmalltalk: response.is_smalltalk,
      understoodSent: false,
      query,
      turn: this.currentTurn + 1,
      response,
      showSources: false,
    };

    if (response.is_oos || response.is_smalltalk) {
      this.messages.push(msg);
      this.shouldScroll = true;
      return; // Turn does NOT increment for OOS or small talk ("Hi", "Thank you"); not sent back as history
    }

    this.currentTurn++;
    this.messages.push(msg);
    this.shouldScroll = true;

    // Clean explanation only — sent back to the backend as ledger context on
    // later turns, so the CITATIONS: header must not leak into it.
    this.conversationHistory.push({ question: query, answer: explanation });
    this.archiveTurns.push({
      question: query,
      answer: explanation,
      timestamp: new Date(),
      chunks: response.chunks,
      confidence: response.confidence,
      quotes: citations,
      // Kept so a downloaded copy carries the same four parts the screen shows.
      explanationHeader: response.explanation_header || undefined,
      quoteLabel: response.quote_label || undefined,
      reliability: response.reliability || undefined,
      reliabilityScore: response.reliability_score ?? undefined,
    });

    // Auto-archive after max turns
    if (this.currentTurn >= this.MAX_TURNS) {
      this.finishConversation('limit');
    }
  }

  // ── Active conversation check ─────────────────────────────────
  get hasActiveChat(): boolean { return this.archiveTurns.length > 0 && !this.archived; }

  // ── Panel toggles ─────────────────────────────────────────────
  // The two tabs. The chat keeps its own state while the published list is on
  // screen, so coming back needs no save/restore.
  showChat(): void {
    this.view = 'chat';
    this.closePublished();
    this.downloadOpen = false;
    this.shouldScroll = true;
  }

  showPublished(): void {
    this.view = 'published';
    this.downloadOpen = false;
    this.shouldScroll = true;
  }
  toggleHelp(): void { this.helpCollapsed = !this.helpCollapsed; }

  // Collapsed, the left panel is an icon rail; the download menu closes with it
  // so it cannot be left hanging over the conversation.
  toggleTools(): void {
    this.toolsCollapsed = !this.toolsCollapsed;
    this.downloadOpen = false;
  }

  // ── Download the conversation on screen ───────────────────────
  // There is no chat history and nothing is kept on the server, so this is how a
  // visitor keeps a conversation: HTML (source chips expand offline) or plain text,
  // with the question, quotes, explanation, sources and confidence score.
  // Sidebar Download and the end-of-conversation popup share one popup.
  openDownload(): void {
    if (this.busy) return;
    this.warning = '';
    this.downloadThenReset = false;
    this.downloadOpen = true;
  }
  downloadAndRestart(): void {
    this.finishedDismissed = true;
    this.warning = '';
    this.downloadThenReset = true;
    this.downloadOpen = true;
  }
  closeDownload(): void { this.downloadOpen = false; }
  // "Done": after the end of a conversation this is what starts the new one.
  finishDownload(): void {
    this.downloadOpen = false;
    if (this.downloadThenReset) this.startNewConversation();
  }

  // Whatever conversation is on screen: the live chat, or the published one being
  // read. A published conversation carries no source chunks, so its file holds the
  // question, quotes, explanation and confidence, and no source chips.
  private get downloadTurns(): Turn[] {
    if (this.view === 'published') {
      return (this.viewingPublished?.turns ?? []).map(t => ({
        question: t.question,
        answer: t.answer,
        timestamp: new Date(),
        quotes: t.quotes ?? [],
        confidence: t.confidence,
      }));
    }
    return this.archiveTurns;
  }

  get canDownload(): boolean { return this.downloadTurns.length > 0; }

  private get nothingYet(): string {
    return this.view === 'published'
      ? 'Open a published conversation first.'
      : 'Ask something first — there is nothing to download yet.';
  }

  download(format: 'html' | 'txt'): void {
    if (!this.canDownload) { this.warning = this.nothingYet; return; }
    this.archiveService.downloadTurns(this.downloadTurns, format);
  }

  async copyChat(): Promise<void> {
    if (!this.canDownload) { this.warning = this.nothingYet; return; }
    this.warning = await this.archiveService.copyTurns(this.downloadTurns)
      ? 'Copied — paste it into Notes, WhatsApp or an email.'
      : 'Could not copy on this browser. Try Download instead.';
  }

  // ── Logout: no confirmation, straight to the feedback form ────
  private randomImage(prefix: string, count: number): string {
    return `assets/${prefix}${1 + Math.floor(Math.random() * count)}.jpg`;
  }

  requestLogout(): void {
    this.logoutImgUrl = this.randomImage('logout', 2);
    this.showFeedbackModal = true;
  }

  // ── Logout feedback ────────────────────────────────────────────
  setFeedbackRating(star: number): void {
    this.feedbackRating = this.feedbackRating === star ? 0 : star;
  }

  submitFeedback(): void {
    const payload: LogoutFeedbackPayload = {};
    if (this.feedbackAgeGroup) payload.age_group = this.feedbackAgeGroup;
    if (this.feedbackRating > 0) payload.rating = this.feedbackRating;
    const comment = this.feedbackComment.trim();
    if (comment) payload.comment = comment;

    this.showFeedbackModal = false;
    this.onLogout(Object.keys(payload).length > 0 ? payload : undefined);
  }

  // Leaves without saying anything: still a logout.
  closeFeedback(): void {
    this.showFeedbackModal = false;
    this.onLogout();
  }

  // Back: close the form and stay in the session. The only button here that does
  // not end it, so "Leave" can be clicked by mistake without consequence.
  cancelFeedback(): void {
    this.showFeedbackModal = false;
  }

  // ── Check if message is the last assistant message ────────────
  isLastAssistantMessage(msg: ChatMessage): boolean {
    for (let i = this.messages.length - 1; i >= 0; i--) {
      if (this.messages[i].role === 'assistant') {
        return this.messages[i] === msg;
      }
    }
    return false;
  }

  // ── Understood ────────────────────────────────────────────────
  onUnderstood(msg: ChatMessage): void {
    if (msg.understoodSent) return;
    this.pendingUnderstoodMsg = msg;
    this.showUnderstoodModal = true;
  }

  confirmUnderstood(): void {
    this.showUnderstoodModal = false;
    const msg = this.pendingUnderstoodMsg;
    if (!msg) return;
    this.pendingUnderstoodMsg = null;
    msg.understoodSent = true;

    const sessionId = this.auth.sessionId;
    if (!sessionId || !msg.response) return;

    this.api.postUnderstood({
      session_id: sessionId,
      turn: msg.turn || 0,
      timestamp: new Date().toISOString(),
      query: msg.query || '',
      answer_snippet: msg.text.slice(0, 120),
      confidence: msg.response.confidence,
      emotion: msg.response.emotion,
      allow_publish: this.allowPublish,
    }).subscribe({ error: () => {} });

    this.finishConversation('understood');
  }

  cancelUnderstood(): void {
    this.showUnderstoodModal = false;
    this.pendingUnderstoodMsg = null;
  }

  // ── End of a conversation ─────────────────────────────────────
  // Reached either by using up the turns or by clicking Understood. Nothing resets by
  // itself and nothing is stored, so the conversation stays on screen and the banner
  // asks whether to download it. Starting again is the visitor's own click.
  private finishConversation(reason: 'limit' | 'understood'): void {
    this.archived = true;
    this.finishedDismissed = false;
    this.finishedReason = reason;
    this.shouldScroll = true;
  }

  // Header button. Resetting asks no confirmation, so it says plainly what it did —
  // the conversation is gone and nothing was kept, and Download sits next to it.
  resetConversation(): void {
    const had = this.archiveTurns.length > 0;
    this.startNewConversation();
    if (had) this.warning = 'Started again. The previous conversation was not kept.';
  }

  // ── New Conversation ──────────────────────────────────────────
  startNewConversation(): void {
    this.view = 'chat';
    this.closePublished();
    this.personalDataNote = '';
    this.messages = [];
    this.currentTurn = 0;
    this.conversationHistory = [];
    this.archiveTurns = [];
    this.archived = false;
    this.finishedDismissed = false;
    this.downloadOpen = false;
    this.downloadThenReset = false;
    this.finishedReason = null;
    this.warning = '';
    this.loading = false;
    this.query = '';
    this.shouldScroll = true;
  }

  // ── Published view (expert-reviewed, refreshed every 3 months) ─
  viewPublished(conv: PublishedConversation): void {
    this.viewingPublished = conv;
    this.publishedTurns = conv.turns.map(t => ({
      question: t.question,
      html: marked.parse(t.answer, { async: false }) as string,
      quotes: t.quotes ?? [],
      confidence: t.confidence,
    }));
    this.shouldScroll = true;
  }

  // Back to the list of links, still inside the Published view.
  closePublished(): void {
    this.viewingPublished = null;
    this.publishedTurns = [];
  }

  // Banner button: leave Published and return to the live chat, untouched.
  returnToChat(): void {
    this.view = 'chat';
    this.closePublished();
    this.shouldScroll = true;
  }

  // ── Idle modals ───────────────────────────────────────────────
  extendSession(): void {
    this.sessionService.extendSession();
  }

  idleLogout(): void {
    this.sessionService.stop();
    this.auth.logout();
  }

  // ── Logout ────────────────────────────────────────────────────
  async onLogout(feedback?: LogoutFeedbackPayload): Promise<void> {
    this.sessionService.stop();
    // Nothing of this session survives it: there is no stored list, and this empties
    // what is on screen so a back-button return shows nothing.
    this.messages = [];
    this.archiveTurns = [];
    this.conversationHistory = [];
    await this.auth.logout(feedback);
  }

  // ── Feature 3: Source panel ───────────────────────────────────
  toggleSources(msg: ChatMessage): void {
    msg.showSources = !msg.showSources;
  }

  // No reliability cut-offs live here, by decision (docs/security.md): the browser gets
  // the label and the score, never the thresholds that produced them. They are in
  // backend/postprocess.py reliability_band, odds-calibrated against expert review.
  //
  // The old confidenceLabel/confidenceClass pair held its own 0.55 / 0.37 constants,
  // which both contradicted that decision and were dead: they are reached only when the
  // backend sends no label, and every response that does so carries confidence 0.0 (see
  // the _build_response callers in pipeline.py), so they could only ever return "Low".
  // The template now states that single case directly.

  // Reliability label comes from the backend; class is derived from the label.
  reliabilityClass(label: string): string {
    return 'rel-' + label.toLowerCase().replace(/\s+/g, '-');
  }

  // ── Helpers ───────────────────────────────────────────────────
  private scrollToBottom(): void {
    if (this.chatTimelineRef) {
      const el = this.chatTimelineRef.nativeElement;
      el.scrollTop = el.scrollHeight;
    }
  }

  trackByIndex(index: number): number { return index; }
}
