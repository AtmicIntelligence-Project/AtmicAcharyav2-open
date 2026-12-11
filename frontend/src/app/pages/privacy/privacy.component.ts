import { Component } from '@angular/core';
import { CommonModule } from '@angular/common';
import { RouterLink } from '@angular/router';

// Keep NOTICE_DATE equal to the backend's cfg.privacy_notice_version, and CONTACT to
// cfg.contact_email. Both are also the takedown address for a published conversation.
const NOTICE_DATE = '15 November 2026';
const CONTACT = 'yashasvi.alladi@gmail.com';

/** The one-page public notice. Four points: no accounts, what is logged and for how
 *  long, how publication works, and who to write to. */
@Component({
  selector: 'app-privacy',
  standalone: true,
  imports: [CommonModule, RouterLink],
  templateUrl: './privacy.component.html',
  styleUrl: './privacy.component.css',
})
export class PrivacyComponent {
  readonly noticeDate = NOTICE_DATE;
  readonly contact = CONTACT;
}
