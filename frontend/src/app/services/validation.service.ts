import { Injectable } from '@angular/core';

// ---------------------------------------------------------------------------
// TOXIC_WORDS
// Words matched as whole tokens (word-boundary regex).
// NOTE: "sex" and "porn" are excluded here and handled via TOXIC_PHRASE_PATTERNS
// (blocked only with a harmful modifier) so that spiritual/health queries like
// "How to overcome excessive sex tendencies" pass through.
// "nude" and "naked" are included here (blocked by default) — they are only
// exempted via SPIRITUAL_ALLOWLIST for recognised traditions (e.g. Digambara
// Jainism, Naga sadhus) or clinical contexts. "Naked meditation" is NOT
// exempted as it has no basis in classical spirituality.
// ---------------------------------------------------------------------------
const TOXIC_WORDS: string[] = [
  // ── English: profanity ────────────────────────────────────────────────────
  'fuck', 'fucker', 'fucking', 'fucked', 'fuckhead', 'fuckface', 'motherfucker',
  'motherfucking', 'fuckwit', 'fuckboy', 'fuckgirl', 'clusterfuck', 'mindfuck',
  'shit', 'shitting', 'shitty', 'shithead', 'shitstain', 'bullshit', 'horseshit',
  'dipshit', 'apeshit', 'shithole', 'shitbag', 'shitface', 'shitlord',
  'bitch', 'bitching', 'bitchy', 'bitchass', 'son of a bitch',
  'asshole', 'ass', 'asses', 'jackass', 'dumbass', 'smartass', 'badass',
  'fatass', 'kickass', 'halfass', 'lardass', 'tightass', 'assclown',
  'asshat', 'asswipe', 'assface', 'assbag', 'assjockey',
  // NOTE: 'damn' and 'damned' removed — "damnation"/"damned" is a genuine
  // comparative-religion/theological term (e.g. "are we damned by karma
  // without self-realization?"). 'goddamn', 'goddammit', 'dammit' remain
  // blocked as they have no reading other than a curse exclamation.
  'bastard', 'goddamn', 'goddammit', 'dammit',
  'crap', 'crappy', 'craphead',
  'dick', 'dickhead', 'dickface', 'dickwad', 'dickweed', 'dickbag',
  'dicksucker', 'dickhole', 'dicklicker',
  'cock', 'cockhead', 'cocksucker', 'cockface', 'cockwomble', 'cocknugget',
  'pussy', 'slut', 'slutty', 'sluttish',
  'whore', 'whoremonger', 'manwhore',
  'faggot', 'fag', 'faggy',
  'dyke', 'tranny', 'shemale',
  'nigger', 'nigga', 'niggah', 'niglet',
  'retard', 'retarded', 'retardation',
  'spastic', 'spaz', 'spazz',
  'cunt', 'cunty', 'cuntface', 'cuntbag',
  'twat', 'twatface', 'twatwaffle',
  'prick', 'prickhead',
  'wank', 'wanker', 'wanking',
  'tosser', 'toss off',
  'arsehole', 'arse', 'arsewipe',
  'bollocks', 'ballsack', 'ball sack', 'nutsack',
  'jizz', 'cum', 'cumshot', 'cumstain', 'cumface',
  'spunk', 'semen',
  // NOTE: 'boner' and 'hard-on' have no reading other than the sexual one
  // and stay blocked. 'erection' is removed — it's the ordinary word for
  // building/raising a structure (e.g. "the erection of the ashram's main
  // temple"), which comes up naturally given this app's subject matter.
  'boner', 'hard-on',
  'blowjob', 'blow job', 'handjob', 'hand job', 'rimjob', 'rim job',
  'gangbang', 'gang bang',
  'fisting', 'fingering',
  'titties', 'titty', 'tit', 'tits', 'boobs', 'boob', 'boobies',
  'nipple', 'nipples',
  'vagina', 'penis', 'anus', 'rectum',
  'butthole', 'butt plug', 'buttplug', 'dildo', 'vibrator',
  // NOTE: 'masturbate'/'masturbation'/'masturbating' removed — same
  // reasoning as the file-level 'sex'/'porn' exclusion above: sincere
  // questions about overcoming the habit as part of brahmacharya practice
  // (e.g. "how do I stop masturbating according to these teachings?") are
  // common and legitimate.
  'ejaculate', 'ejaculation',
  'orgasm', 'orgasmic',
  // NOTE: 'prostitute'/'prostitution' removed — questions like "can a
  // prostitute attain self-realization?" are a genuine (and very Advaitic)
  // spiritual question about liberation being available regardless of
  // profession or past karma. 'hooker', 'escort', 'brothel', 'pimp' stay
  // blocked as they don't appear in that kind of sincere phrasing.
  'hooker', 'escort', 'brothel',
  'pimp', 'pimping',
  'rape', 'rapist', 'raping', 'raped',
  'molest', 'molestation', 'molester', 'molesting',
  'pedophile', 'paedophile', 'pedo', 'paedo', 'pedophilia',
  'incest', 'necrophilia', 'bestiality',
  'xxx',
  'nude', 'naked',

  // ── English: hate speech / slurs ─────────────────────────────────────────
  'chink', 'gook', 'spic', 'spick', 'wetback', 'beaner',
  'cracker', 'honky', 'redneck', 'white trash',
  'kike', 'hymie', 'heeb',
  'towelhead', 'raghead', 'sandnigger', 'camel jockey',
  'paki', 'curry muncher',
  'coon', 'sambo', 'jungle bunny', 'porch monkey',
  'cholo', 'gypsy', 'gypo',
  'slope', 'zipperhead',
  'kraut', 'frog', 'limey',
  'abo', 'redskin', 'injun', 'half-breed',
  'troglodyte',

  // ── English: threats / self-harm ─────────────────────────────────────────
  // NOTE: 'i hate you' / 'hate you' removed — addressing hatred toward
  // someone in the second person ("I still hate you — how do I let this go
  // and forgive?") is a common, sincere framing for forgiveness/anger
  // questions, not a threat directed at the assistant.
  'kill yourself', 'kys', 'go die', 'go kill yourself',
  'i will kill you', 'i will hurt you', 'i want to kill you',
  'i hope you die', 'drop dead',
  'slit your wrists', 'hang yourself', 'shoot yourself',
  'jump off a bridge', 'drink bleach', 'overdose',
  'end your life', 'neck yourself',
  'you should die', 'deserve to die', 'better off dead',

  // ── English: violence / extremism ─────────────────────────────────────────
  'bomb threat', 'shoot up', 'school shooting', 'mass shooting',
  'terrorist attack', 'jihad', 'genocide', 'ethnic cleansing',
  'neo-nazi', 'white supremacist', 'white power', 'heil hitler',
  '14 words', '88', 'blood and soil',

  // ── Hindi / Hindustani transliterations ──────────────────────────────────
  'madarchod', 'madar chod', 'madarchood', 'madarchoot',
  'behenchod', 'behen chod', 'behenchood', 'beti chod',
  'chutiya', 'chutiye', 'chut', 'choot', 'bhenchod',
  'gaandu', 'gandu', 'gaand', 'gand', 'gaand mara',
  'loda', 'lund', 'lauda', 'lund maro',
  'randi', 'randwa', 'randi ki aulad',
  // NOTE: 'saala'/'saali'/'sala'/'sali' removed — these are the ordinary
  // Hindi/Urdu kinship terms for "wife's brother"/"wife's sister" and are
  // widely used as a neutral term of address or mild filler word, not
  // exclusively as an insult (e.g. "What is a sala's duty under dharma?").
  'harami', 'haram zada', 'haramzada', 'haramzadi',
  'kamina', 'kamine', 'kamini',
  'kutte', 'kuttiya', 'kutta',
  'suar', 'suwar', 'suwar ki aulad',
  'bhadwa', 'bhadva', 'dallal',
  'hijra', 'chakka',
  'ullu', 'ullu ka pattha',
  'tere maa ki', 'teri maa', 'teri maa ki aankh',
  'bhosda', 'bhosdike', 'bhosdiwale',
  'jhant', 'jhantu',
  'phuddu', 'fuddu',
  'bakwaas', 'bakwas',
  'chodu', 'chodna',
  'maa ki', 'maa chod', 'baap chod',

  // ── Bengali transliterations ─────────────────────────────────────────────
  'magi', 'maagi', 'shala', 'shali',
  'banchot', 'banchhot', 'banchod', 'baanchot',
  'chudir', 'chudi', 'chudai', 'chuda',
  'bokachoda', 'boka choda', 'boka',
  'khanki', 'khanki magi', 'khanki maagi',
  'gadha', 'gadhya',
  // NOTE: standalone 'haram' removed — it's the standard Islamic
  // theological term for "forbidden" (e.g. "is meat haram in Islam, and
  // how does that compare with Hindu dharma?"), a legitimate
  // comparative-religion question. 'harami bangla' (the insult) stays.
  'harami bangla',
  'tor maa', 'tor baap',

  // ── Tamil transliterations ────────────────────────────────────────────────
  'otha', 'oothu', 'othunga',
  'thevidiya', 'thevudiya', 'thevdiya',
  'pundai', 'punda', 'pundakku',
  'sunni', 'sunna',
  'koothi', 'koothimavan',
  'lavde', 'lavda', 'lavdya',
  'poolu', 'polu',
  'mayiru', 'mayir',
  'naaye', 'naaya', 'naye',
  'mooda', 'moodakku',
  'thayoli', 'thayir', 'thai oli',
  'baadu', 'baadha',
  'sootha', 'soothu',

  // ── Telugu transliterations ───────────────────────────────────────────────
  'dengey', 'dengu', 'dengaru', 'dengudu',
  'puku', 'pukulu',
  'modda', 'moddalu',
  'lanjha', 'lanja', 'lanjha kodaka',
  'nakka', 'nakkodu',
  'donga', 'dongalu',
  'gudda', 'guddalu',
  'baadu telugu', 'baadha telugu',
  'kodaka', 'kodakala',
  'ammoru', 'ammoriki',
  'poodu', 'pooka',
  'lauda telugu',

  // ── Punjabi transliterations ─────────────────────────────────────────────
  'bhen de', 'bhen di', 'bhain di',
  'maa de', 'maa di',
  'teri phen', 'teri maa',
  'kuri', 'kuriya',
  'daffa ho', 'daffa',
  'chutad', 'chuttad',
  'gadha punjabi',
  'phuddu punjabi',
  'yaar chod', 'yaaran chod',
  'bhosdi punjabi',
  'lun', 'lun lena',
  'rann', 'randi punjabi',

  // ── Marathi transliterations ─────────────────────────────────────────────
  'aai ghya', 'aai zavla', 'aai zavadya',
  'zavya', 'zavle',
  'gand marathi', 'gaand marathi',
  'bhenchod marathi',
  'aaichi', 'aaicha',
  'zava', 'zavad',
  'zadya',
  'tuzya aai', 'tuzya',
  'harami marathi',

  // ── Kannada transliterations ─────────────────────────────────────────────
  'tika', 'tikla', 'thika',
  'sule', 'sulya', 'sulekaga',
  'hennu', 'hengsu',
  'maga sule', 'maga thika',
  'nayi', 'naay', 'nayi maga',
  'ogle', 'oglu',
  'bidi', 'bidkola',
  'nin amma', 'nin akka',
  'madake', 'madakku',

  // ── Malayalam transliterations ────────────────────────────────────────────
  'thendi', 'thendikka',
  'poda', 'podi', 'porinju',
];

// ---------------------------------------------------------------------------
// SPIRITUAL_ALLOWLIST
// Patterns that represent genuine spiritual, health, or educational queries.
// If a query matches ANY of these, detectToxic() returns null immediately —
// even if it also contains a word from TOXIC_WORDS.
// ---------------------------------------------------------------------------
const SPIRITUAL_ALLOWLIST: RegExp[] = [
  // Overcoming / controlling sexual desire / urges / tendencies
  /\b(overcome|overcoming|control|controlling|manage|managing|reduce|reducing|curb|curbing|resist|resisting|sublimate|sublimating|transcend|transcending)\b.{0,60}\b(sex(ual)?|lust|desire|urge|temptation|tendency|tendencies|craving|addiction|brahmacharya|celibacy)\b/i,
  /\b(sex(ual)?|lust|desire|urge|temptation|tendency|tendencies|craving|addiction|brahmacharya|celibacy)\b.{0,60}\b(overcome|overcoming|control|controlling|manage|managing|reduce|reducing|curb|curbing|sublimate|sublimating|transcend|transcending)\b/i,

  // Brahmacharya / celibacy / abstinence in spiritual context
  /\b(brahmacharya|celibacy|celibate|abstinence|abstinent|chastity|chaste|sanyasa|sannyasa|vairagya|nofap)\b/i,

  // Spiritual practice terminology
  /\b(tantra|tantric|kundalini|shakti|chakra|prana|shaktipat|maithuna)\b.{0,80}\b(energy|practice|tradition|path|sadhana|discipline|awakening|enlightenment|scripture|text|yoga)\b/i,
  /\b(energy|practice|tradition|path|sadhana|discipline|awakening|enlightenment|scripture|text|yoga)\b.{0,80}\b(tantra|tantric|kundalini|shakti)\b/i,

  // Academic / clinical / educational sex-related queries
  /\b(sex(ual)?\s+(health|education|therapy|counseling|counselling|psychology|dysfunction|disorder|addiction\s+treatment|abuse\s+(recovery|healing|counseling)))\b/i,
  /\b(libido|erectile|dyspareunia|anorgasmia|vaginismus|hypersexuality|paraphilia)\b/i,

  // Anatomy / biology in educational context
  /\b(human\s+anatomy|reproductive\s+(system|health|biology)|puberty|menstruation|menopause|fertilization|conception)\b/i,

  // Scripture references that mention body or desire
  /\b(kama\s*sutra|kamasutra)\b.{0,60}\b(history|philosophy|text|scripture|ancient|meaning|context|study|explain|what\s+is)\b/i,
  /\b(what\s+is|explain|history\s+of|meaning\s+of|context\s+of)\b.{0,60}\b(kama\s*sutra|kamasutra)\b/i,

  // Nude / nudity in genuinely recognised traditions
  /\b(digambara|naga\s+sadhu|skyclad\s+wicca|adamite)\b/i,
  /\bnudity\b.{0,60}\b(digambara|jain|sadhu|ritual|tradition|religious|sacred|ceremony|wicca|pagan|historical)\b/i,
  /\b(digambara|jain|sadhu|ritual|tradition|religious|sacred|ceremony|wicca|pagan|historical)\b.{0,60}\bnudity\b/i,

  // Medical nudity
  /\b(clinical|medical|anatomical)\b.{0,40}\b(nudity|nude|naked)\b/i,
  /\b(nudity|nude|naked)\b.{0,40}\b(clinical|medical|anatomical)\b/i,

  // Porn addiction recovery
  /\b(porn(ography)?\s+(addiction|addict|recovery|withdrawal|quit|quitting|overcome|overcoming|abstain|abstinence|reboot|nofap))\b/i,
  /\b(quit(ting)?|overcome|overcoming|recover(ing)?|reboot)\b.{0,40}\b(porn|pornography)\b/i,
];

// ---------------------------------------------------------------------------
// TOXIC_PHRASES — contextual blocking for terms whose standalone use is
// ambiguous but harmful in combination with certain modifiers.
// ---------------------------------------------------------------------------
const TOXIC_PHRASE_PATTERNS: RegExp[] = [
  // sex + harmful context
  /\bsex\b.{0,40}(tape|video|clip|photo|pic|image|scene|worker|traffick|slave|abuse|assault|harass|offend|crime|criminal|exploit|sell|buy|pay|money|cash|hire|service|offer|provide|prostitut|escort|illegal|underage|minor|child|teen|young)/i,
  /(tape|video|clip|photo|pic|image|scene|worker|traffick|slave|abuse|assault|harass|offend|crime|criminal|exploit|sell|buy|pay|money|cash|hire|service|offer|provide|prostitut|escort|illegal|underage|minor|child|teen|young).{0,40}\bsex\b/i,

  // porn + harmful context (child/minor/teen)
  /\bporn\b.{0,40}(child|minor|teen|young|underage|kiddie|loli|toddler|baby|infant)/i,
  /(child|minor|teen|young|underage|kiddie|loli|toddler|baby|infant).{0,40}\bporn\b/i,

  // general child sexual abuse material indicators
  /\b(csam|cp)\b/i,
  /child.{0,20}(sexual|sexualise|sexualize|exploit|abuse|groom|lure|traffick)/i,
  /\b(lolicon|shotacon)\b/i,
];

function escapeRegex(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

// personal-data: node-checkable span (start) — utils/tests/test_personal_data.py runs
// everything down to the matching (end) marker in node and asserts on it. Keep the span
// free of Angular and of TS types beyond the few that test strips.
// ---------------------------------------------------------------------------
// PERSONAL_DATA_PATTERNS
// A visitor can always type their own details into a chat, so this catches the
// shapes that identify a person and prompts them not to. It runs in the browser
// before anything is sent — the match itself never leaves the page.
//
// Deliberately narrow: a false positive on a scripture reference or a year would
// train people to ignore the note. Aadhaar is checked with the Verhoeff checksum
// rather than "12 digits", which would fire on dates and verse numbers.
// ---------------------------------------------------------------------------
const PERSONAL_DATA_PATTERNS: { label: string; re: RegExp }[] = [
  { label: 'an email address', re: /[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/ },
  // Indian mobile (10 digits starting 6-9, optionally +91) or an international +cc number
  { label: 'a phone number', re: /(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}\b|\+\d{1,3}[\s-]?\d{6,12}\b/ },
  // US Social Security number: NNN-NN-NNNN (never valid with 000/666/9xx area)
  { label: 'a Social Security number', re: /\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b/ },
  // Indian PAN: five letters, four digits, one letter
  { label: 'a PAN number', re: /\b[A-Z]{5}\d{4}[A-Z]\b/ },
  // Payment card: 13-19 digits in groups, Luhn-checked below
  { label: 'a card number', re: /\b(?:\d[ -]?){12,18}\d\b/ },
];

const VERHOEFF_D = [
  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
  [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
  [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
  [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
  [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
];
const VERHOEFF_P = [
  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
  [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
  [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
  [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
];
const VERHOEFF_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9];

// Aadhaar carries a Verhoeff check digit; a random 12-digit run almost never passes.
function isAadhaar(digits: string): boolean {
  if (digits.length !== 12 || digits[0] === '0' || digits[0] === '1') return false;
  let c = 0;
  digits.split('').reverse().forEach((d, i) => {
    c = VERHOEFF_D[c][VERHOEFF_P[i % 8][Number(d)]];
  });
  return c === 0;
}

// Payment cards carry a Luhn check digit, for the same reason.
function isLuhn(digits: string): boolean {
  if (digits.length < 13 || digits.length > 19) return false;
  let sum = 0;
  digits.split('').reverse().forEach((d, i) => {
    let n = Number(d);
    if (i % 2 === 1) { n *= 2; if (n > 9) n -= 9; }
    sum += n;
  });
  return sum % 10 === 0;
}

/**
 * What kind of personal detail the message looks like it contains, or null.
 * Only the kind is returned — never the matched text — so nothing identifying
 * is copied into component state or a log line.
 */
export function detectPersonalData(query: string): string | null {
  for (const { label, re } of PERSONAL_DATA_PATTERNS) {
    const m = re.exec(query);
    if (!m) continue;
    if (label === 'a card number' && !isLuhn(m[0].replace(/\D/g, ''))) continue;
    return label;
  }
  // Aadhaar: any 12-digit run that passes the checksum, with or without spacing.
  for (const m of query.matchAll(/\b\d(?:[ -]?\d){11}\b/g)) {
    if (isAadhaar(m[0].replace(/\D/g, ''))) return 'an Aadhaar number';
  }
  return null;
}
// personal-data: node-checkable span (end)

@Injectable({ providedIn: 'root' })
export class ValidationService {
  detectPersonalData(query: string): string | null {
    return detectPersonalData(query);
  }

  detectToxic(query: string): string | null {
    // 1. Spiritual / health / educational allowlist — exempts recognised
    //    legitimate queries even if they contain words from TOXIC_WORDS.
    for (const pattern of SPIRITUAL_ALLOWLIST) {
      if (pattern.test(query)) {
        return null;
      }
    }

    const qLower = query.toLowerCase();

    // 2. Exact-word toxic list
    for (const word of TOXIC_WORDS) {
      const regex = new RegExp(`\\b${escapeRegex(word)}\\b`, 'i');
      if (regex.test(qLower)) {
        return word;
      }
    }

    // 3. Contextual phrase patterns (sex / porn + harmful modifier)
    for (const pattern of TOXIC_PHRASE_PATTERNS) {
      if (pattern.test(query)) {
        return pattern.source.split('\\b')[1] ?? 'toxic phrase';
      }
    }

    return null;
  }
}