const TOPIC_PATTERNS: { pattern: RegExp; label: string }[] = [
  { pattern: /\bexpress\s+entry\b/i, label: 'Express Entry' },
  { pattern: /\bprovincial\s+nominee\b|\bpn[pt]\b/i, label: 'Provincial Nominee Program' },
  { pattern: /\bstudy\s+permit\b|\bstudent\s+visa\b/i, label: 'Study permit' },
  { pattern: /\bpost[- ]?graduation\s+work\s+permit\b|\bpgwp\b/i, label: 'PGWP' },
  { pattern: /\bwork\s+permit\b|\bopen\s+work\s+permit\b|\bclosed\s+work\s+permit\b/i, label: 'Work permit' },
  { pattern: /\bvisitor\s+visa\b|\btemporary\s+resident\s+visa\b|\btrv\b/i, label: 'Visitor visa' },
  { pattern: /\bpermanent\s+residen(?:cy|t)\b|\bpr\b/i, label: 'Permanent residence' },
  { pattern: /\bfamily\s+sponsor(?:ship)?\b|\bspousal\s+sponsor(?:ship)?\b/i, label: 'Family sponsorship' },
  { pattern: /\bcitizenship\b|\bcitizen(?:ship)?\s+application\b/i, label: 'Citizenship' },
  { pattern: /\brefugee\b|\basylum\b/i, label: 'Refugee & asylum' },
  { pattern: /\bbusiness\s+immigration\b|\bstart[- ]?up\s+visa\b|\binvestor\b/i, label: 'Business immigration' },
  { pattern: /\bsuper\s+visa\b/i, label: 'Super visa' },
  { pattern: /\blmia\b|\blabour\s+market\s+impact\b/i, label: 'LMIA' },
  { pattern: /\biec\b|\binternational\s+experience\s+canada\b/i, label: 'IEC' },
  { pattern: /\bcec\b|\bcanadian\s+experience\s+class\b/i, label: 'Canadian Experience Class' },
  { pattern: /\bfsw\b|\bfederal\s+skilled\s+worker\b/i, label: 'Federal Skilled Worker' },
  { pattern: /\bproof\s+of\s+funds\b|\bsettlement\s+funds\b/i, label: 'Proof of funds' },
  { pattern: /\bbiometric(?:s)?\b/i, label: 'Biometrics' },
  { pattern: /\bmedical\s+exam(?:ination)?\b/i, label: 'Medical exam' },
  { pattern: /\bpolice\s+certificate\b|\bcriminal\s+record\b/i, label: 'Police certificate' },
];

const INTENT_SUFFIXES: { pattern: RegExp; suffix: string }[] = [
  { pattern: /\b(processing\s+time|how\s+long|timeline|wait\s+time)\b/i, suffix: 'processing time' },
  { pattern: /\b(requirement|eligible|eligibility|qualify|criteria)\b/i, suffix: 'eligibility' },
  { pattern: /\b(document|paperwork|checklist|what\s+do\s+i\s+need)\b/i, suffix: 'documents' },
  { pattern: /\b(cost|fee|price|how\s+much)\b/i, suffix: 'fees' },
  { pattern: /\b(apply|application|how\s+to\s+apply|submit)\b/i, suffix: 'application' },
  { pattern: /\b(refus|denied|reject|appeal)\b/i, suffix: 'refusal & appeals' },
  { pattern: /\b(extend|renew|extension)\b/i, suffix: 'extension' },
  { pattern: /\b(transfer|change\s+school|dli)\b/i, suffix: 'school changes' },
  { pattern: /\b(job\s+offer|employer)\b/i, suffix: 'job offer' },
  { pattern: /\b(language\s+test|ielts|celpip|tef|tcf)\b/i, suffix: 'language requirements' },
  { pattern: /\b(crs|comprehensive\s+ranking|score|points)\b/i, suffix: 'CRS score' },
  { pattern: /\b(invitation|ita|draw)\b/i, suffix: 'invitation to apply' },
];

const LEADING_NOISE =
  /^(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|please|thanks|thank\s+you|can\s+you|could\s+you|would\s+you|i\s+want\s+to\s+know|i\s+need\s+to\s+know|tell\s+me|help\s+me|i\s+have\s+a\s+question\s+about|i\s+was\s+wondering|what\s+is|what\s+are|how\s+do\s+i|how\s+can\s+i|how\s+does|where\s+do\s+i|when\s+can\s+i|is\s+it\s+possible|do\s+i\s+need|am\s+i\s+eligible)\b[\s,!?-]*/gi;

const MAX_TITLE_LENGTH = 42;

function detectTopic(text: string): string | null {
  for (const { pattern, label } of TOPIC_PATTERNS) {
    if (pattern.test(text)) return label;
  }
  return null;
}

function detectIntentSuffix(text: string): string | null {
  for (const { pattern, suffix } of INTENT_SUFFIXES) {
    if (pattern.test(text)) return suffix;
  }
  return null;
}

function titleCase(value: string): string {
  return value
    .split(/\s+/)
    .map((word) => {
      if (word.length <= 3 && !/^[A-Z]{2,}$/.test(word)) {
        return word.toLowerCase();
      }
      return word.charAt(0).toUpperCase() + word.slice(1).toLowerCase();
    })
    .join(' ')
    .replace(/\b(Iec|Pgwp|Lmia|Crs|Trv|Pr|Pnp)\b/g, (m) => m.toUpperCase());
}

function truncateAtWord(value: string, maxLength: number): string {
  if (value.length <= maxLength) return value;
  const truncated = value.slice(0, maxLength);
  const lastSpace = truncated.lastIndexOf(' ');
  if (lastSpace > maxLength * 0.5) {
    return `${truncated.slice(0, lastSpace).trim()}…`;
  }
  return `${truncated.trim()}…`;
}

function fallbackTitle(message: string): string {
  let cleaned = message.trim().replace(/\s+/g, ' ');
  cleaned = cleaned.replace(LEADING_NOISE, '').trim();
  cleaned = cleaned.replace(/[?!.]+$/, '').trim();

  if (!cleaned) {
    return 'Immigration question';
  }

  const words = cleaned.split(/\s+/).filter(Boolean);
  const meaningful = words.slice(0, 6).join(' ');
  return truncateAtWord(titleCase(meaningful), MAX_TITLE_LENGTH);
}

/** Builds a short sidebar title from the user's first message. */
export function generateChatName(firstMessage: string): string {
  const text = firstMessage.trim().replace(/\s+/g, ' ');
  if (!text) return 'New chat';

  const topic = detectTopic(text);
  const intent = detectIntentSuffix(text);

  if (topic && intent) {
    return truncateAtWord(`${topic} — ${intent}`, MAX_TITLE_LENGTH);
  }

  if (topic) {
    if (/\?$/.test(text) || /\b(what|how|when|where|why|can|should|is|are|do|does)\b/i.test(text)) {
      return truncateAtWord(`${topic} question`, MAX_TITLE_LENGTH);
    }
    return truncateAtWord(topic, MAX_TITLE_LENGTH);
  }

  if (intent) {
    return truncateAtWord(titleCase(intent), MAX_TITLE_LENGTH);
  }

  return fallbackTitle(text);
}
