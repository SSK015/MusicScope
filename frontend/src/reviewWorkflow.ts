export type ReviewStatus = 'unreviewed' | 'accepted' | 'rejected';

export type ReviewWorkflowEvent = {
  review_status?: ReviewStatus;
  verified?: boolean;
  confidence?: number | null;
  original?: unknown;
};

export const DEFAULT_REVIEW_THRESHOLD = 0.6;

function isConfidenceScore(value: unknown): value is number {
  return typeof value === 'number'
    && Number.isFinite(value)
    && value >= 0
    && value <= 1;
}

export function normalizeReviewThreshold(threshold = DEFAULT_REVIEW_THRESHOLD): number {
  if (!Number.isFinite(threshold)) return DEFAULT_REVIEW_THRESHOLD;
  return Math.min(1, Math.max(0, threshold));
}

export function reviewStatus(event: ReviewWorkflowEvent): ReviewStatus {
  if (event.review_status === 'unreviewed'
    || event.review_status === 'accepted'
    || event.review_status === 'rejected') {
    return event.review_status;
  }
  return event.verified === true ? 'accepted' : 'unreviewed';
}

function originalConfidence(original: unknown): number | null {
  if (typeof original !== 'object' || original === null || Array.isArray(original)) return null;
  const confidence = (original as Record<string, unknown>).confidence;
  return isConfidenceScore(confidence) ? confidence : null;
}

export function reviewScore(event: ReviewWorkflowEvent): number | null {
  if (isConfidenceScore(event.confidence)) return event.confidence;
  return originalConfidence(event.original);
}

export function reviewQueue<T extends ReviewWorkflowEvent>(
  events: readonly T[],
  threshold = DEFAULT_REVIEW_THRESHOLD,
): T[] {
  const limit = normalizeReviewThreshold(threshold);
  return events.filter((event) => {
    const score = reviewScore(event);
    return reviewStatus(event) === 'unreviewed' && score !== null && score < limit;
  });
}

export type ReviewProgress = {
  total: number;
  reviewed: number;
  accepted: number;
  rejected: number;
  remaining: number;
};

export function reviewProgress<T extends ReviewWorkflowEvent>(
  events: readonly T[],
  threshold = DEFAULT_REVIEW_THRESHOLD,
): ReviewProgress {
  const limit = normalizeReviewThreshold(threshold);
  let accepted = 0;
  let rejected = 0;
  let remaining = 0;

  for (const event of events) {
    const score = reviewScore(event);
    if (score === null || score >= limit) continue;
    switch (reviewStatus(event)) {
      case 'accepted': accepted += 1; break;
      case 'rejected': rejected += 1; break;
      case 'unreviewed': remaining += 1; break;
    }
  }

  const reviewed = accepted + rejected;
  return { total: reviewed + remaining, reviewed, accepted, rejected, remaining };
}

export function highConfidenceCandidates<T extends ReviewWorkflowEvent>(
  events: readonly T[],
  threshold = DEFAULT_REVIEW_THRESHOLD,
): T[] {
  const limit = normalizeReviewThreshold(threshold);
  return events.filter((event) => reviewStatus(event) === 'unreviewed'
    && isConfidenceScore(event.confidence)
    && event.confidence >= limit);
}
