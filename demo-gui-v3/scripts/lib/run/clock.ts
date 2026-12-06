/*
 * The clock rule of stage 2 on the stored runs. ABISS's stage 2 (validators/sql_executability.py) removes a candidate
 * whose reference SQL reads the current date or time (db_datasets/sql_clock.py, reads_the_clock): its rows change from
 * day to day, so it cannot be an answer key; the other interpretation of an ambiguous candidate leaves with it (the pair
 * rule). The stored BIRD and Spider runs were made before that rule, so 12 ambiguous candidates whose reference reads the
 * clock passed stage 2 there and were accepted. The benchmark released with the paper drops them by the rule, and so do
 * the demo's data, with these functions: each such candidate becomes a removal at stage 2, written as the importer writes
 * one (generation.ts), and the steps' counts are recomputed from the traces.
 */

/** What ABISS's stage 2 records for a reference that reads the clock (the event's detail, as the importer keeps it). */
export const CLOCK_REASON = 'reference SQL reads the current date or time, so its rows can change from day to day'

/** The stage of the rule. */
export const CLOCK_STAGE = 2

interface Check {
  meaning: number | null
  outcome: 'pass' | 'fail'
  reasons: string[]
  partner_removed: boolean
  votes: unknown[]
}
interface StageRun {
  stage: number
  outcome: 'pass' | 'fail' | 'skipped' | 'unreached' | 'pending'
  checks: Check[]
}
export interface TraceQuestion {
  id: string
  meanings: { gt_sql: string | null }[]
  outcome: 'accepted' | 'rejected' | 'pending'
  rejected_at_stage?: number
  validation: StageRun[]
  [key: string]: unknown
}

export interface StageRunCounts {
  checked_records: number
  removed_records: number
  partner_records: number
  left_records: number
  removed_questions: number
}

/** A loose textual check of the clock ('now', CURRENT_DATE/TIME/TIMESTAMP), only to confirm the list of ABISS's check. */
export const looksLikeClock = (sql: string | null) => !!sql && /(['"`])now\1|\bcurrent_(date|time|timestamp)\b/i.test(sql)

/** obj with `key: value` placed right after `after` (the order of the importer's objects). */
function withKeyAfter<T extends object>(obj: T, after: string, key: string, value: unknown): T {
  const out: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(obj)) {
    if (k === key) continue
    out[k] = v
    if (k === after) out[key] = value
  }
  return out as T
}

/** The index row or the trace of a candidate, removed at stage 2. */
export const markRejected = <T extends object>(row: T): T =>
  withKeyAfter({ ...row, outcome: 'rejected' }, 'outcome', 'rejected_at_stage', CLOCK_STAGE)

/** Whether the trace already shows the removal by the clock rule. */
export const isClockRemoval = (q: TraceQuestion) =>
  q.outcome === 'rejected' &&
  q.rejected_at_stage === CLOCK_STAGE &&
  !!q.validation.find((s) => s.stage === CLOCK_STAGE)?.checks.some((c) => c.reasons.includes(CLOCK_REASON))

/**
 * The trace of an accepted candidate, removed at stage 2 because the references of the interpretations `clock` read the
 * clock: each of them fails with the rule's reason, every other interpretation is removed with its partner, and the
 * stages after 2 are not reached.
 */
export function rejectAtStage2(q: TraceQuestion, clock: number[]): TraceQuestion {
  if (q.outcome !== 'accepted') throw new Error(`${q.id}: only an accepted candidate can be removed (it is ${q.outcome})`)
  if (!clock.length || clock.some((m) => m < 0 || m >= q.meanings.length)) throw new Error(`${q.id}: interpretations ${clock} out of range`)
  const stage2 = q.validation.find((s) => s.stage === CLOCK_STAGE)
  if (!stage2 || stage2.outcome !== 'pass') throw new Error(`${q.id}: stage ${CLOCK_STAGE} is not a pass`)
  const meanings = q.meanings.length > 1 ? q.meanings.map((_, i) => i) : [null]
  const checks: Check[] = meanings.map((m) => {
    const reads = clock.includes(m ?? 0)
    return { meaning: m, outcome: reads ? 'fail' : 'pass', reasons: reads ? [CLOCK_REASON] : [], partner_removed: !reads, votes: [] }
  })
  const validation = q.validation.map((s): StageRun =>
    s.stage < CLOCK_STAGE ? s : s.stage === CLOCK_STAGE ? { stage: s.stage, outcome: 'fail', checks } : { stage: s.stage, outcome: 'unreached', checks: [] },
  )
  return markRejected({ ...q, validation })
}

/**
 * The counts of the steps of one collection, from the traces of its candidates (a record is one interpretation): those
 * the step checked, removed, removed with their partner, those left after it, and the candidates it removed. On the
 * stored runs they equal the counts that the importer took from the run.
 */
export function stageCounts(questions: TraceQuestion[], stages: number[]): Map<number, StageRunCounts> {
  const counts = new Map(stages.map((s) => [s, { checked_records: 0, removed_records: 0, partner_records: 0, left_records: 0, removed_questions: 0 }]))
  let left = 0
  for (const q of questions) {
    const n = q.meanings.length
    left += n
    if (q.outcome === 'rejected' && q.rejected_at_stage !== undefined) counts.get(q.rejected_at_stage)!.removed_questions++
    for (const s of q.validation) {
      if (s.outcome === 'unreached' || s.outcome === 'skipped' || s.outcome === 'pending') continue
      const c = counts.get(s.stage)
      if (!c) throw new Error(`${q.id}: stage ${s.stage} is not a step of the run`)
      c.checked_records += n
      for (const k of s.checks) {
        if (k.outcome === 'fail') c.removed_records += k.meaning === null ? n : 1
        if (k.partner_removed) c.partner_records++
      }
    }
  }
  for (const s of stages) {
    const c = counts.get(s)!
    left -= c.removed_records + c.partner_records
    c.left_records = left
  }
  return counts
}
