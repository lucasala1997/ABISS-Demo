import { describe, expect, it } from 'vitest'
import { CLOCK_REASON, isClockRemoval, looksLikeClock, markRejected, rejectAtStage2, stageCounts, type TraceQuestion } from './clock'

const pass = (stage: number, meanings: (number | null)[]) => ({
  stage,
  outcome: 'pass' as const,
  checks: meanings.map((meaning) => ({ meaning, outcome: 'pass' as const, reasons: [], partner_removed: false, votes: [] })),
})

/** an ambiguous candidate accepted after every step (5, 7 and 8 do not apply to it) */
const accepted = (): TraceQuestion => ({
  id: 'q1',
  meanings: [{ gt_sql: "SELECT COUNT(*) FROM event WHERE datetime(event_date) > datetime('now')" }, { gt_sql: "SELECT COUNT(*) FROM event WHERE status = 'Open'" }],
  outcome: 'accepted',
  generation: [],
  validation: [
    pass(0, [null]), pass(1, [null]), pass(2, [0, 1]), pass(3, [null]), pass(4, [0, 1]),
    { stage: 5, outcome: 'skipped', checks: [] }, pass(6, [0, 1]),
    { stage: 7, outcome: 'skipped', checks: [] }, { stage: 8, outcome: 'skipped', checks: [] },
    pass(9, [null]), pass(10, [null]),
  ],
  provenance: 'logged',
})
const STAGES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

describe('the clock rule of stage 2', () => {
  it('removes the candidate at stage 2: the interpretation that reads the clock fails, the other leaves with it', () => {
    const q = rejectAtStage2(accepted(), [0])
    expect(q.outcome).toBe('rejected')
    expect(q.rejected_at_stage).toBe(2)
    expect(Object.keys(q)).toEqual(['id', 'meanings', 'outcome', 'rejected_at_stage', 'generation', 'validation', 'provenance'])
    expect(q.validation[2]).toEqual({
      stage: 2,
      outcome: 'fail',
      checks: [
        { meaning: 0, outcome: 'fail', reasons: [CLOCK_REASON], partner_removed: false, votes: [] },
        { meaning: 1, outcome: 'pass', reasons: [], partner_removed: true, votes: [] },
      ],
    })
    expect(q.validation.slice(0, 2)).toEqual(accepted().validation.slice(0, 2))
    expect(q.validation.slice(3).every((s) => s.outcome === 'unreached' && s.checks.length === 0)).toBe(true)
    expect(isClockRemoval(q)).toBe(true)
    expect(isClockRemoval(accepted())).toBe(false)
  })

  it('fails both interpretations when both read the clock', () => {
    const checks = rejectAtStage2(accepted(), [0, 1]).validation[2].checks
    expect(checks.map((c) => [c.outcome, c.partner_removed])).toEqual([['fail', false], ['fail', false]])
  })

  it('refuses a candidate that is not accepted', () => {
    expect(() => rejectAtStage2(rejectAtStage2(accepted(), [0]), [0])).toThrow(/only an accepted candidate/)
  })

  it('places rejected_at_stage right after outcome in an index row', () => {
    expect(Object.keys(markRejected({ id: 'q1', outcome: 'accepted', meanings: 2 }))).toEqual(['id', 'outcome', 'rejected_at_stage', 'meanings'])
  })

  it('counts the records of each step from the traces', () => {
    const before = stageCounts([accepted()], STAGES)
    expect(before.get(2)).toEqual({ checked_records: 2, removed_records: 0, partner_records: 0, left_records: 2, removed_questions: 0 })
    expect(before.get(10)?.left_records).toBe(2)
    const after = stageCounts([rejectAtStage2(accepted(), [0])], STAGES)
    expect(after.get(2)).toEqual({ checked_records: 2, removed_records: 1, partner_records: 1, left_records: 0, removed_questions: 1 })
    expect(after.get(3)).toEqual({ checked_records: 0, removed_records: 0, partner_records: 0, left_records: 0, removed_questions: 0 })
  })

  it('sees the clock in the forms of the stored references, not in a column or a word', () => {
    for (const sql of ["datetime('now')", "julianday('now')", "date('now', '-5 years')", "strftime('%Y', 'now')", 'hire_date < CURRENT_DATE', 'date("now")'])
      expect(looksLikeClock(sql)).toBe(true)
    for (const sql of ['SELECT datetime(event_date) FROM event', "SELECT * FROM t WHERE note = 'nowhere'", 'SELECT current_status FROM t', null])
      expect(looksLikeClock(sql)).toBe(false)
  })
})
