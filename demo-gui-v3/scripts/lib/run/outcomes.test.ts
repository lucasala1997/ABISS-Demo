import { describe, expect, it } from 'vitest'
import { assertSameKept, recordRemovals } from './outcomes'
import type { RunRecord, StageResultRaw, Tracking } from './raw'

const stage = (stage_name: string, over: Partial<StageResultRaw>): StageResultRaw => ({ stage_name, validities: [], question_votes: [], events: [], attempt_judgments: [], challenger_attempts: [], ...over })
const event = (kind: string, question_id: string) => ({ event: kind, db_id: 'db', question_text: 'q', question_id, ambiguity_group_id: null, detail: 'why' })
const votes = (question_id: string, aggregate_result: boolean) => ({ question_index: 0, question_text: 'q', votes: [], aggregate_result, question_id })
const record = (question_id: string) => ({ question_id }) as RunRecord

// listed out of order on purpose: the steps are read in the order of the pipeline
const tracking: Tracking = {
  stages: [
    stage('category_conformance', { question_votes: [votes('q_c_0', false), votes('q_d_0', true), votes('q_e_0', true)] }),
    stage('sql_executability', { events: [event('reference_sql_failed', 'q_a_0'), event('group_partner_removed', 'q_a_1'), event('interpretations_not_distinct', 'q_b_0')] }),
    stage('gt_satisfaction', { question_votes: [votes('q_d_0', false), votes('q_e_0', true)], events: [event('group_partner_removed', 'q_d_1')] }),
  ],
  generation_answers: [],
  run_manifest: null,
}

describe('recordRemovals', () => {
  const r = recordRemovals(tracking)

  it('reads the removals of a stage without votes from its events', () => {
    expect(r.get('q_a_0')).toEqual({ stage: 2, partner: false })
    expect(r.get('q_b_0')).toEqual({ stage: 2, partner: false })
  })

  it('marks the other interpretation as removed by the pair rule', () => {
    expect(r.get('q_a_1')).toEqual({ stage: 2, partner: true })
    expect(r.get('q_d_1')).toEqual({ stage: 4, partner: true })
  })

  it('reads the removals of a council stage from the decision on its votes', () => {
    expect(r.get('q_c_0')).toEqual({ stage: 3, partner: false })
    expect(r.get('q_d_0')).toEqual({ stage: 4, partner: false })
    expect(r.has('q_e_0')).toBe(false)
  })
})

describe('assertSameKept', () => {
  const candidates = ['q_a_0', 'q_a_1', 'q_b_0', 'q_c_0', 'q_d_0', 'q_d_1', 'q_e_0'].map(record)

  it('accepts a question file with exactly the questions that no stage removed', () => {
    expect(() => assertSameKept(candidates, recordRemovals(tracking), [record('q_e_0')])).not.toThrow()
  })

  it('names the question that the run kept and the import removed, or the other way round', () => {
    expect(() => assertSameKept(candidates, recordRemovals(tracking), [])).toThrow(/q_e_0/)
    expect(() => assertSameKept(candidates, recordRemovals(tracking), [record('q_e_0'), record('q_c_0')])).toThrow(/q_c_0/)
  })
})
