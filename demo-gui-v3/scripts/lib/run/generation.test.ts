import path from 'node:path'
import { describe, expect, it } from 'vitest'
import { parseQuestionsFile, type QuestionDetail } from '../../../src/data/detailSchema'
import { ROOT, readJson } from '../cli'
import { buildGeneration } from './generation'
import { assertSameKept, recordRemovals } from './outcomes'
import { loadRunPackage } from './raw'

const CUT = path.join(ROOT, 'tests/fixtures/run_cut')
const cases: Record<string, string> = readJson(path.join(CUT, 'cases.json'))
const d = readJson(path.join(ROOT, 'tests/fixtures/demo_april.json'))
const COLLECTION = { id: 'BIRD', source: 'test cut' }
const pkg = () => loadRunPackage(CUT)
const built = buildGeneration(pkg(), d, COLLECTION)
const all = [...built.files.values()].flatMap((f) => f.questions)
const q = (name: string): QuestionDetail => {
  const found = all.find((x) => x.id === cases[name])
  if (!found) throw new Error(`case ${name} is not in the cut`)
  return found
}
const stage = (x: QuestionDetail, n: number) => x.validation.find((s) => s.stage === n)!

describe('the cut of the real run', () => {
  it('gives the removals of the run and the questions of its question file', () => {
    const p = pkg()
    const removals = recordRemovals(p.tracking)
    expect(removals.get('q_2ede2cf3f62f5ae7_0')).toEqual({ stage: 7, partner: false })
    expect(removals.get(`q_${cases.partner_removed_stage_6}_0`)).toEqual({ stage: 6, partner: true })
    expect(() => assertSameKept(p.candidates, removals, p.kept)).not.toThrow()
    expect(() => assertSameKept(p.candidates, removals, p.kept.slice(1))).toThrow(new RegExp(p.kept[0].question_id))
  })
})

describe('buildGeneration', () => {
  it('writes one valid file per database and subcategory', () => {
    expect(all).toHaveLength(Object.keys(cases).length)
    for (const [name, file] of built.files) {
      expect(name).toBe(`${file.db_id}/${file.subcategory}.json`)
      expect(parseQuestionsFile(file).ok ? [] : parseQuestionsFile(file)).toEqual([])
    }
  })

  it('indexes every question with its outcome', () => {
    const row = (name: string) => built.index.find((r) => r.id === cases[name])
    expect(row('rejected_stage_7')).toMatchObject({ collection: 'BIRD', db_id: 'california_schools', subcategory: 'missing_external_knowledge', type: 'unanswerable', outcome: 'rejected', rejected_at_stage: 7, meanings: 1 })
    expect(row('accepted_ambiguous')).toMatchObject({ subcategory: 'scope', type: 'ambiguous', outcome: 'accepted', meanings: 2 })
    expect(row('accepted_ambiguous')?.rejected_at_stage).toBeUndefined()
    for (let n = 0; n <= 10; n++) expect(row(`rejected_stage_${n}`)?.rejected_at_stage).toBe(n)
    expect(built.generators).toEqual(d.models.council)
  })

  it('stops a rejected question at its stage: the later stages are not reached, those of other types are skipped', () => {
    const x = q('rejected_stage_7')
    expect(x.rejected_at_stage).toBe(7)
    expect([8, 9, 10].map((n) => stage(x, n).outcome)).toEqual(['unreached', 'unreached', 'unreached'])
    expect([2, 4, 5, 6].map((n) => stage(x, n).outcome)).toEqual(['skipped', 'skipped', 'skipped', 'skipped'])
    expect([1, 3].map((n) => stage(x, n).outcome)).toEqual(['pass', 'pass'])
    expect(stage(x, 7).outcome).toBe('fail')
  })

  it('shows at stage 7 the query of each model and the judgment of the council on it', () => {
    const votes = stage(q('rejected_stage_7'), 7).checks[0].votes
    expect(votes).toHaveLength(3)
    const removing = votes.filter((v) => v.vote === 'fail')
    expect(removing).toHaveLength(1)
    expect(removing[0]).toMatchObject({ model: 'NVIDIA-Nemotron-3-Super-120B-A12B-FP8', judged_valid: true, executes: true, row_count: 7359 })
    expect(removing[0].sql).toMatch(/^SELECT/)
    expect(removing[0].judgments).toHaveLength(3)
    expect(votes.find((v) => v.model === 'GPT-OSS-120B')).toMatchObject({ wrote_question: true, judged_valid: false })
    expect(votes.find((v) => v.model === 'Qwen3.5-122B-A10B-FP8')).toMatchObject({ row_count: 0, vote: 'pass' })
    expect(votes.find((v) => v.model === 'Qwen3.5-122B-A10B-FP8')?.judgments).toBeUndefined()
  })

  it('keeps the two interpretations of an ambiguous question, each with its own checks where the stage judges them apart', () => {
    const x = q('accepted_ambiguous')
    expect(x.meanings).toHaveLength(2)
    expect(x.meanings.map((m) => m.record_id)).toEqual([`q_${x.id}_0`, `q_${x.id}_1`])
    expect(x.meanings.every((m) => m.hidden_knowledge && m.gt_sql && m.feedback === null)).toBe(true)
    expect(stage(x, 6).checks.map((c) => c.meaning)).toEqual([0, 1])
    expect(stage(x, 4).checks.map((c) => c.meaning)).toEqual([0, 1])
    expect(stage(x, 3).checks.map((c) => c.meaning)).toEqual([null])
    expect(stage(x, 9).checks[0].votes.every((v) => v.against !== undefined)).toBe(true)
    expect(x.generation).toEqual([
      { step: 'question', model: x.generator_model, meaning: null },
      { step: 'sql', model: x.generator_model, meaning: 0 },
      { step: 'sql', model: x.generator_model, meaning: 1 },
    ])
  })

  it('marks the interpretation removed only because the other one was', () => {
    const s = stage(q('partner_removed_stage_6'), 6)
    expect(s.outcome).toBe('fail')
    expect(s.checks.map((c) => [c.meaning, c.outcome, c.partner_removed])).toEqual([[0, 'pass', true], [1, 'fail', false]])
    expect(s.checks[1].reasons[0]).toMatch(/^no council model other than the writer reached the reference/)
  })

  it('gives the reason the run wrote where a stage has no votes', () => {
    expect(stage(q('rejected_stage_2'), 2).checks[0].reasons[0]).toMatch(/^reference SQL /)
    expect(stage(q('rejected_stage_1'), 1).checks[0].reasons).toHaveLength(1)
    expect(stage(q('rejected_stage_0'), 0).outcome).toBe('fail')
  })

  it('puts the expected feedback of an unanswerable question in its own field', () => {
    const x = q('accepted_unanswerable')
    expect(x.meanings).toHaveLength(1)
    expect(x.meanings[0]).toMatchObject({ hidden_knowledge: null, gt_sql: null })
    expect(x.meanings[0].feedback).toBeTruthy()
  })

  it('checks stage 5 only on the questions with evidence', () => {
    expect(stage(q('accepted_answerable_with_evidence'), 5).outcome).toBe('pass')
    expect(stage(q('rejected_stage_6'), 5).outcome).toBe('skipped')
    expect(q('accepted_answerable_with_evidence').evidence.length).toBeGreaterThan(0)
  })

  it('leaves no server path in what it writes', () => {
    expect(JSON.stringify([...built.files.values()])).not.toMatch(/\/mnt\//)
    expect(JSON.stringify(built.stages)).not.toMatch(/\/mnt\//)
  })

  it('describes the eleven steps of the run, with what each did in this collection', () => {
    expect(built.stages.map((s) => s.id)).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    expect(built.stages[6]).toMatchObject({ name: 'Information sufficiency', decision_rule: 'any_keeps', applies_to: ['answerable', 'ambiguous'] })
    expect(built.stages[0].pre_check).toBe(true)
    expect(built.stages[7].run_counts?.BIRD).toMatchObject({ removed_records: 1, removed_questions: 1, partner_records: 0 })
    expect(built.stages[6].run_counts?.BIRD).toMatchObject({ removed_records: 2, partner_records: 1, removed_questions: 2 })
    expect(built.stages[10].run_counts?.BIRD.left_records).toBe(pkg().kept.length)
  })

  it('is what the fixture of the screens holds (tests/fixtures/details_cut.json): rebuild it when the import changes', () => {
    expect(readJson(path.join(ROOT, 'tests/fixtures/details_cut.json'))).toEqual(JSON.parse(JSON.stringify({ questions: all, stages: built.stages })))
  })

  it('stops when a decision it recomputes from the votes differs from the decision of the run', () => {
    const p = pkg()
    const s3 = p.tracking.stages.find((s) => s.stage_name === 'category_conformance')!
    const target = s3.question_votes.find((v) => v.aggregate_result && v.votes.filter((m) => !m.wrote_question).every((m) => m.vote === true))!
    for (const m of target.votes) m.vote = false
    expect(() => buildGeneration(p, d, COLLECTION)).toThrow(/category_conformance[\s\S]*q_[0-9a-f]{16}_\d/)
  })

  it('stops on a stage the description of the formats does not have', () => {
    const p = pkg()
    p.tracking.stages[3].stage_name = 'new_stage'
    expect(() => buildGeneration(p, d, COLLECTION)).toThrow(/new_stage/)
  })
})
