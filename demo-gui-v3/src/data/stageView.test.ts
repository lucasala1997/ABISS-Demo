import fs from 'node:fs'
import path from 'node:path'
import { describe, expect, it } from 'vitest'
import type { QuestionDetail } from './detailSchema'
import type { QuestionIndexRow, ValidationStage } from './schema'
import { defaultStop, replaySteps, stageApplies, stopState, trackStates } from './stageView'

const fixtures = path.resolve(__dirname, '../../tests/fixtures')
const { questions, stages }: { questions: QuestionDetail[]; stages: ValidationStage[] } = JSON.parse(fs.readFileSync(path.join(fixtures, 'details_cut.json'), 'utf8'))
const cases: Record<string, string> = JSON.parse(fs.readFileSync(path.join(fixtures, 'run_cut/cases.json'), 'utf8'))
const q = (name: string) => questions.find((x) => x.id === cases[name])!
const row = (x: QuestionDetail) => ({ type: x.type, subcategory: x.subcategory, outcome: x.outcome, rejected_at_stage: x.rejected_at_stage }) as QuestionIndexRow

describe('replaySteps', () => {
  it('goes through the generation, then the stages up to the one that rejects', () => {
    const steps = replaySteps(q('rejected_stage_7'))
    expect(steps.slice(0, 1)).toEqual([{ kind: 'generation', index: 0 }])
    expect(steps.filter((s) => s.kind === 'stage').map((s) => s.stage)).toEqual([1, 2, 3, 4, 5, 6, 7])
  })

  it('goes through the ten stages of an accepted question, those that do not apply included', () => {
    const steps = replaySteps(q('accepted_ambiguous'))
    expect(steps.filter((s) => s.kind === 'generation')).toHaveLength(3)
    expect(steps.filter((s) => s.kind === 'stage').map((s) => s.stage)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
  })

  it('shows the check before stage 1 only for a question it stops', () => {
    expect(replaySteps(q('rejected_stage_0')).filter((s) => s.kind === 'stage').map((s) => s.stage)).toEqual([0])
  })
})

describe('stopState', () => {
  const x = q('rejected_stage_7')

  it('gives the outcome of a stop the replay has reached', () => {
    expect(stopState(x, 7, true)).toBe('fail')
    expect(stopState(x, 3, true)).toBe('pass')
    expect(stopState(x, 2, true)).toBe('skipped')
    expect(stopState(x, 9, true)).toBe('unreached')
  })

  it('hides a stop the replay has not reached yet', () => {
    for (let n = 0; n <= 10; n++) expect(stopState(x, n, false)).toBe('hidden')
  })
})

describe('defaultStop', () => {
  it('opens the stage that rejects, else the first stage with votes', () => {
    expect(defaultStop(q('rejected_stage_7'))).toBe(7)
    expect(defaultStop(q('rejected_stage_2'))).toBe(2)
    expect(defaultStop(q('accepted_ambiguous'))).toBe(3)
  })
})

describe('stageApplies', () => {
  it('follows the types and, where a stage names them, the subcategories', () => {
    expect(stageApplies(stages[7], 'unanswerable', 'improper')).toBe(true)
    expect(stageApplies(stages[7], 'ambiguous', 'scope')).toBe(false)
    expect(stageApplies(stages[5], 'answerable', 'ans_with_evidence')).toBe(true)
    expect(stageApplies(stages[5], 'answerable', 'ans_without_evidence')).toBe(false)
  })
})

describe('trackStates', () => {
  it('draws the ten notches of a card from the index alone', () => {
    expect(trackStates(row(q('rejected_stage_7')), stages)).toEqual(['pass', 'skipped', 'pass', 'skipped', 'skipped', 'skipped', 'fail', 'off', 'off', 'off'])
    expect(trackStates(row(q('accepted_ambiguous')), stages)).toEqual(['pass', 'pass', 'pass', 'pass', 'skipped', 'pass', 'skipped', 'skipped', 'pass', 'pass'])
    expect(trackStates(row(q('rejected_stage_0')), stages)).toEqual(Array(10).fill('off'))
  })
})
