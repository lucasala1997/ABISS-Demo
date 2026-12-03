import path from 'node:path'
import { describe, expect, it } from 'vitest'
import { parseDialoguesFile } from '../../../src/data/detailSchema'
import { parseDemoData, type UserTurn } from '../../../src/data/schema'
import { ROOT, readJson } from '../cli'
import { applyDialogues } from './apply'
import { legacyDialogues } from './legacy'

const demo = () => readJson(path.join(ROOT, 'tests/fixtures/demo_april.json'))
const built = legacyDialogues(demo())
const file = built.files.get('debit_card_specializing/scope.json')!
const runs = file.dialogues[0].runs
const userTurn = (mode: string, meaning: number) => runs.find((r) => r.mode === mode && r.meaning === meaning)!.turns.find((t): t is UserTurn => t.role === 'simulated_user')!

describe('legacyDialogues', () => {
  it('turns the recorded dialogue of the earlier run into one valid file', () => {
    expect([...built.files.keys()]).toEqual(['debit_card_specializing/scope.json'])
    expect(parseDialoguesFile(file).ok ? [] : parseDialoguesFile(file)).toEqual([])
    expect(file.dialogues[0].question_id).toBe('legacy_ex_scope')
    expect(runs.map((r) => [r.mode, r.meaning])).toEqual([['ground_truth', 0], ['predicted', 0], ['taxonomy_only', 0], ['taxonomy_free', 0], ['ground_truth', 1]])
  })

  it('keeps the contest that chose the reply of the simulated user', () => {
    const t = userTurn('ground_truth', 0)
    expect(Object.values(t.contest!.wins).sort((a, b) => b - a)).toEqual([5, 3, 1])
    expect(t.contest!.winner).toBe('Qwen3.5-122B-A10B-FP8')
    expect(t.contest!.judgments).toHaveLength(9)
  })

  it('marks the reply of the second interpretation as written by hand, with the notes on where it comes from', () => {
    const t = userTurn('ground_truth', 1)
    expect(t).toMatchObject({ by_hand: true, votes: [] })
    const run = runs[4]
    expect(run.correct).toBe(false)
    expect(run.origin_note).toMatch(/written by hand/)
    expect(run.outcome_note).toMatch(/62 rows/)
    expect(run.reference_sql).toMatch(/SELECT/)
    expect(run.turns.map((x) => x.role)).toEqual(['agent', 'simulated_user', 'agent'])
  })

  it('names the two interpretations as the recorded branches do, and shows no times', () => {
    expect(file.dialogues[0].question.meanings.map((m) => m.label)).toEqual(['All segments combined', 'Each segment separately'])
    expect(JSON.stringify(file)).not.toMatch(/latency/)
  })

  it('is what the fixture of the screens holds (tests/fixtures/dialogues_cut.json)', () => {
    expect(readJson(path.join(ROOT, 'tests/fixtures/dialogues_cut.json')).legacy).toEqual(JSON.parse(JSON.stringify([...built.files.values()])))
  })

  it('adds the question to the index as a question of the earlier run, with its outcomes', () => {
    expect(built.legacyRows).toHaveLength(1)
    expect(built.legacyRows[0]).toMatchObject({ id: 'legacy_ex_scope', run: 'legacy', collection: 'BIRD', db_id: 'debit_card_specializing', subcategory: 'scope', meanings: 2, generator_model: null })
    expect(built.legacyRows[0].benchmarked).toEqual([{ system: 'mistral-small-3.2-24b', results: { ground_truth: [true, false], predicted: [false, null], taxonomy_only: [false, null], taxonomy_free: [false, null] } }])
    const d = applyDialogues({ ...demo(), collections: [{ id: 'BIRD', name: 'BIRD', status: 'replay', source: 's', n_databases: 5 }] }, built, 'BIRD')
    expect(parseDemoData(d).ok ? [] : parseDemoData(d)).toEqual([])
    expect(d.question_index!.map((r) => r.id)).toEqual(['legacy_ex_scope'])
  })
})
