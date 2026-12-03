import path from 'node:path'
import { describe, expect, it } from 'vitest'
import { parseDialoguesFile } from '../../../src/data/detailSchema'
import { parseDemoData, type UserTurn } from '../../../src/data/schema'
import { ROOT, readJson } from '../cli'
import { applyDialogues, applyGeneration } from './apply'
import { buildBenchmark, readResults } from './benchmark'
import { buildGeneration } from './generation'
import { loadRunPackage } from './raw'

const COLLECTION = { id: 'BIRD', source: 'test cut' }
const AMBIGUOUS = 'cdbeb2ad6a731c1e'
const UNANSWERABLE = 'd316d04f3a7b5d7b'
const demo = () => {
  const d = readJson(path.join(ROOT, 'tests/fixtures/demo_april.json'))
  return applyGeneration(d, buildGeneration(loadRunPackage(path.join(ROOT, 'tests/fixtures/run_cut')), d, COLLECTION), COLLECTION)
}
const results = () => readResults(path.join(ROOT, 'tests/fixtures/bench_cut/results'))
const built = buildBenchmark(results(), demo(), COLLECTION)
const file = built.files.get('california_schools/scope.json')!
const run = (mode: string, meaning: number) => file.dialogues[0].runs.find((r) => r.mode === mode && r.meaning === meaning)!
const userTurn = (mode: string, meaning: number) => run(mode, meaning).turns.find((t): t is UserTurn => t.role === 'simulated_user')!

describe('buildBenchmark', () => {
  it('writes one valid file per database and subcategory, with the question each dialogue is about', () => {
    expect([...built.files.keys()]).toEqual(['california_schools/improper.json', 'california_schools/scope.json'])
    for (const f of built.files.values()) expect(parseDialoguesFile(f).ok ? [] : parseDialoguesFile(f)).toEqual([])
    expect(file.dialogues[0].question_id).toBe(AMBIGUOUS)
    expect(file.dialogues[0].question.meanings).toHaveLength(2)
    expect(file.dialogues[0].question.meanings.every((m) => m.hidden_knowledge && m.gt_sql)).toBe(true)
    expect(file.dialogues[0].runs).toHaveLength(8)
  })

  it('names the system and the modes as the demo does', () => {
    expect(run('ground_truth', 0).system).toBe('qwen2.5-7b')
    expect(file.dialogues[0].runs.map((r) => r.mode).slice(0, 4)).toEqual(['ground_truth', 'predicted', 'taxonomy_only', 'taxonomy_free'])
    expect(run('predicted', 0).predicted_subcategory).toBe('ans_without_evidence')
  })

  it('records how the reply of the simulated user was chosen: drawn order, leaked reply, reply used', () => {
    const t = userTurn('ground_truth', 0)
    expect(t.relevancy).toBe('relevant')
    expect(t.votes.map((v) => v.label)).toEqual(['relevant', 'relevant', 'technical'])
    expect(t.choice?.order).toEqual(['Qwen3.5-122B-A10B-FP8', 'GPT-OSS-120B', 'NVIDIA-Nemotron-3-Super-120B-A12B-FP8'])
    expect(t.choice?.answers[0]).toMatchObject({ model: 'Qwen3.5-122B-A10B-FP8', clean: false })
    expect(t.choice?.answer_model).toBe('GPT-OSS-120B')
  })

  it('keeps the SQL fragments of a Technical reply, and no choice for a refusal', () => {
    expect(userTurn('taxonomy_only', 0).resolved_fragments).toEqual(['the table frpm', 'the filter on the academic year'])
    expect(userTurn('ground_truth', 1).choice).toBeUndefined()
    const refusal = built.files.get('california_schools/improper.json')!.dialogues[0].runs[0].turns[1]
    expect(refusal).toMatchObject({ role: 'simulated_user', fixed_refusal: true, votes: [], relevancy: 'irrelevant' })
  })

  it('records a turn without a single valid action as failed', () => {
    expect(run('taxonomy_free', 0).turns).toEqual([{ role: 'agent', action: 'failed', text: 'the response holds both a question and an SQL query' }])
  })

  it('gives the outcome of every interpretation, by system and mode', () => {
    expect(built.benchmarked.get(AMBIGUOUS)).toEqual([{ system: 'qwen2.5-7b', results: { ground_truth: [true, true], predicted: [false, false], taxonomy_only: [false, false], taxonomy_free: [false, false] } }])
    expect(built.benchmarked.get(UNANSWERABLE)).toEqual([{ system: 'qwen2.5-7b', results: { ground_truth: [true], predicted: [false], taxonomy_only: [false], taxonomy_free: [true] } }])
    expect(run('predicted', 0).matches_other_meaning).toBe(true)
  })

  it('stops on a category use the description of the formats does not have, naming the file', () => {
    const r = results()
    r[0].result.conversations[0].category_use = 'other'
    expect(() => buildBenchmark(r, demo(), COLLECTION)).toThrow(/cut_sys_Qwen2\.5-7B-Instruct\.json[\s\S]*other/)
  })

  it('stops on a question that is not in the index of the demo', () => {
    const r = results()
    r[0].result.conversations[0].question = { ...r[0].result.conversations[0].question, question_id: 'q_0000000000000000_0' }
    expect(() => buildBenchmark(r, demo(), COLLECTION)).toThrow(/q_0000000000000000_0/)
  })

  it('stops when a reply of the simulated user has no record in the tracking file', () => {
    const r = results()
    r[0].tracking.relevancy_votes = r[0].tracking.relevancy_votes.slice(1)
    expect(() => buildBenchmark(r, demo(), COLLECTION)).toThrow(/no record of the simulated user/)
  })

  it('sets aside the files of the oracle condition', () => {
    const r = results()
    r[0].result.run_metadata.oracle_knowledge = true
    const b = buildBenchmark(r, demo(), COLLECTION)
    expect(b.files.size).toBe(0)
    expect(b.skipped).toEqual(['cut_sys_Qwen2.5-7B-Instruct.json: oracle-knowledge condition'])
  })
})

describe('the fixture of the screens', () => {
  it('holds these dialogues (tests/fixtures/dialogues_cut.json): rebuild it when the import changes', () => {
    expect(readJson(path.join(ROOT, 'tests/fixtures/dialogues_cut.json')).bench).toEqual(JSON.parse(JSON.stringify([...built.files.values()])))
  })
})

describe('applyDialogues', () => {
  it('marks in the index the questions that have dialogues, and drops the questions of the earlier run', () => {
    const before = demo()
    before.question_index!.push({ id: 'legacy_ex_scope', collection: 'BIRD', db_id: 'debit_card_specializing', subcategory: 'scope', type: 'ambiguous', style: 'formal', requested_difficulty: 'simple', generator_model: null, nlq: 'q', outcome: 'accepted', meanings: 2, run: 'legacy' })
    const d = applyDialogues(before, built, 'BIRD')
    expect(parseDemoData(d).ok).toBe(true)
    expect(d.question_index!.find((r) => r.id === AMBIGUOUS)?.benchmarked).toHaveLength(1)
    expect(d.question_index!.some((r) => r.run === 'legacy')).toBe(false)
    expect(d.question_index!.filter((r) => r.benchmarked).length).toBe(2)
  })
})
