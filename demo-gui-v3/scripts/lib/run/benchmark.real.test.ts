import path from 'node:path'
import { describe, expect, it } from 'vitest'
import { parseDialoguesFile } from '../../../src/data/detailSchema'
import type { UserTurn } from '../../../src/data/schema'
import { ROOT, readJson } from '../cli'
import { applyGeneration } from './apply'
import { buildBenchmark, readResults } from './benchmark'
import { buildGeneration } from './generation'
import { loadRunPackage } from './raw'

/*
 * The import of the benchmark on conversations cut out of the real run (tests/fixtures/bench_real, made with
 * "npm run cut:bench"): two questions of one tested system, every interpretation and every category use.
 */

const COLLECTION = { id: 'Spider', source: 'test cut' }
const AMBIGUOUS = 'c4cb8f02aac6867e'
const UNANSWERABLE = '1953d1ad363115b3'
const FILE = 'main_spider_test_sys_gpt-oss-120b.json'
const demoWith = (cut: string, collection: { id: string; source: string }) => {
  const d = readJson(path.join(ROOT, 'tests/fixtures/demo_april.json'))
  return applyGeneration(d, buildGeneration(loadRunPackage(path.join(ROOT, 'tests/fixtures', cut)), d, collection), collection)
}
const demo = () => demoWith('run_cut_spider', COLLECTION)
const results = () => readResults(path.join(ROOT, 'tests/fixtures/bench_real/results'))
const built = buildBenchmark(results(), demo(), COLLECTION)
const question = (id: string) => [...built.files.values()].flatMap((f) => f.dialogues).find((q) => q.question_id === id)!
const run = (id: string, mode: string, meaning: number) => question(id).runs.find((r) => r.mode === mode && r.meaning === meaning)!
const userTurns = (id: string, mode: string, meaning: number) => run(id, mode, meaning).turns.filter((t): t is UserTurn => t.role === 'simulated_user')

describe('buildBenchmark on a cut of the real run', () => {
  it('writes valid files, with every interpretation in every category use', () => {
    for (const f of built.files.values()) expect(parseDialoguesFile(f).ok ? [] : parseDialoguesFile(f)).toEqual([])
    expect(question(AMBIGUOUS).runs).toHaveLength(8)
    expect(question(UNANSWERABLE).runs).toHaveLength(4)
    expect(new Set(question(AMBIGUOUS).runs.map((r) => r.system))).toEqual(new Set(['gpt-oss-120b']))
    expect(built.agents).toEqual([])
  })

  it('keeps the votes of a Technical vote without a reference line, and marks the turn: it counts as Irrelevant', () => {
    const [t] = userTurns(AMBIGUOUS, 'ground_truth', 0)
    expect(t.votes.map((v) => v.label)).toEqual(['irrelevant', 'technical', 'technical'])
    expect(t).toMatchObject({ relevancy: 'irrelevant', technical_without_node: true, text: "Hmm, I don't really have anything to add to what I asked." })
    expect(t.choice).toBeUndefined()
    expect(userTurns(AMBIGUOUS, 'predicted', 0)[0]).not.toHaveProperty('technical_without_node')
  })

  it('marks the vote of the council member that is also the tested system', () => {
    const [t] = userTurns(AMBIGUOUS, 'predicted', 0)
    expect(t.votes).toEqual([
      { model: 'GPT-OSS-120B', label: 'technical', tested_system: true },
      { model: 'Qwen3.5-122B-A10B-FP8', label: 'technical' },
      { model: 'NVIDIA-Nemotron-3-Super-120B-A12B-FP8', label: 'technical' },
    ])
  })

  it('records why EX gave its verdict, where EX compared two results', () => {
    expect(run(AMBIGUOUS, 'predicted', 1)).toMatchObject({ correct: true, ex_status: 'match' })
    expect(run(AMBIGUOUS, 'ground_truth', 0)).toMatchObject({ correct: false, ex_status: 'mismatch' })
    expect(run(UNANSWERABLE, 'taxonomy_free', 0)).toMatchObject({ correct: false, explained: false })
    expect(run(UNANSWERABLE, 'taxonomy_free', 0)).not.toHaveProperty('ex_status')
  })

  it('keeps the fixed sentence of an unanswerable question, with no vote, and the reference line of a Technical reply', () => {
    expect(userTurns(UNANSWERABLE, 'taxonomy_free', 0)[0]).toMatchObject({ fixed_refusal: true, votes: [], relevancy: 'irrelevant', text: 'I am afraid I have nothing to add to my question.' })
    const t = userTurns(AMBIGUOUS, 'taxonomy_only', 0)[1]
    expect(t.relevancy).toBe('technical')
    expect(t.resolved_fragments).toHaveLength(1)
    expect(t.choice?.answer_model).toBe('NVIDIA-Nemotron-3-Super-120B-A12B-FP8')
  })

  it('gives the outcome of every interpretation, by mode', () => {
    expect(built.benchmarked.get(AMBIGUOUS)).toEqual([{ system: 'gpt-oss-120b', results: { ground_truth: [false, false], predicted: [false, true], taxonomy_only: [false, false], taxonomy_free: [false, false] } }])
    expect(built.benchmarked.get(UNANSWERABLE)).toEqual([{ system: 'gpt-oss-120b', results: { ground_truth: [true], predicted: [true], taxonomy_only: [true], taxonomy_free: [false] } }])
  })
})

describe('buildBenchmark checks what it reads against the rules of the run', () => {
  const conversation = (r: ReturnType<typeof results>, id: string, use: string) => r[0].result.conversations.findIndex((c) => c.question.question_id === id && c.category_use === use)

  it('stops when the outcome of a conversation disagrees with the reason EX gives', () => {
    const r = results()
    r[0].result.conversations[conversation(r, `q_${AMBIGUOUS}_1`, 'predicted')].ex_status = 'mismatch'
    expect(() => buildBenchmark(r, demo(), COLLECTION)).toThrow(new RegExp(`${FILE}[\\s\\S]*q_${AMBIGUOUS}_1[\\s\\S]*ex_status`))
  })

  it('stops on a reason of EX the description of the formats does not have', () => {
    const r = results()
    r[0].result.conversations[conversation(r, `q_${AMBIGUOUS}_0`, 'predicted')].ex_status = 'skipped'
    expect(() => buildBenchmark(r, demo(), COLLECTION)).toThrow(/ex_status "skipped"/)
  })

  it('stops when the label of a turn is not the one its votes give', () => {
    const r = results()
    const ci = conversation(r, `q_${AMBIGUOUS}_0`, 'predicted')
    const record = r[0].tracking.relevancy_votes.find((v) => v.question_index === ci && v.interaction_step === 0)!
    record.per_model_labels = record.per_model_labels.map(([m]) => [m, 'Irrelevant'])
    expect(() => buildBenchmark(r, demo(), COLLECTION)).toThrow(/turn 0: the votes give Irrelevant, the run recorded Technical/)
  })

  it('stops when a turn marked as Technical without a reference line has no Technical majority', () => {
    const r = results()
    const ci = conversation(r, `q_${AMBIGUOUS}_0`, 'ground_truth')
    const record = r[0].tracking.relevancy_votes.find((v) => v.question_index === ci && v.interaction_step === 0)!
    record.per_model_labels = record.per_model_labels.map(([m]) => [m, 'Relevant'])
    expect(() => buildBenchmark(r, demo(), COLLECTION)).toThrow(/technical_without_node/)
  })

  it('stops when the label in the conversation is not the one in the tracking file', () => {
    const r = results()
    r[0].result.conversations[conversation(r, `q_${AMBIGUOUS}_0`, 'predicted')].interactions[0].relevance = 'Relevant'
    expect(() => buildBenchmark(r, demo(), COLLECTION)).toThrow(/turn 0: the conversation says Relevant, the tracking file Technical/)
  })

  it('stops when the verdict on a feedback is not the majority of its graders', () => {
    const r = results()
    const ci = conversation(r, `q_${UNANSWERABLE}_0`, 'ground_truth')
    const graded = r[0].tracking.feedback_votes.find((f) => f.question_index === ci)!
    graded.votes[0].vote = false
    graded.votes[1].vote = false
    expect(() => buildBenchmark(r, demo(), COLLECTION)).toThrow(/explained[\s\S]*graders/)
  })

  it('stops on a tracking file in the format of an earlier version of the run code', () => {
    const r = results()
    for (const v of r[0].tracking.relevancy_votes) delete (v as { technical_without_node?: boolean }).technical_without_node
    expect(() => buildBenchmark(r, demo(), COLLECTION)).toThrow(/technical_without_node[\s\S]*earlier version/)
  })
})

describe('buildBenchmark on a folder with the result files of more collections', () => {
  const handBuilt = () => readResults(path.join(ROOT, 'tests/fixtures/bench_cut/results'))

  it('leaves out the files on the questions of another collection, and says so', () => {
    const b = buildBenchmark([...handBuilt(), ...results()], demo(), COLLECTION)
    expect([...b.files.values()].flatMap((f) => f.dialogues).map((q) => q.question_id).sort()).toEqual([UNANSWERABLE, AMBIGUOUS].sort())
    expect(b.skipped).toEqual(['cut_sys_Qwen2.5-7B-Instruct.json: none of its questions is in the collection "Spider" (dataset "bird_dev")'])
  })

  it('stops when no file is about the questions of the collection', () => {
    expect(() => buildBenchmark(results(), demoWith('run_cut', { id: 'BIRD', source: 'test cut' }), { id: 'BIRD', source: 'test cut' })).toThrow(/no result file[\s\S]*"BIRD"/)
  })
})

describe('the fixture of the screens', () => {
  it('holds these dialogues (tests/fixtures/dialogues_cut.json, key "real"): rebuild it with "npm run fixture:dialogues" when the import changes', () => {
    expect(readJson(path.join(ROOT, 'tests/fixtures/dialogues_cut.json')).real).toEqual(JSON.parse(JSON.stringify([...built.files.values()])))
  })
})
