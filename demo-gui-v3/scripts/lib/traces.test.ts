import fs from 'node:fs'
import path from 'node:path'
import { describe, expect, it } from 'vitest'
import type { BirdTablesEntry } from './convert'
import { addMissingDatabase, annotatedMatch, councilName, isTestRun, keptTrace, markCouncilAgents, modeComparison, normalizeDialogues, rejectedTrace, runAccepted, runDialogues, runStageMeta, runValidation, scenario2Branches, stage7Candidate, stage7StageTexts, stageMeta, type LoggedBranch, type Stage7File } from './traces'

// the inputs of the first version of the demo, outside this repo: ABISS_V1_INPUTS=<the folder that holds them>
const ROOT = process.env.ABISS_V1_INPUTS ?? path.resolve(__dirname, '../../..')
const DIR = path.join(ROOT, 'risposte giovanni', 'Old')
const read = (f: string) => JSON.parse(fs.readFileSync(path.join(DIR, f), 'utf8'))
const demo = () => JSON.parse(fs.readFileSync(path.join(ROOT, 'demo-gui/tests/fixtures/demo_april.json'), 'utf8'))
const screen1 = read('screen1_generation_traces_april.json')
const meanings = read('screen1_vote_meanings_april.json')
const screen3 = read('screen3_dialogues_4_modes_april.json')
const trace481 = read('screen1_generation_trace_source_index_481_april.json')
const q1861 = read('screen3_dialogues_4_modes_april_q1861_mistral.json')

const withMeta = () => {
  const d = demo()
  const meta = stageMeta(meanings)
  for (const s of d.validation_stages) Object.assign(s, meta[s.id] ?? {})
  return d
}

describe('councilName', () => {
  const council = ['GPT-OSS-120B', 'Qwen3.5-122B-A10B-FP8', 'NVIDIA-Nemotron-3-Super-120B-A12B-FP8']
  it('maps a model path of the run to the council name of the demo JSON', () => {
    expect(councilName('/raid/homes/x/taxonomy/models/gpt-oss-120b', council)).toBe('GPT-OSS-120B')
    expect(councilName('Qwen3.5-122B-A10B-FP8', council)).toBe('Qwen3.5-122B-A10B-FP8')
  })
  it('drops the "_vs_<category>" suffix of pairwise votes', () => {
    expect(councilName('/m/NVIDIA-Nemotron-3-Super-120B-A12B-FP8_vs_Structure Ambiguity', council)).toBe('NVIDIA-Nemotron-3-Super-120B-A12B-FP8')
  })
  it('refuses a model that is not in the council', () => {
    expect(() => councilName('/m/llama', council)).toThrow(/llama/)
  })
})

describe('stageMeta', () => {
  it('gives every council stage a decision rule and keeps the meaning texts of the run', () => {
    const m = stageMeta(meanings)
    expect(m[3].decision_rule).toBe('majority_keeps')
    expect(m[6].decision_rule).toBe('majority_removes')
    expect(m[7].decision_rule).toBe('any_removes')
    expect(m[9].decision_rule).toBe('pairwise')
    expect(m[7].decision).toMatch(/ANY model votes true/)
    expect(m[1]?.decision_rule).toBeUndefined()
  })
})

describe('keptTrace', () => {
  const { example, trace } = keptTrace(screen1.kept_lexical_vagueness, withMeta(), {
    id: 'ex_lv_run',
    dataset: 'BIRD',
    source: screen1.source,
    pairwiseOrder: meanings.stages['9 category_consistency'].compared_categories_in_order,
  })

  it('builds the NLQ object of the logged question', () => {
    expect(example).toMatchObject({ id: 'ex_lv_run', subcategory: 'lexical_vagueness', type: 'ambiguous', db_id: 'california_schools', style: 'formal', difficulty: 'highly_complex', provenance: 'logged', evidence: [], feedback: null })
    expect(example.gt_sql).toHaveLength(1)
  })

  it('keeps the raw votes and marks which of them speak for keeping', () => {
    const s3 = trace.validation.find((s) => s.stage === 3)!
    expect(s3.outcome).toBe('pass')
    expect(s3.votes.map((v) => [v.model, v.raw, v.vote])).toEqual([
      ['GPT-OSS-120B', false, 'fail'],
      ['Qwen3.5-122B-A10B-FP8', true, 'pass'],
      ['NVIDIA-Nemotron-3-Super-120B-A12B-FP8', true, 'pass'],
    ])
    const s6 = trace.validation.find((s) => s.stage === 6)!
    expect(s6.outcome).toBe('pass')
    expect(s6.votes.every((v) => v.raw === false && v.vote === 'pass')).toBe(true)
  })

  it('names the compared subcategory of each pairwise vote of stage 9, in the order of the run', () => {
    const s9 = trace.validation.find((s) => s.stage === 9)!
    expect(s9.votes).toHaveLength(18)
    expect([...new Set(s9.votes.map((v) => v.against))]).toEqual(['conflicting_knowledge', 'missing_user_knowledge', 'entity', 'lexical_overlap', 'attachment', 'scope'])
  })

  it('marks non-council stages as passed and stages for other types as skipped', () => {
    const outcome = Object.fromEntries(trace.validation.map((s) => [s.stage, s.outcome]))
    expect(outcome).toEqual({ 1: 'pass', 2: 'pass', 3: 'pass', 4: 'pass', 5: 'skipped', 6: 'pass', 7: 'skipped', 8: 'skipped', 9: 'pass', 10: 'pass' })
  })

  it('does not invent the generating model or the timings', () => {
    expect(trace.generation.every((g) => g.model === null)).toBe(true)
    expect(trace.validation.flatMap((s) => s.votes).every((v) => v.est_latency_ms === null && v.rationale === null)).toBe(true)
    expect(trace).toMatchObject({ example_id: 'ex_lv_run', provenance: 'logged', outcome: 'accepted' })
  })
})

describe('rejectedTrace', () => {
  const t = rejectedTrace(screen1.rejected_at_stage_7, withMeta(), { dataset: 'BIRD', source: screen1.source, notLogged: meanings.not_logged_in_april })

  it('keeps only the question text and the votes', () => {
    expect(t).toMatchObject({ example_id: null, outcome: 'rejected', rejected_at_stage: 7, provenance: 'logged', generation: [] })
    expect(t.question).toEqual({ nlq: screen1.rejected_at_stage_7.question_text, type: 'unanswerable', dataset: 'BIRD', subcategory: null, db_id: null })
    expect(t.not_logged).toEqual(meanings.not_logged_in_april)
  })

  it('fails stage 7 on a single "solved" vote and stops there', () => {
    const s7 = t.validation.find((s) => s.stage === 7)!
    expect(s7.outcome).toBe('fail')
    expect(s7.votes.map((v) => v.vote)).toEqual(['pass', 'fail', 'pass'])
    expect(t.validation.map((s) => s.stage)).toEqual([1, 2, 3, 4, 5, 6, 7])
    expect(t.validation.find((s) => s.stage === 2)!.outcome).toBe('skipped')
  })
})

describe('stage7Candidate (the example of the run of 29 oct)', () => {
  const file = (): Stage7File => read('abiss_edbt_stage7_example/stage7_rejected_smoke_2026-10-29.json')
  const SAT = 'q_03d33faff1eee76d_0'
  const LOW_INCOME = 'q_3b8098dc0562fcd9_0'
  const run = (f: Stage7File = file(), questionId: string | undefined = SAT) => stage7Candidate(f, withMeta(), { dataset: 'BIRD', questionId })
  const stage7 = (t: ReturnType<typeof run>) => t.validation.find((s) => s.stage === 7)!

  it('fills the candidate from the record that entered stage 7; for an unanswerable question the feedback is its hidden knowledge', () => {
    const q = run().question!
    expect(q).toMatchObject({ type: 'unanswerable', subcategory: 'missing_external_knowledge', db_id: 'california_schools', style: 'formal', difficulty: 'simple', evidence: [], generator_model: 'NVIDIA-Nemotron-3-Super-120B-A12B-FP8' })
    expect(q.feedback).toMatch(/national average SAT math score/)
  })
  it('ends at stage 7, with stage 3 voted, the other stages of this type passed and the rest skipped', () => {
    const t = run()
    expect(t).toMatchObject({ example_id: null, outcome: 'rejected', rejected_at_stage: 7, provenance: 'logged' })
    expect(t.validation.map((s) => [s.stage, s.outcome])).toEqual([[1, 'pass'], [2, 'skipped'], [3, 'pass'], [4, 'skipped'], [5, 'skipped'], [6, 'skipped'], [7, 'fail']])
    expect(t.validation[2].votes).toHaveLength(3)
  })
  it('gives each vote of stage 7 its query, whether it runs and the verdict of the council', () => {
    const v = stage7(run()).votes
    expect(v.map((x) => [x.raw, x.executes, x.row_count ?? null, x.judged_valid ?? null])).toEqual([[false, false, null, null], [false, true, 495, false], [true, true, 747, true]])
    expect(v[0].sql).toMatch(/SELECT/)
    expect(v[0].problem).toBe('error: no such column: sc.School Type')
    expect(v[1].problem).toBeUndefined()
  })
  it('records how each judge voted, and no judges for a query that does not run', () => {
    const v = stage7(run()).votes
    expect(v[0].judgments).toBeUndefined()
    expect(v[1].judgments!.map((j) => [j.model, j.accepted])).toEqual([['GPT-OSS-120B', false], ['Qwen3.5-122B-A10B-FP8', true], ['NVIDIA-Nemotron-3-Super-120B-A12B-FP8', false]])
  })
  it('keeps the reason of a judge and drops a bare {"answer": ...}, which explains nothing', () => {
    const j = stage7(run()).votes[1].judgments!
    expect(j[0].rationale).toBeNull()
    expect(j[2].rationale).toMatch(/national average/)
  })
  it('declares that a single vote has no time of its own, and nothing else', () => {
    expect(run().not_logged).toEqual(['the time of each vote and of each question: the run measures whole batches only'])
  })
  it('keeps the estimates: nothing of the batch times goes on a single question', () => {
    const s = stage7(run())
    expect(s.est_latency_ms).toBe(withMeta().validation_stages.find((x: { id: number }) => x.id === 7).est_latency_ms)
    expect(s.votes.every((v) => v.est_latency_ms === null)).toBe(true)
  })
  it('reads the mark of the model that wrote the question and does not count it', () => {
    const f = file()
    const s7 = f.stages.find((x) => x.stage_name === 'unsolvability_verification')!
    s7.question_votes.find((q) => q.question_id === LOW_INCOME)!.votes[0].wrote_question = true
    s7.attempt_judgments!.find((j) => j.question_id === LOW_INCOME)!.judge_votes[0].wrote_question = true
    const v = stage7(run(f, LOW_INCOME)).votes
    expect(v[0].wrote_question).toBe(true)
    expect(v[0].judgments![0].wrote_question).toBe(true)
    expect(v[1].wrote_question).toBeUndefined()
  })
  it('refuses a log whose outcome rests only on the vote of the writer, which does not count', () => {
    const f = file()
    const s7 = f.stages.find((x) => x.stage_name === 'unsolvability_verification')!
    s7.question_votes.find((q) => q.question_id === SAT)!.votes[2].wrote_question = true
    expect(() => run(f)).toThrow(/disagree/)
  })
  it('asks which candidate when the file has several, naming them', () => {
    expect(() => stage7Candidate(file(), withMeta(), { dataset: 'BIRD' })).toThrow(new RegExp(LOW_INCOME))
    expect(() => run(file(), 'q_unknown')).toThrow(/q_unknown/)
  })
  it('refuses a stage the demo does not have, instead of dropping it', () => {
    const f = file()
    f.stages.push({ stage_name: 'information_sufficiency', question_votes: [{ question_id: SAT, votes: [], aggregate_result: true }] })
    expect(() => run(f)).toThrow(/information_sufficiency/)
  })
  it('refuses a true vote without a query accepted by the council: that is what the vote means', () => {
    const f = file()
    const s7 = f.stages.find((x) => x.stage_name === 'unsolvability_verification')!
    s7.attempt_judgments!.find((j) => j.question_id === SAT && j.attempt_model.endsWith('Nemotron-3-Super-120B-A12B-FP8'))!.accepted = false
    expect(() => run(f)).toThrow(/stage 7/)
  })
  it('imports the other candidates too, where all three queries solve the question', () => {
    expect(stage7(run(file(), LOW_INCOME)).votes.map((x) => x.judged_valid)).toEqual([true, true, true])
  })
})

describe('stage7StageTexts', () => {
  it('names the council as the judge', () => {
    expect(stage7StageTexts.vote_meaning).toMatch(/majority of the council/)
  })
  it('has no count of the April trace in the rule', () => {
    expect(stage7StageTexts.decision).not.toMatch(/1 true against 2/)
  })
})

describe('isTestRun', () => {
  it('recognises a test of the pipeline, by the name of the file or by its source', () => {
    expect(isTestRun('stage7_rejected_smoke_2026-10-29.json', 'x')).toBe(true)
    expect(isTestRun('stage7.json', 'Smoke test of 29 October 2026')).toBe(true)
    expect(isTestRun('stage7_rejected_final.json', 'Final run')).toBe(false)
  })
})

describe('addMissingDatabase', () => {
  const tables: BirdTablesEntry[] = [{ db_id: 'world', table_names_original: ['t'], column_names_original: [[-1, '*'], [0, 'a']], column_types: ['text', 'text'], primary_keys: [], foreign_keys: [] }]
  it('adds the database of the candidate, with its schema, when the demo does not have it', () => {
    const d = { databases: [{ id: 'x' }] as { id: string; tables?: unknown[] }[] }
    expect(addMissingDatabase(d, 'world', tables, { dataset: 'BIRD', file: 'dev_tables.json', date: '2026-11-05' })).toBe(true)
    expect(d.databases[1]).toMatchObject({ id: 'world', dataset: 'BIRD', used_by: [], knowledge_base: [] })
    expect(d.databases[1].tables).toHaveLength(1)
  })
  it('leaves a known database alone', () => {
    const d = { databases: [{ id: 'world' }] }
    expect(addMissingDatabase(d, 'world', tables, { dataset: 'BIRD', file: 'f', date: 'd' })).toBe(false)
    expect(d.databases).toHaveLength(1)
  })
  it('stops when the schema is not available either', () => {
    expect(() => addMissingDatabase({ databases: [] }, 'nope', tables, { dataset: 'BIRD', file: 'f', date: 'd' })).toThrow(/nope/)
  })
})

describe('modeComparison', () => {
  const { example, comparison } = modeComparison(screen3, demo(), { id: 'ex_scope', dataset: 'BIRD' })

  it('rebuilds the NLQ object of the dialogues', () => {
    expect(example).toMatchObject({ id: 'ex_scope', subcategory: 'scope', type: 'ambiguous', db_id: 'debit_card_specializing', style: 'formal', provenance: 'logged' })
  })

  it('maps the run mode names to the category modes of the demo', () => {
    expect(Object.keys(comparison.modes).sort()).toEqual(['ground_truth', 'predicted', 'taxonomy_free', 'taxonomy_only'])
    expect(comparison).toMatchObject({ example_id: 'ex_scope', agent_model: 'qwen2.5-32b', provenance: 'logged', predicted_subcategory: 'ans_without_evidence' })
  })

  it('turns each interaction into agent and simulated-user turns with the outcome of the run', () => {
    const gt = comparison.modes.ground_truth
    expect(gt.turns.map((t) => (t.role === 'agent' ? t.action : t.role))).toEqual(['clarification', 'simulated_user', 'sql'])
    expect(gt.correct).toBe(true)
    expect(comparison.modes.predicted.turns.map((t) => (t.role === 'agent' ? t.action : t.role))).toEqual(['sql'])
    expect(comparison.modes.predicted.correct).toBe(false)
    const tf = comparison.modes.taxonomy_free.turns[1]
    expect(tf).toMatchObject({ role: 'simulated_user', relevancy: 'technical' })
  })

  it('keeps the labels and the answer contest of the council', () => {
    const u = comparison.modes.ground_truth.turns[1]
    if (u.role !== 'simulated_user') throw new Error('expected a user turn')
    expect(u.votes.map((v) => v.label)).toEqual(['relevant', 'relevant', 'relevant'])
    expect(u.contest?.judgments).toHaveLength(9)
    expect(u.contest).toMatchObject({ winner: 'NVIDIA-Nemotron-3-Super-120B-A12B-FP8', margin: 1, wins: { 'GPT-OSS-120B': 4, 'Qwen3.5-122B-A10B-FP8': 0, 'NVIDIA-Nemotron-3-Super-120B-A12B-FP8': 5 } })
  })
})

describe('annotatedMatch', () => {
  const q = trace481.kept_lexical_vagueness.question
  const annotated = { id: 'ex_lexical_vagueness', nlq: q.question, gt_sql: [q.sql], annotation: { record_index: 7 } }
  it('finds the annotated example that holds the logged question', () => {
    expect(annotatedMatch([{ id: 'ex_other', nlq: 'x', gt_sql: ['y'] }, annotated], q)).toBe('ex_lexical_vagueness')
  })
  it('needs the same reference SQL, not only the same text', () => {
    // source_index 482 has the text of 481 with another SQL
    expect(annotatedMatch([{ ...annotated, gt_sql: ['SELECT 1'] }], q)).toBeUndefined()
  })
  it('ignores examples without an annotation', () => {
    expect(annotatedMatch([{ ...annotated, annotation: undefined }], q)).toBeUndefined()
  })
})

describe('keptTrace on the annotated question 481', () => {
  it('passes every stage, with stage 6 removing nothing on three "not solved" votes', () => {
    const t = keptTrace(trace481.kept_lexical_vagueness, withMeta(), { id: 'ex_lexical_vagueness', dataset: 'BIRD', source: trace481.source, pairwiseOrder: meanings.stages['9 category_consistency'].compared_categories_in_order }).trace
    expect(t.validation.every((s) => s.outcome !== 'fail')).toBe(true)
    expect(t.validation.find((s) => s.stage === 6)?.votes.map((v) => v.raw)).toEqual([false, false, false])
  })
})

describe('normalizeDialogues (export of 1 nov: question at the top, contest next to the council)', () => {
  const n = normalizeDialogues(q1861)

  it('puts the question of the file in every conversation', () => {
    expect(n.conversations.map((c) => c.question.question)).toEqual(Array(4).fill(q1861.nlq))
    expect(n.conversations[0].question).toMatchObject({ db_id: 'debit_card_specializing', sql: q1861.gold_sql, category: q1861.category })
    expect(n.notes).toEqual([q1861.notes])
  })

  it('reads the mode and the council of each interaction', () => {
    expect(n.conversations.map((c) => c.category_use)).toEqual(['ground_truth', 'predicted', 'no_category', 'no_taxonomy'])
    const k = n.conversations[0].interactions[0].council!
    expect(k.labels).toEqual([
      { model: 'gpt-oss-120b', label: 'Relevant' },
      { model: 'Qwen3.5-122B-A10B-FP8', label: 'Relevant' },
      { model: 'NVIDIA-Nemotron-3-Super-120B-A12B-FP8', label: 'Relevant' },
    ])
    expect(k.answer_contest!.wins_per_candidate).toEqual(q1861.conversations[0].interactions[0].answer_contest.wins_per_candidate)
    expect(n.conversations[0].interactions[1].council).toBeNull()
  })

  it('leaves the export of 28 oct as it is', () => {
    expect(normalizeDialogues(screen3)).toEqual(screen3)
  })
})

describe('modeComparison on the export of 1 nov', () => {
  it('refuses a contest whose winner is not one of the two candidates', () => {
    // the first export of 1861 read the winner (0 = candidate_a, 1 = candidate_b) as a position in the candidates list
    const broken = structuredClone(q1861)
    const j = broken.conversations[0].interactions[0].answer_contest.judgments[0]
    j.winner = Object.values(broken.conversations[0].interactions[0].answer_contest.candidates as Record<string, string>).find((m) => m !== j.candidate_a && m !== j.candidate_b)
    expect(() => modeComparison(normalizeDialogues(broken), demo(), { id: 'ex_scope', dataset: 'BIRD' })).toThrow(/not in the pair/)
  })

  it('plays the dialogues of Mistral: only Ground Truth solves it, after a clarification', () => {
    const { comparison } = modeComparison(normalizeDialogues(q1861), demo(), { id: 'ex_scope', dataset: 'BIRD' })
    expect(comparison.agent_model).toBe('mistral-small-3.2-24b')
    expect(Object.fromEntries(Object.entries(comparison.modes).map(([m, r]) => [m, r.correct]))).toEqual({ ground_truth: true, predicted: false, taxonomy_only: false, taxonomy_free: false })
    const u = comparison.modes.ground_truth.turns[1]
    if (u.role !== 'simulated_user') throw new Error('expected a user turn')
    expect(u.contest).toMatchObject({ winner: 'Qwen3.5-122B-A10B-FP8', wins: { 'GPT-OSS-120B': 3, 'Qwen3.5-122B-A10B-FP8': 5, 'NVIDIA-Nemotron-3-Super-120B-A12B-FP8': 1 } })
  })
})

describe('scenario2Branches (Ask the agent on question 1861)', () => {
  const distributive = () => read('abiss_april_edbt_ramo_05_11_26/ask_the_agent_1861_distributive.json')
  const setup = () => {
    const d = demo()
    const { comparison } = modeComparison(normalizeDialogues(q1861), d, { id: 'ex_scope', dataset: 'BIRD' })
    const example = d.examples.find((e: { id: string }) => e.id === 'ex_scope')
    return { d, comparison, example, gt: comparison.modes.ground_truth }
  }
  const byId = (s: ReturnType<typeof scenario2Branches>, id: string) => s.branches.find((b) => b.id === id)!

  it('uses the recorded clarification of the Ground Truth dialogue as opening turn', () => {
    const { d, comparison, example, gt } = setup()
    const s = scenario2Branches(comparison, d, example, distributive())
    expect(s).toMatchObject({ example_id: 'ex_scope', agent_model: 'mistral-small-3.2-24b', mode: 'ground_truth' })
    expect(s.opening_turn).toEqual(gt.turns[0])
  })

  it('copies the collective branch from the Ground Truth dialogue, without the turns before the reply', () => {
    const { d, comparison, example, gt } = setup()
    const b = byId(scenario2Branches(comparison, d, example, distributive()), 'collective')
    expect(b.user_reply).toBe((gt.turns[1] as { text: string }).text)
    expect(b.turns).toEqual([gt.turns[2]])
    expect(b.terminal).toEqual(gt.terminal)
    expect(b.correct).toBe(true)
    expect(b.provenance).toBe('logged')
    expect(b.reference_sql).toBe(example.gt_sql[0])
  })

  it('reads the distributive branch from the new call, with its time in ms and its outcome against the twin question', () => {
    const { d, comparison, example } = setup()
    const log = distributive()
    const b = byId(scenario2Branches(comparison, d, example, log), 'distributive')
    expect(b.user_reply).toBe(log.dialogue[1].text)
    expect(b.turns).toEqual([{ role: 'agent', action: 'sql', sql: log.dialogue[2].system_sql, est_latency_ms: 2710, latency_measured: true }])
    expect(b.terminal).toEqual({ action: 'sql', by: 'agent', sql: log.dialogue[2].system_sql })
    expect(b.correct).toBe(false)
    expect(b.reference_sql).toBe(log.reference_sql_distributive.sql)
    expect(b.reference_source_index).toBe(1862)
    expect(b.provenance).toBe('logged')
  })

  it('declares that the distributive reply is hand-written and the agent turn a new call', () => {
    const { d, comparison, example } = setup()
    const b = byId(scenario2Branches(comparison, d, example, distributive()), 'distributive')
    expect(b.origin_note).toMatch(/by hand/)
    expect(b.origin_note).toMatch(/generated on 5 Nov 2026/)
    expect(b.origin_note).toMatch(/not a dialogue of the benchmark/)
  })

  it('explains the outcome: row counts, and the two references summing different columns', () => {
    const { d, comparison, example } = setup()
    const b = byId(scenario2Branches(comparison, d, example, distributive()), 'distributive')
    expect(b.outcome_note).toMatch(/62 rows/)
    expect(b.outcome_note).toMatch(/\b3\b/)
    expect(b.outcome_note).toMatch(/Price/)
    expect(b.outcome_note).toMatch(/Amount/)
  })

  it('drops the sentence about the columns when the reference sums the same column', () => {
    const { d, comparison, example } = setup()
    const log = distributive()
    log.reference_sql_distributive.sql = log.reference_sql_distributive.sql.replace('t.Price', 't.Amount')
    const b = byId(scenario2Branches(comparison, d, example, log), 'distributive')
    expect(b.outcome_note).not.toMatch(/Price/)
  })

  it('has no outcome when the log has no reference for this reading', () => {
    const { d, comparison, example } = setup()
    const log = distributive()
    delete log.reference_sql_distributive
    const b = byId(scenario2Branches(comparison, d, example, log), 'distributive')
    expect(b.correct).toBeNull()
    expect(b.reference_sql).toBeNull()
    expect(b.outcome_note).toBeNull()
    expect(b.turns).toHaveLength(1)
  })

  it('leaves the distributive branch empty, with its label, when the run has not arrived', () => {
    const { d, comparison, example } = setup()
    const b = byId(scenario2Branches(comparison, d, example), 'distributive')
    expect(b.label).toBe('Each segment separately')
    expect(b).toMatchObject({ user_reply: null, turns: [], terminal: null, correct: null, provenance: null })
  })

  it.each([
    ['another clarification from the agent', (l: LoggedBranch) => { l.dialogue[2].action = 'question'; l.dialogue[2].system_sql = null }, /SQL/],
    ['a different opening turn', (l: LoggedBranch) => { l.dialogue[0].text = 'Something else?' }, /opening turn/],
    ['another agent', (l: LoggedBranch) => { l.agent = 'Gemma-3-27B-IT' }, /agent/],
    ['another question', (l: LoggedBranch) => { l.nlq = 'Another question?' }, /question/],
    ['another category mode', (l: LoggedBranch) => { l.mode = 'predicted' }, /mode/],
    ['a collective reference that is not the one of the example', (l: LoggedBranch) => { l.reference_sql_collective!.sql = 'SELECT 1' }, /reference/],
  ])('refuses a log with %s', (_name, change, message) => {
    const { d, comparison, example } = setup()
    const log = distributive()
    change(log)
    expect(() => scenario2Branches(comparison, d, example, log)).toThrow(message)
  })

  it('refuses a Ground Truth dialogue that does not open with a clarification', () => {
    const { d, comparison, example, gt } = setup()
    gt.turns.shift()
    expect(() => scenario2Branches(comparison, d, example)).toThrow(/clarification/)
  })
})

describe('markCouncilAgents', () => {
  it('marks the agents that sit in the council, and only those', () => {
    const models = demo().models
    const before = models.agents.length
    markCouncilAgents(models)
    expect(models.agents).toHaveLength(before)
    const of = (id: string) => models.agents.find((a: { id: string }) => a.id === id).in_council
    expect(of('gpt-oss-120b')).toBe(true)
    expect(of('qwen3.5-122b')).toBe(true)
    expect(of('nemotron-3-super-120b')).toBe(true)
    expect(of('mistral-small-3.2-24b')).toBe(false)
  })
})

describe('times of the run', () => {
  it('reads no time for a vote or a stage: the run measures whole batches, not a question', () => {
    const logged = JSON.parse(JSON.stringify(screen1.rejected_at_stage_7))
    for (const s of logged.stages) {
      s.latency_ms = 1000
      for (const v of s.votes?.votes ?? []) v.latency_ms = 500
    }
    const s7 = rejectedTrace(logged, withMeta(), { dataset: 'BIRD', source: 's', notLogged: [] }).validation.find((s) => s.stage === 7)!
    expect(s7.votes[0].est_latency_ms).toBeNull()
    expect(s7.est_latency_ms).not.toBe(1000)
  })
  it('keeps the measured time of the one call that has its own, the distributive turn', () => {
    const b = demo().scenario2_branches.branches.find((x: { id: string }) => x.id === 'distributive')
    expect(b.turns[0].latency_measured).toBe(true)
  })
})

const EXAMPLES_2 = path.join(DIR, 'abiss_edbt_examples_2')
const generationFile = () => JSON.parse(fs.readFileSync(path.join(EXAMPLES_2, 'generation_accepted_smoke_2026-10-29.json'), 'utf8'))
const benchmarkFile = () => JSON.parse(fs.readFileSync(path.join(EXAMPLES_2, 'benchmark_4_modes_smoke_2026-10-28.json'), 'utf8'))
const withRunRules = () => {
  const d = demo()
  const rules = runStageMeta()
  for (const s of d.validation_stages) Object.assign(s, rules[s.id])
  return d
}

describe('runStageMeta: the rules of the code of the final run', () => {
  const rules = runStageMeta()
  it('stage 6 no longer removes by majority', () => {
    expect(rules[6].decision_rule).toBe('one_query_removes')
    expect(rules[6].decision).toMatch(/every reading/)
  })
  it('a tie rejects at the stages of a Yes vote', () => {
    for (const id of [3, 4, 8, 10]) expect(rules[id]).toMatchObject({ decision_rule: 'majority_keeps', decision: expect.stringMatching(/tie/) })
  })
  it('names the empty result of stages 5 and 6', () => {
    expect(rules[5].vote_labels?.null).toBe('no usable result')
    expect(rules[6].vote_labels?.null).toBe('no usable result')
  })
})

describe('runAccepted: the accepted question in the format of the run files', () => {
  const opts = { id: 'ex_scope_run', dataset: 'BIRD' }
  const accepted = (o: { questionId?: string } = { questionId: 'q_10b2fba2cb1c900e_1' }) => runAccepted(generationFile(), withRunRules(), { ...opts, ...o })

  it('asks which reading to show when the file holds a pair', () => {
    expect(() => accepted({})).toThrow(/q_10b2fba2cb1c900e_0, q_10b2fba2cb1c900e_1/)
  })
  it('reads the question of that reading', () => {
    const { example } = accepted()
    expect(example).toMatchObject({ id: 'ex_scope_run', subcategory: 'scope', db_id: 'california_schools', provenance: 'logged' })
    expect(example.gt_sql[0]).toMatch(/GROUP BY "School Name"/)
    expect(example.hidden_knowledge).toMatch(/distributively/)
  })
  it('names the writer of the question and of the SQL, from the log', () => {
    const { trace } = accepted()
    expect(trace.generation.map((g) => [g.step, g.model])).toEqual([
      ['nlq_object', 'GPT-OSS-120B'],
      ['ground_truth_sql', 'GPT-OSS-120B'],
    ])
  })
  it('passes every stage that applies, with the logged votes', () => {
    const { trace } = accepted()
    expect(trace.outcome).toBe('accepted')
    expect(trace.validation.map((s) => [s.stage, s.outcome])).toEqual([
      [1, 'pass'],
      [2, 'pass'],
      [3, 'pass'],
      [4, 'pass'],
      [5, 'skipped'],
      [6, 'pass'],
      [7, 'skipped'],
      [8, 'skipped'],
      [9, 'pass'],
      [10, 'pass'],
    ])
  })
  it('reads the compared category of stage 9 from the competitor', () => {
    const s9 = accepted().trace.validation.find((s) => s.stage === 9)!
    expect(new Set(s9.votes.map((v) => v.against))).toEqual(new Set(['conflicting_knowledge', 'lexical_vagueness', 'missing_user_knowledge', 'entity', 'lexical_overlap', 'attachment']))
    expect(s9.votes).toHaveLength(18)
  })
  it('stops when the candidate did not pass', () => {
    const f = generationFile()
    const entry = f.stages.find((s: { stage_name: string }) => s.stage_name === 'style_conformance').question_votes.find((q: { question_id: string }) => q.question_id === 'q_10b2fba2cb1c900e_1')
    entry.aggregate_result = false
    for (const v of entry.votes) v.vote = false
    expect(() => runAccepted(f, withRunRules(), { ...opts, questionId: 'q_10b2fba2cb1c900e_1' })).toThrow(/not accepted/)
  })
  it('stops on a stage that the demo does not have', () => {
    const f = generationFile()
    f.stages.push({ stage_name: 'information_sufficiency', question_votes: f.stages[0].question_votes })
    expect(() => runAccepted(f, withRunRules(), { ...opts, questionId: 'q_10b2fba2cb1c900e_1' })).toThrow(/information_sufficiency/)
  })
  it('stage 6: marks the query that passes every reading, also if it is the writer\'s', () => {
    const f = generationFile()
    const s6 = f.stages.find((s: { stage_name: string }) => s.stage_name === 'ambiguity_verification')
    for (const q of s6.question_votes) {
      q.aggregate_result = false
      q.votes[0].vote = true
      q.votes[0].wrote_question = true
    }
    const { validation } = rejectedAtSix(f)
    const votes = validation.find((s) => s.stage === 6)!.votes
    expect(votes[0]).toMatchObject({ vote: 'fail', on_every_reading: true, wrote_question: true })
    expect(votes[1]).toMatchObject({ vote: 'pass' })
  })
  it('stage 6: True on one reading only stays a vote for keeping', () => {
    const f = generationFile()
    const s6 = f.stages.find((s: { stage_name: string }) => s.stage_name === 'ambiguity_verification')
    s6.question_votes.find((q: { question_id: string }) => q.question_id === 'q_10b2fba2cb1c900e_1').votes[1].vote = true
    const s = accepted0(f).validation.find((x) => x.stage === 6)!
    expect(s.outcome).toBe('pass')
    expect(s.votes[1]).toMatchObject({ raw: true, vote: 'pass' })
    expect(s.votes[1].on_every_reading).toBeUndefined()
  })
  it('stage 6: a vote without a usable result is recorded and does not count', () => {
    const f = generationFile()
    const s6 = f.stages.find((s: { stage_name: string }) => s.stage_name === 'ambiguity_verification')
    s6.question_votes.find((q: { question_id: string }) => q.question_id === 'q_10b2fba2cb1c900e_1').votes[2].vote = null
    const s = accepted0(f).validation.find((x) => x.stage === 6)!
    expect(s.votes[2]).toMatchObject({ raw: null, vote: 'none' })
  })
  const accepted0 = (f: ReturnType<typeof generationFile>) => runAccepted(f, withRunRules(), { ...opts, questionId: 'q_10b2fba2cb1c900e_1' }).trace
  const rejectedAtSix = (f: ReturnType<typeof generationFile>) => {
    // the same converter of the votes, on a candidate that stops at stage 6
    return { validation: runValidation(f, withRunRules(), 'q_10b2fba2cb1c900e_1', 'ambiguous') }
  }
})

describe('wrote_question in the run files', () => {
  const file = () => read('abiss_edbt_stage7_example/stage7_rejected_smoke_2026-10-29.json')
  const firstId = (f: { questions: { question_id: string }[] }) => f.questions[0].question_id
  it('is not read from challenger_attempts, which have only model_name', () => {
    const f = file()
    const id = firstId(f)
    const s7 = f.stages.find((s: { stage_name: string }) => s.stage_name === 'unsolvability_verification')
    for (const a of s7.challenger_attempts) a.wrote_question = true
    const votes = stage7Candidate(f, demo(), { dataset: 'BIRD', questionId: id }).validation.find((s) => s.stage === 7)!.votes
    expect(votes.some((v) => v.wrote_question)).toBe(false)
  })
  it('null means that the writer is not known, and the vote counts', () => {
    const f = file()
    const id = firstId(f)
    for (const s of f.stages) for (const q of s.question_votes) for (const v of q.votes) v.wrote_question = null
    const votes = stage7Candidate(f, demo(), { dataset: 'BIRD', questionId: id }).validation.find((s) => s.stage === 7)!.votes
    expect(votes.every((v) => v.wrote_question === undefined)).toBe(true)
  })
})

describe('runDialogues: the four modes in the format of the run files', () => {
  const logged = () => runDialogues(benchmarkFile())
  it('takes the agent from the run and keeps the source', () => {
    expect(logged().agent).toBe('Qwen2.5-32B-Instruct')
    expect(logged().source).toMatch(/Smoke test of 28 October/)
  })
  it('joins the votes through the position of the conversation and the turn', () => {
    const first = logged().conversations[0].interactions[0].council!
    expect(first.labels.map((l) => l.label)).toEqual(['Relevant', 'Relevant', 'Relevant'])
    expect(first.winning_label).toBe('Relevant')
  })
  it('reads the winner of a pair as its position in the pair, and the wins from the tallies', () => {
    const contest = logged().conversations[0].interactions[0].council!.answer_contest!
    expect(contest.judgments[0]).toMatchObject({ candidate_a: expect.stringMatching(/Qwen3\.5/), candidate_b: expect.stringMatching(/Nemotron/), winner: expect.stringMatching(/Qwen3\.5/) })
    expect(Object.values(contest.wins_per_candidate)).toEqual([0, 2, 1])
    expect(contest.margin).toBe(1)
  })
  it('stops on a turn with a reply and no votes', () => {
    const f = benchmarkFile()
    f.council_tracking.relevancy_votes = []
    expect(() => runDialogues(f)).toThrow(/no relevancy votes/)
  })
  it('stops on a reply without a contest, unless it is the fixed refusal', () => {
    const f = benchmarkFile()
    f.council_tracking.tournament_votes = []
    expect(() => runDialogues(f)).toThrow(/no tournament/)
    for (const r of f.council_tracking.relevancy_votes) r.fixed_refusal = true
    expect(runDialogues(f).conversations[0].interactions[0].council!.answer_contest).toBeNull()
  })
  it('gives the same comparison shape as the April dialogues', () => {
    const { comparison } = modeComparison(logged(), demo(), { id: 'ex_scope', dataset: 'BIRD' })
    expect(Object.keys(comparison.modes).sort()).toEqual(['ground_truth', 'predicted', 'taxonomy_free', 'taxonomy_only'])
    expect(comparison.modes.ground_truth?.correct).toBe(true)
    const reply = comparison.modes.ground_truth?.turns[1]
    expect(reply).toMatchObject({ role: 'simulated_user', relevancy: 'relevant', text: 'I want the total number for each district individually.' })
    if (reply?.role !== 'simulated_user') throw new Error('not a reply')
    expect(reply.contest?.wins).toEqual({ 'GPT-OSS-120B': 0, 'Qwen3.5-122B-A10B-FP8': 2, 'NVIDIA-Nemotron-3-Super-120B-A12B-FP8': 1 })
  })
})
