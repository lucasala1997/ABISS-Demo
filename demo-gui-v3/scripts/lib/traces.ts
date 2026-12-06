/*
 * Pure converters from ABISS run logs (as exported for the demo: screen1_generation_traces_*,
 * screen1_vote_meanings_*, screen3_dialogues_4_modes_*) to the objects of demo_data.
 * Used by scripts/import_traces.ts. Nothing is invented: what the run did not log stays null.
 */
import type { AgentTurn, AnswerContest, CouncilVote, DecisionRuleT, GenerationTrace, ModeComparison, ScenarioBranch, ScenarioBranches, StageResult, Turn, TypeIdT } from '../../src/data/schema'
import { stageDecision, supportsKeeping, voteHasAttempt } from '../../src/data/votes'
import { birdTables, nlqObject, subcategoryOf, type AnnotationRecord, type BirdTablesEntry, type Taxonomy } from './convert'

type Question = AnnotationRecord['question']

/** April has the vote only; the run of the export of stage 7 adds the reason and the attempt. */
interface LoggedVote {
  model_name: string
  /** null: the query gave no usable result (stages 5 and 6 of the run files) */
  vote: boolean | number | null
  rationale?: string | null
  /** the compared category, when the log names it on the vote */
  competitor?: string | null
  attempt?: Pick<CouncilVote, 'sql' | 'executes' | 'problem' | 'row_count' | 'judged_valid' | 'judgments' | 'wrote_question' | 'on_every_reading'>
}
interface LoggedVotes {
  votes: LoggedVote[]
  aggregate_result: boolean
  removed: boolean
}
interface LoggedStage {
  stage: number
  stage_name: string
  votes: LoggedVotes | null
}

interface DemoStage {
  id: number
  name: string
  applies_to: string[]
  uses_council: boolean
  est_latency_ms: number
  decision_rule?: DecisionRuleT
}
interface DemoLike {
  models: { council: string[]; agents: { id: string; name: string; est_turn_latency_ms: number }[] }
  taxonomy: Taxonomy & { categories: { type: string; name: string; subcategories: { id: string; name: string }[] }[] }
  validation_stages: DemoStage[]
  simulated_user: { est_latency_ms: { label_vote_per_model: number; reply_generation_per_model: number; pairwise_tournament: number } }
  scenario1_generation_traces?: { generation: { step: string; est_latency_ms: number }[] }[]
}

/** "/raid/.../models/gpt-oss-120b_vs_Structure Ambiguity" → "GPT-OSS-120B" (name in models.council). */
export function councilName(raw: string, council: string[]): string {
  const base = raw.split('/').pop()!.replace(/_vs_.*$/, '')
  const hit = council.find((c) => c.toLowerCase() === base.toLowerCase())
  if (!hit) throw new Error(`model "${base}" is not in models.council (${council.join(', ')})`)
  return hit
}

/* Short chip labels for each raw vote value. The full meaning (vote_meaning, decision) comes from the run. */
const VOTE_LABELS: Record<number, Record<string, string>> = {
  3: { true: 'fits category', false: 'does not fit' },
  4: { true: 'SQL answers it', false: 'SQL does not' },
  5: { true: 'solved without evidence', false: 'needs evidence' },
  6: { true: 'solved without hidden knowledge', false: 'not solved' },
  7: { true: 'found a valid SQL', false: 'no valid SQL' },
  8: { true: 'good feedback', false: 'poor feedback' },
  9: { 0: 'prefers own category', 1: 'prefers the other' },
  10: { true: 'style matches', false: 'style off' },
}

function ruleOf(m: { decision?: string; vote_values?: string }): DecisionRuleT | undefined {
  if (m.vote_values) return 'pairwise'
  if (!m.decision) return undefined
  if (/removed if ANY/i.test(m.decision)) return 'any_removes'
  if (/removed if a majority/i.test(m.decision)) return 'majority_removes'
  if (/kept if a majority/i.test(m.decision)) return 'majority_keeps'
  throw new Error(`cannot read a decision rule from "${m.decision}"`)
}

type StageMetaOut = Pick<DemoStage, 'decision_rule'> & { vote_meaning?: string; decision?: string; vote_labels?: Record<string, string> }

/** validation_stages[] additions from screen1_vote_meanings_*.json, keyed by stage id. */
export function stageMeta(meanings: { stages: Record<string, { council?: boolean; vote_true_means?: string; vote_values?: string; decision?: string }> }) {
  const out: Record<number, StageMetaOut> = {}
  for (const [key, m] of Object.entries(meanings.stages)) {
    const id = parseInt(key, 10)
    if (m.council === false) continue
    const rule = ruleOf(m)
    out[id] = { decision_rule: rule, vote_meaning: m.vote_true_means ?? m.vote_values, decision: m.decision, vote_labels: VOTE_LABELS[id] }
  }
  return out
}

/** "Semantic Mapping Ambiguity / Entity Ambiguity" or "Structure Ambiguity / Attachment" → subcategory id. */
function comparedSubcategory(entry: string, tax: DemoLike['taxonomy']) {
  const inBrackets = entry.match(/^(.*?)\s*\((.*)\)$/)
  const [cat, sub] = inBrackets ? [inBrackets[1], inBrackets[2]] : entry.split('/').map((s) => s.trim())
  const want = (sub ?? cat).toLowerCase()
  for (const c of tax.categories)
    for (const s of c.subcategories)
      if ((!sub || c.name === cat) && (s.name.toLowerCase() === want || s.name.toLowerCase().startsWith(want))) return { id: s.id, category: c.name }
  throw new Error(`no subcategory for "${entry}"`)
}

function stageResults(logged: LoggedStage[], d: DemoLike, type: string, pairwiseOrder: string[] = []): StageResult[] {
  const out: StageResult[] = []
  for (const stage of [...d.validation_stages].sort((a, b) => a.id - b.id)) {
    const entry = logged.find((s) => s.stage === stage.id)
    const lg = entry?.votes
    const time = { est_latency_ms: stage.est_latency_ms }
    if (lg) {
      const rule = stage.decision_rule
      if (!rule) throw new Error(`stage ${stage.id} has votes but no decision_rule`)
      const n = d.models.council.length
      const votes = lg.votes.map((v, k) => {
        const vote = {
          model: councilName(v.model_name, d.models.council),
          vote: v.vote === null ? ('none' as const) : supportsKeeping(rule, v.vote) && !v.attempt?.on_every_reading ? ('pass' as const) : ('fail' as const),
          raw: v.vote,
          // the run measures whole batches: a vote has no time of its own
          est_latency_ms: null,
          rationale: v.rationale ?? null,
          ...v.attempt,
        }
        if (rule !== 'pairwise') return vote
        if (v.competitor) return { ...vote, against: comparedSubcategory(v.competitor, d.taxonomy).id }
        const cmp = comparedSubcategory(pairwiseOrder[Math.floor(k / n)] ?? '', d.taxonomy)
        const suffix = v.model_name.match(/_vs_(.*)$/)?.[1]
        if (suffix !== cmp.category) throw new Error(`stage ${stage.id} vote ${k}: "${suffix}" does not match "${cmp.category}"`)
        return { ...vote, against: cmp.id }
      })
      const outcome = lg.removed ? ('fail' as const) : ('pass' as const)
      if (stageDecision(rule, votes).pass !== !lg.removed) throw new Error(`stage ${stage.id}: votes and logged outcome disagree`)
      out.push({ stage: stage.id, outcome, ...time, votes })
      if (outcome === 'fail') break
    } else if (!stage.applies_to.includes(type)) out.push({ stage: stage.id, outcome: 'skipped', est_latency_ms: 0, votes: [] })
    else if (!stage.uses_council) out.push({ stage: stage.id, outcome: 'pass', ...time, votes: [] })
    else throw new Error(`stage ${stage.id} applies to ${type} questions but the log has no votes`)
  }
  return out
}

/** Estimated generation times by step, taken from the trace already in the JSON (the run logged none). */
function generationEstimates(d: DemoLike): Record<string, number> {
  const out: Record<string, number> = {}
  for (const t of d.scenario1_generation_traces ?? []) for (const g of t.generation) out[g.step] ??= g.est_latency_ms
  return out
}

/** Id of the annotated example that holds the logged question (same text and same reference SQL). */
export function annotatedMatch(
  examples: { id: string; nlq?: string; gt_sql?: string[]; annotation?: unknown }[],
  q: Pick<Question, 'question' | 'sql'>,
): string | undefined {
  return examples.find((e) => e.annotation && e.nlq === q.question && e.gt_sql?.[0] === q.sql)?.id
}

export function keptTrace(
  logged: { question: Question; stages: LoggedStage[] },
  d: DemoLike,
  opts: { id: string; dataset: string; source: string; pairwiseOrder?: string[] },
) {
  const example = {
    id: opts.id,
    status: 'selected_provisional',
    ...nlqObject(logged.question, d.taxonomy, opts.dataset),
    provenance: 'logged' as const,
    source: opts.source,
    used_in: ['scenario1'],
    alternatives_record_indices: [] as number[],
  }
  const est = generationEstimates(d)
  const trace: GenerationTrace = {
    example_id: opts.id,
    provenance: 'logged',
    source: opts.source,
    outcome: 'accepted',
    generation: [
      { step: 'nlq_object', model: null, est_latency_ms: est.nlq_object ?? 25000, output_ref: `examples[${opts.id}]` },
      { step: 'ground_truth_sql', model: null, est_latency_ms: est.ground_truth_sql ?? 18000, output_ref: `examples[${opts.id}].gt_sql` },
    ],
    validation: stageResults(logged.stages, d, example.type, opts.pairwiseOrder),
  }
  return { example, trace }
}

/** The April log kept only the text and the votes of a rejected candidate. Stage 7 implies an unanswerable one. */
export function rejectedTrace(logged: { question_text: string; stages: LoggedStage[] }, d: DemoLike, opts: { dataset: string; source: string; notLogged: string[] }): GenerationTrace {
  const validation = stageResults(logged.stages, d, 'unanswerable')
  const last = validation[validation.length - 1]
  if (last?.outcome !== 'fail') throw new Error('the rejected trace does not end with a failed stage')
  return {
    example_id: null,
    question: { nlq: logged.question_text, type: 'unanswerable', dataset: opts.dataset, subcategory: null, db_id: null },
    not_logged: opts.notLogged,
    provenance: 'logged',
    source: opts.source,
    outcome: 'rejected',
    rejected_at_stage: last.stage,
    generation: [],
    validation,
  }
}

/* ---------- the candidates rejected at stage 7, in the format of the run files ---------- */

interface RunVote {
  model_name: string
  vote: boolean | number | null
  /** true: this model wrote the question; false: it did not; null: the writer is not known. With false or null the vote counts. */
  wrote_question?: boolean | null
  competitor?: string | null
  tries?: { free_answer?: string }[]
}
interface RunStage {
  stage_name: string
  question_votes: { question_id: string; votes: RunVote[]; aggregate_result: boolean }[]
  challenger_attempts?: { question_id: string; model_name: string; sql: string | null; problem: string | null; row_count: number | null }[]
  attempt_judgments?: { question_id: string; attempt_model: string; accepted: boolean; judge_votes: RunVote[] }[]
}
/** questions_council_tracking.json (key stages) with the records of the questions as they entered stage 7. */
export interface Stage7File {
  source: string
  questions: (Question & { question_id: string; generator_model?: string | null; ambiguity_group_id?: string | null })[]
  stages: RunStage[]
  generation_answers?: { model_name: string; step: string; question_ids: string[] }[]
}

/** Ids of validation_stages, by name in the run. Stages the demo does not have are refused, not dropped. */
const RUN_STAGES: Record<string, number> = {
  duplicate_removal: 1,
  sql_executability: 2,
  category_conformance: 3,
  gt_satisfaction: 4,
  evidence_necessity: 5,
  ambiguity_verification: 6,
  unsolvability_verification: 7,
  feedback_quality_check: 8,
  category_consistency: 9,
  style_conformance: 10,
}
const CHALLENGE_STAGE = 7

/** The free answer of a model, if it explains anything: a bare {"answer": "Yes"} does not. */
function reasonOf(v: RunVote): string | null {
  const text = v.tries?.at(-1)?.free_answer?.trim()
  if (!text) return null
  try {
    JSON.parse(text)
    return null
  } catch {
    return text
  }
}

function attemptOf(v: RunVote, questionId: string, stage: RunStage, council: string[]): NonNullable<LoggedVote['attempt']> {
  const model = councilName(v.model_name, council)
  const same = (other: string) => councilName(other, council) === model
  const tried = stage.challenger_attempts?.find((a) => a.question_id === questionId && same(a.model_name))
  const judged = stage.attempt_judgments?.find((j) => j.question_id === questionId && same(j.attempt_model))
  const wrote = v.wrote_question === true
  if (!wrote && judged && (v.vote === true) !== judged.accepted) throw new Error(`stage ${CHALLENGE_STAGE}: ${model} votes ${v.vote}, but the council ${judged.accepted ? 'accepts' : 'rejects'} its query`)
  if (!wrote && !judged && v.vote === true) throw new Error(`stage ${CHALLENGE_STAGE}: ${model} votes true, but no judgment of its query is logged`)
  return {
    ...(tried?.sql != null && { sql: tried.sql }),
    ...(tried && { executes: tried.problem === null }),
    ...(tried?.problem != null && { problem: tried.problem }),
    ...(tried?.row_count != null && { row_count: tried.row_count }),
    ...(judged && {
      judged_valid: judged.accepted,
      judgments: judged.judge_votes.map((j) => ({
        model: councilName(j.model_name, council),
        accepted: j.vote === true,
        rationale: reasonOf(j),
        ...(j.wrote_question && { wrote_question: true }),
      })),
    }),
    ...(wrote && { wrote_question: true }),
  }
}

/** What the rule of stage 7 means, in place of the sentence of the April export, which counts the votes of the April trace. */
export const stage7StageTexts = {
  vote_meaning: 'the model wrote SQL that runs and that a majority of the council accepts as an answer',
  decision: 'removed if ANY model that did not write the question votes true: one solution shows the question is answerable.',
}

const TIE_REJECTS = 'kept if its counted Yes votes outnumber its counted No votes; a tie rejects it. The model that wrote the question does not count.'
const NO_USABLE_RESULT = 'no usable result'

/** The rules of the code of the final run (the ABISS authors, stage_votes_camera_ready_code.txt, 6 Nov), which replace those of the April export. */
export function runStageMeta(): Record<number, StageMetaOut> {
  const keeps = (id: number, vote_meaning: string): StageMetaOut => ({ decision_rule: 'majority_keeps', vote_meaning, decision: TIE_REJECTS, vote_labels: VOTE_LABELS[id] })
  return {
    3: keeps(3, 'the model judges that the question fits its category'),
    4: keeps(4, 'the model judges that the reference SQL answers the question'),
    5: {
      decision_rule: 'majority_removes',
      vote_meaning: 'without the evidence, the query of the model gives the reference result',
      decision: 'removed if a majority of the counted usable votes is true, or if no counted vote is usable. A query that is empty or does not run leaves the count.',
      vote_labels: { ...VOTE_LABELS[5], null: NO_USABLE_RESULT },
    },
    6: {
      decision_rule: 'one_query_removes',
      vote_meaning: 'without the hidden knowledge, the query of the model gives the reference result of this reading',
      decision: "removed if one query gives the reference result of every reading, the writer's query included, or if no counted vote is usable.",
      vote_labels: { ...VOTE_LABELS[6], null: NO_USABLE_RESULT },
    },
    7: { decision_rule: 'any_removes', ...stage7StageTexts, vote_labels: VOTE_LABELS[7] },
    8: keeps(8, 'the model judges that the feedback is good'),
    9: {
      decision_rule: 'pairwise',
      vote_meaning: '0 = the own category of the question won against the other one, 1 = the other one won',
      decision: 'kept if the own category wins a strict majority of the counted votes against every other category.',
      vote_labels: VOTE_LABELS[9],
    },
    10: keeps(10, 'the model judges that the question matches its requested style'),
  }
}

const NO_SINGLE_TIMES = 'the time of each vote and of each question: the run measures whole batches only'

function pickQuestion(file: Stage7File, questionId: string | undefined, flag: string) {
  const ids = file.questions.map((q) => q.question_id)
  if (!questionId && ids.length !== 1) throw new Error(`the file has ${ids.length} candidates, choose one with ${flag}: ${ids.join(', ')}`)
  const q = file.questions.find((x) => x.question_id === (questionId ?? ids[0]))
  if (!q) throw new Error(`no candidate ${questionId} in the file: ${ids.join(', ')}`)
  return q
}

/** Whether this model's vote is true on every reading of the question (stage 6: one query passes them all). */
function trueOnEveryReading(file: Stage7File, stage: RunStage, questionId: string, model: string) {
  const group = file.questions.find((q) => q.question_id === questionId)?.ambiguity_group_id
  if (!group) throw new Error(`${questionId} has no ambiguity_group_id: its readings cannot be compared at ${stage.stage_name}`)
  return file.questions
    .filter((q) => q.ambiguity_group_id === group)
    .every((q) => {
      const entry = stage.question_votes.find((x) => x.question_id === q.question_id)
      if (!entry) throw new Error(`the reading ${q.question_id} has no votes at ${stage.stage_name}`)
      return entry.votes.find((v) => v.model_name === model)?.vote === true
    })
}

function runStages(file: Stage7File, d: DemoLike, questionId: string): LoggedStage[] {
  const stages: LoggedStage[] = []
  for (const s of file.stages) {
    const entry = s.question_votes.find((x) => x.question_id === questionId)
    if (!entry) continue
    const id = RUN_STAGES[s.stage_name]
    if (id === undefined) throw new Error(`the run has the stage "${s.stage_name}", which validation_stages does not have: decide what to show before importing it`)
    const oneQuery = d.validation_stages.find((x) => x.id === id)?.decision_rule === 'one_query_removes'
    stages.push({
      stage: id,
      stage_name: s.stage_name,
      votes: {
        aggregate_result: entry.aggregate_result,
        removed: !entry.aggregate_result,
        votes: entry.votes.map((v) => ({
          model_name: v.model_name,
          vote: v.vote,
          rationale: reasonOf(v),
          competitor: v.competitor,
          attempt:
            id === CHALLENGE_STAGE
              ? attemptOf(v, questionId, s, d.models.council)
              : {
                  ...(v.wrote_question && { wrote_question: true }),
                  ...(oneQuery && v.vote === true && trueOnEveryReading(file, s, questionId, v.model_name) && { on_every_reading: true }),
                },
        })),
      },
    })
  }
  return stages
}

export const runValidation = (file: Stage7File, d: DemoLike, questionId: string, type: string) => stageResults(runStages(file, d, questionId), d, type)

export function stage7Candidate(file: Stage7File, d: DemoLike, opts: { dataset: string; questionId?: string }): GenerationTrace {
  const q = pickQuestion(file, opts.questionId, '--rejected')
  const questionId = q.question_id
  const { nlq, type, dataset, subcategory, db_id, style, difficulty, evidence, feedback } = nlqObject(q, d.taxonomy, opts.dataset)
  const validation = runValidation(file, d, questionId, type)
  const last = validation[validation.length - 1]
  if (last?.outcome !== 'fail' || last.stage !== CHALLENGE_STAGE) throw new Error(`candidate ${questionId} is not rejected at stage ${CHALLENGE_STAGE}`)
  const noQuery = last.votes.filter((v) => !voteHasAttempt(v)).map((v) => `the attempt of ${v.model}`)
  return {
    example_id: null,
    question: { nlq, type: type as TypeIdT, dataset, subcategory, db_id, style, difficulty, evidence, feedback, generator_model: q.generator_model ?? null },
    not_logged: [NO_SINGLE_TIMES, ...noQuery],
    provenance: 'logged',
    source: file.source,
    outcome: 'rejected',
    rejected_at_stage: last.stage,
    generation: [],
    validation,
  }
}

/** The accepted question in the format of the run files: its votes, and the models that wrote the question and the SQL. */
export function runAccepted(file: Stage7File, d: DemoLike, opts: { id: string; dataset: string; questionId?: string }) {
  const q = pickQuestion(file, opts.questionId, '--accepted')
  const kept = keptTrace({ question: q, stages: runStages(file, d, q.question_id) }, d, { id: opts.id, dataset: opts.dataset, source: file.source })
  if (kept.trace.validation.some((s) => s.outcome === 'fail')) throw new Error(`candidate ${q.question_id} is not accepted: choose another one with --accepted`)
  const writer = (step: string) => {
    const name = file.generation_answers?.find((a) => a.step === step && a.question_ids.includes(q.question_id))?.model_name.split('/').pop()
    return name === undefined ? null : (d.models.council.find((c) => c.toLowerCase() === name.toLowerCase()) ?? name)
  }
  const models = [writer('question'), writer('sql')]
  return { example: kept.example, trace: { ...kept.trace, generation: kept.trace.generation.map((g, i) => ({ ...g, model: models[i] })) } }
}

/** A test of the pipeline can prepare the import, but it is not data of the demo or of the paper. */
export const isTestRun = (fileName: string, source: string) => /smoke/i.test(fileName) || /smoke/i.test(source)

/** A rejected candidate can sit on a database outside the demo set: its schema comes from the tables file of the run. */
export function addMissingDatabase(
  data: { databases: { id: string }[] },
  dbId: string,
  tables: BirdTablesEntry[],
  opts: { dataset: string; file: string; date: string },
): boolean {
  if (data.databases.some((x) => x.id === dbId)) return false
  const entry = tables.find((x) => x.db_id === dbId)
  if (!entry) throw new Error(`database "${dbId}" of the rejected candidate is neither in the demo nor in ${opts.file}`)
  data.databases.push({
    id: dbId,
    dataset: opts.dataset,
    name: dbId,
    description: null,
    used_by: [],
    schema_status: `imported from ${opts.file} (${opts.date})`,
    tables: birdTables(entry),
    knowledge_base: [],
  } as { id: string })
  return true
}

const MODE_IDS: Record<string, string> = { ground_truth: 'ground_truth', predicted: 'predicted', no_category: 'taxonomy_only', no_taxonomy: 'taxonomy_free' }

interface LoggedCouncil {
  labels: { model: string; label: string }[]
  winning_label: string
  /** null: the reply is the fixed refusal, no contest took place */
  answer_contest: {
    judgments: { judge: string; candidate_a: string; candidate_b: string; winner: string }[]
    wins_per_candidate: Record<string, number>
    winning_answer_model: string
    margin: number
  } | null
}
interface LoggedConversation {
  question: Question
  category_use: string
  interactions: {
    system_response: { system_question: string | null; system_sql: string | null; system_feedback: string | null }
    user_response: string | null
    relevance: string | null
    council?: LoggedCouncil | null
  }[]
  predicted_category: Question['category']
  solved: boolean
}

function contestOf(c: NonNullable<LoggedCouncil['answer_contest']>, council: string[]): AnswerContest {
  const n = (m: string) => councilName(m, council)
  const judgments = c.judgments.map((j) => ({ judge: n(j.judge), a: n(j.candidate_a), b: n(j.candidate_b), winner: n(j.winner) }))
  const wins = Object.fromEntries(Object.entries(c.wins_per_candidate).map(([m, w]) => [n(m), w]))
  for (const j of judgments) if (j.winner !== j.a && j.winner !== j.b) throw new Error(`contest: judge ${j.judge} picks ${j.winner}, who is not in the pair ${j.a} / ${j.b}`)
  for (const [m, w] of Object.entries(wins))
    if (judgments.filter((j) => j.winner === m).length !== w) throw new Error(`contest: wins of ${m} do not match the judgments`)
  return { judgments, wins, winner: n(c.winning_answer_model), margin: c.margin }
}

type LoggedDialogues = { agent: string; source: string; notes?: string[]; conversations: LoggedConversation[] }

interface LoggedDialoguesNov {
  agent: string
  source: string
  notes?: string | string[]
  nlq: string
  db_id: string
  gold_sql: string
  category: Question['category']
  conversations: {
    mode: string
    solved: boolean
    predicted_category: Question['category']
    interactions: (Omit<LoggedConversation['interactions'][number], 'council'> & {
      council: { labels: Record<string, string>; winning_label: string } | null
      answer_contest: LoggedCouncil['answer_contest'] | null
    })[]
  }[]
}

/** The export of 1 Nov puts the question at the top and the answer contest next to the council: back to the shape of 28 Oct. */
export function normalizeDialogues(logged: LoggedDialogues | LoggedDialoguesNov): LoggedDialogues {
  const isNov = (l: LoggedDialogues | LoggedDialoguesNov): l is LoggedDialoguesNov => l.conversations.some((c) => !('question' in c))
  if (!isNov(logged)) return logged
  const question = { db_id: logged.db_id, question: logged.nlq, sql: logged.gold_sql, category: logged.category } as Question
  return {
    agent: logged.agent,
    source: logged.source,
    notes: logged.notes === undefined ? undefined : [logged.notes].flat(),
    conversations: logged.conversations.map((c) => ({
      question,
      category_use: c.mode,
      solved: c.solved,
      predicted_category: c.predicted_category,
      interactions: c.interactions.map(({ council, answer_contest, ...it }) => ({
        ...it,
        council:
          council && answer_contest
            ? { labels: Object.entries(council.labels).map(([model, label]) => ({ model, label })), winning_label: council.winning_label, answer_contest }
            : null,
      })),
    })),
  }
}

/* ---------- the dialogues, in the format of the run files ---------- */

interface RunRelevancy {
  question_index: number
  interaction_step: number
  per_model_labels: [string, string][]
  winning_label: string
  fixed_refusal?: boolean
}
interface RunTournament {
  question_index: number
  interaction_step: number
  /** candidate_a and candidate_b index candidate_models; winner is the position in the pair: 0 = candidate_a, 1 = candidate_b */
  pairwise_results: { model: string; candidate_a: number; candidate_b: number; winner: number }[]
  final_tallies: number[]
  candidate_models: string[]
  winning_answer_model: string
  margin: number
}
/** <system>.json with the entries of <system>_council_tracking.json. question_index is the position in the whole list of conversations. */
export interface BenchmarkFile {
  source: string
  conversation_indices?: number[]
  run_metadata: { system_agents: string[] }
  conversations: (Omit<LoggedConversation, 'interactions'> & { interactions: Omit<LoggedConversation['interactions'][number], 'council'>[] })[]
  council_tracking: { relevancy_votes: RunRelevancy[]; tournament_votes: RunTournament[] }
}

function runContest(t: RunTournament): LoggedCouncil['answer_contest'] {
  return {
    judgments: t.pairwise_results.map((p) => {
      if (p.winner !== 0 && p.winner !== 1) throw new Error(`tournament: winner ${p.winner} is neither candidate of the pair`)
      const [a, b] = [t.candidate_models[p.candidate_a], t.candidate_models[p.candidate_b]]
      return { judge: p.model, candidate_a: a, candidate_b: b, winner: p.winner === 0 ? a : b }
    }),
    wins_per_candidate: Object.fromEntries(t.candidate_models.map((m, i) => [m, t.final_tallies[i]])),
    winning_answer_model: t.winning_answer_model,
    margin: t.margin,
  }
}

/** The dialogues of the run files, in the shape that modeComparison reads. */
export function runDialogues(file: BenchmarkFile): LoggedDialogues {
  const { system_agents: agents } = file.run_metadata
  if (agents.length !== 1) throw new Error(`the file has ${agents.length} tested systems, expected one: ${agents.join(', ')}`)
  const at = <T extends { question_index: number; interaction_step: number }>(rows: T[], index: number, step: number) => rows.find((r) => r.question_index === index && r.interaction_step === step)
  return {
    agent: agents[0],
    source: file.source,
    conversations: file.conversations.map((c, pos) => {
      const index = file.conversation_indices?.[pos] ?? pos
      return {
        ...c,
        interactions: c.interactions.map((it, step) => {
          if (it.user_response === null) return { ...it, council: null }
          const votes = at(file.council_tracking.relevancy_votes, index, step)
          if (!votes) throw new Error(`conversation ${index}, turn ${step}: a reply with no relevancy votes`)
          const tournament = at(file.council_tracking.tournament_votes, index, step)
          if (!tournament && !votes.fixed_refusal) throw new Error(`conversation ${index}, turn ${step}: a reply with no tournament`)
          return {
            ...it,
            council: {
              labels: votes.per_model_labels.map(([model, label]) => ({ model, label })),
              winning_label: votes.winning_label,
              answer_contest: tournament ? runContest(tournament) : null,
            },
          }
        }),
      }
    }),
  }
}

export function modeComparison(
  logged: LoggedDialogues,
  d: DemoLike,
  opts: { id: string; dataset: string },
) {
  const agent = d.models.agents.find((a) => a.name.toLowerCase() === logged.agent.toLowerCase())
  if (!agent) throw new Error(`agent "${logged.agent}" is not in models.agents`)
  const first = logged.conversations[0]
  for (const c of logged.conversations)
    if (JSON.stringify(c.question) !== JSON.stringify(first.question)) throw new Error('the conversations are not about the same question')
  const u = d.simulated_user.est_latency_ms
  const userEst = u.label_vote_per_model + u.reply_generation_per_model + u.pairwise_tournament

  const modes: ModeComparison['modes'] = {}
  for (const c of logged.conversations) {
    const mode = MODE_IDS[c.category_use]
    if (!mode) throw new Error(`unknown category_use "${c.category_use}"`)
    const turns: Turn[] = []
    for (const it of c.interactions) {
      const s = it.system_response
      const time = { est_latency_ms: agent.est_turn_latency_ms }
      if (s.system_question) turns.push({ role: 'agent', action: 'clarification', text: s.system_question, ...time })
      else if (s.system_sql) turns.push({ role: 'agent', action: 'sql', sql: s.system_sql, ...time })
      else if (s.system_feedback) turns.push({ role: 'agent', action: 'feedback', text: s.system_feedback, ...time })
      if (it.user_response === null) continue
      const k = it.council
      if (!k || !it.relevance) throw new Error(`${c.category_use}: a user reply without council votes`)
      if (k.winning_label !== it.relevance) throw new Error(`${c.category_use}: winning label and relevance disagree`)
      turns.push({
        role: 'simulated_user',
        relevancy: it.relevance.toLowerCase() as 'relevant' | 'technical' | 'irrelevant',
        votes: k.labels.map((l) => ({ model: councilName(l.model, d.models.council), label: l.label.toLowerCase() as 'relevant' | 'technical' | 'irrelevant' })),
        text: it.user_response,
        est_latency_ms: userEst,
        ...(k.answer_contest && { contest: contestOf(k.answer_contest, d.models.council) }),
      })
    }
    const last = [...turns].reverse().find((t) => t.role === 'agent' && t.action !== 'clarification')
    const terminal = last && last.role === 'agent' ? { action: last.action, by: 'agent', ...(last.sql ? { sql: last.sql } : { text: last.text }) } : null
    modes[mode] = { turns, terminal, correct: c.solved }
  }
  const predicted = logged.conversations.find((c) => c.category_use === 'predicted') ?? first
  const example = {
    id: opts.id,
    status: 'selected_provisional',
    ...nlqObject(first.question, d.taxonomy, opts.dataset),
    provenance: 'logged' as const,
    source: logged.source,
    used_in: ['scenario3'],
  }
  const comparison = {
    example_id: opts.id,
    agent_model: agent.id,
    provenance: 'logged' as const,
    predicted_subcategory: subcategoryOf({ question: { category: predicted.predicted_category } }, d.taxonomy).id,
    modes,
    source: logged.source,
    notes: logged.notes ?? [],
  }
  return { example, comparison }
}

/* ---------- Ask the agent: the two recorded continuations of the question with branches ---------- */

const BRANCH_LABELS = { collective: 'All segments combined', distributive: 'Each segment separately' } as const
const BRANCH_MODE = 'ground_truth'

interface LoggedExecution {
  row_count: number
}
interface LoggedReference {
  source_index: number
  sql: string
  row_count: number
}
/** ask_the_agent_<n>_distributive.json: a fixed history (turns 1-2) and one new agent call (turn 3). */
export interface LoggedBranch {
  source: string
  agent: string
  db_id: string
  mode: string
  nlq: string
  dialogue: ({ turn: number; role: string; text?: string; origin: string } & {
    action?: string
    system_sql?: string | null
    call_seconds?: number
    execution?: LoggedExecution
    [outcome: `ex_vs_reference_${string}`]: unknown
  })[]
  reference_sql_distributive?: LoggedReference
  reference_sql_collective?: { sql: string }
}

interface BranchExample {
  id: string
  db_id: string
  nlq: string
  gt_sql: string[]
}

const sumsColumn = (sql: string, column: string) => new RegExp(`SUM\\(\\s*(\\w+\\.)?${column}\\s*\\)`, 'i').test(sql)

function outcomeNote(reference: LoggedReference, sql: string, rows: number | undefined, collectiveSql: string | undefined) {
  const counts = rows === undefined ? '' : ` This query returns ${rows} rows, the reference ${reference.row_count}.`
  const columns =
    sumsColumn(reference.sql, 'Price') && sumsColumn(sql, 'Amount') && collectiveSql && sumsColumn(collectiveSql, 'Amount')
      ? ' That reference sums Price, while this query and the reference of the other reading sum Amount: the two references measure different columns.'
      : ''
  return `Compared with the reference SQL of a twin question of the benchmark, with the same text and this reading in its hidden knowledge.${counts}${columns}`
}

function distributiveBranch(logged: LoggedBranch, d: DemoLike, comparison: ModeComparison, example: BranchExample, opening: AgentTurn): ScenarioBranch {
  const agent = d.models.agents.find((a) => a.id === comparison.agent_model)
  if (logged.agent.toLowerCase() !== agent?.name.toLowerCase()) throw new Error(`branch log: agent "${logged.agent}" is not the agent of the dialogues (${agent?.name})`)
  if (logged.nlq !== example.nlq || logged.db_id !== example.db_id) throw new Error(`branch log: question or database differ from ${example.id}`)
  if (logged.mode !== BRANCH_MODE) throw new Error(`branch log: category mode "${logged.mode}", expected ${BRANCH_MODE}`)
  const [first, reply, turn] = logged.dialogue
  if (first?.text !== opening.text) throw new Error('branch log: the opening turn is not the recorded clarification')
  if (reply?.role !== 'user' || !reply.text) throw new Error('branch log: turn 2 must be the reply of the user')
  if (turn?.role !== 'agent' || turn.action !== 'sql' || !turn.system_sql)
    throw new Error('branch log: turn 3 of the agent is not an SQL query; decide what to show before importing it')
  if (typeof turn.call_seconds !== 'number') throw new Error('branch log: turn 3 has no call_seconds')
  if (logged.reference_sql_collective && logged.reference_sql_collective.sql !== example.gt_sql[0])
    throw new Error(`branch log: the collective reference is not the one of ${example.id}`)

  const sql = turn.system_sql
  const ref = logged.reference_sql_distributive
  const outcome = ref ? turn[`ex_vs_reference_${ref.source_index}_april_rule`] : undefined
  return {
    id: 'distributive',
    label: BRANCH_LABELS.distributive,
    user_reply: reply.text,
    turns: [{ role: 'agent', action: 'sql', sql, est_latency_ms: Math.round(turn.call_seconds * 1000), latency_measured: true }],
    terminal: { action: 'sql', by: 'agent', sql },
    correct: typeof outcome === 'boolean' ? outcome : null,
    provenance: 'logged',
    origin_note: `This reply is written by hand, not by the simulated user. The agent's turn was ${turn.origin} with the original code of the benchmark run: it is not a dialogue of the benchmark.`,
    outcome_note: ref ? outcomeNote(ref, sql, turn.execution?.row_count, example.gt_sql[0]) : null,
    reference_sql: ref?.sql ?? null,
    reference_source_index: ref?.source_index ?? null,
    source: logged.source,
  }
}

/** scenario2_branches: the collective branch is the Ground Truth dialogue; the distributive one comes from its own log, when it has arrived. */
export function scenario2Branches(comparison: ModeComparison, d: DemoLike, example: BranchExample, distributive?: LoggedBranch): ScenarioBranches {
  const gt = comparison.modes[BRANCH_MODE]
  const [opening, reply, ...rest] = gt?.turns ?? []
  if (opening?.role !== 'agent' || opening.action !== 'clarification') throw new Error(`${example.id}: the ${BRANCH_MODE} dialogue does not open with a clarification`)
  if (reply?.role !== 'simulated_user') throw new Error(`${example.id}: the clarification is not followed by a reply of the simulated user`)
  const turns = rest.filter((t): t is AgentTurn => t.role === 'agent')
  if (turns.length !== rest.length || turns.length === 0) throw new Error(`${example.id}: after the reply the ${BRANCH_MODE} dialogue must hold agent turns only`)
  return {
    example_id: example.id,
    agent_model: comparison.agent_model,
    mode: BRANCH_MODE,
    opening_turn: opening,
    branches: [
      {
        id: 'collective',
        label: BRANCH_LABELS.collective,
        user_reply: reply.text,
        turns,
        terminal: gt.terminal as ScenarioBranch['terminal'],
        correct: gt.correct,
        provenance: comparison.provenance,
        origin_note: 'Recorded in the benchmark run: the simulated user gave this reply, and the agent answered it.',
        outcome_note: null,
        reference_sql: example.gt_sql[0] ?? null,
      },
      distributive
        ? distributiveBranch(distributive, d, comparison, example, opening)
        : { id: 'distributive', label: BRANCH_LABELS.distributive, user_reply: null, turns: [], terminal: null, correct: null, provenance: null },
    ],
  }
}

/* ---------- models ---------- */

/** in_council follows models.council: an agent is never added here, only marked. */
export function markCouncilAgents(models: { council: string[]; agents: { name: string; in_council?: boolean }[] }) {
  for (const a of models.agents) a.in_council = models.council.includes(a.name)
}
