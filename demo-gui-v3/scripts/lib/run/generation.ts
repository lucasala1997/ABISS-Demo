import type { QuestionDetail, QuestionsFile, RunVote, StageCheck, StageRun } from '../../../src/data/detailSchema'
import type { Collection, Database, QuestionIndexRow, StageRunCounts, TypeIdT, ValidationStage } from '../../../src/data/schema'
import { stageDecision, supportsKeeping } from '../../../src/data/votes'
import { splitEvidence } from '../convert'
import { competitorId, runModels, stageName, stageNumber, stripModelPaths, subcategoryId, type CouncilAgent, type TaxonomyLike } from './names'
import { assertSameKept, recordRemovals } from './outcomes'
import { meaningIndex, questionKey, type AnswerTry, type AttemptJudgmentRaw, type ChallengerAttemptRaw, type ModelVoteRaw, type QuestionVotesRaw, type RunPackage, type RunRecord, type StageEventRaw } from './raw'
import { JUDGED_ONCE, RUN_STAGES, stageApplies } from './stages'

/** The parts of the demo JSON the import reads: it works on the file as written, not on the parsed copy. */
export interface DemoJson {
  taxonomy: TaxonomyLike
  models: { council: string[]; agents: { id: string; name: string; in_council?: boolean }[]; generators?: string[] }
  styles: string[]
  difficulties: string[]
  validation_stages: ValidationStage[]
  databases: Database[]
  paper_results: { ablation: Record<string, unknown> }
  collections?: Collection[]
  question_index?: QuestionIndexRow[]
  demo_defaults?: { generate?: string; benchmark?: string; modes?: string; system?: string }
  overview?: { input_formats?: { items: string[]; source: string }; taxonomy_origin?: { text: string; source: string } }
  // the rest of the file passes through untouched
  [key: string]: unknown
}

export interface GenerationImport {
  index: QuestionIndexRow[]
  /** "<db_id>/<subcategory>.json" → the candidates of that database and subcategory */
  files: Map<string, QuestionsFile>
  stages: ValidationStage[]
  generators: string[]
  /** the council of the run (the models that voted, its validator_models): the paper's, or another */
  council: string[]
  /** the models of the run the demo did not know (another council): agents outside the paper's council */
  agents: CouncilAgent[]
  databases: string[]
  longestSql: { id: string; chars: number }
}

const PARTNER = 'group_partner_removed'
const lastAnswer = (tries: AnswerTry[]) => tries.at(-1)?.free_answer ?? null

const typeOf = (q: RunRecord): TypeIdT => (q.category.answerable ? 'answerable' : q.category.solvable ? 'ambiguous' : 'unanswerable')

function byRecord<T extends { question_id: string | null }>(list: T[]): Map<string, T[]> {
  const m = new Map<string, T[]>()
  for (const x of list) {
    if (x.question_id === null) continue
    const at = m.get(x.question_id)
    if (at) at.push(x)
    else m.set(x.question_id, [x])
  }
  return m
}

interface StageLookup {
  votes: Map<string, QuestionVotesRaw[]>
  events: Map<string, StageEventRaw[]>
  attempts: Map<string, ChallengerAttemptRaw[]>
  judgments: Map<string, AttemptJudgmentRaw[]>
  checked: number
}

/**
 * reached: a run still at work (loadPartialRunPackage): the last step it ended (-1 none, 0 the placeholder check, 1 to
 * 10 the stages). Its candidates still in are "pending", and the stages after reached are "pending" for them.
 */
export function buildGeneration(pkg: RunPackage, d: DemoJson, collection: { id: string; source: string }, reached?: number): GenerationImport {
  const partial = reached !== undefined
  const settings = pkg.tracking.run_manifest?.settings
  const listed = (x: unknown) => (Array.isArray(x) ? x.map(String) : undefined)
  const declaredWriters = listed(settings?.generator_models)
  const declaredCouncil = listed(settings?.validator_models)
  // the models of the run: those of another council than the paper's become agents. Every name of the package is met
  // here, before the reasons are read, so that their server paths are all turned into names.
  const models = runModels(d, [...(declaredCouncil ?? []), ...(declaredWriters ?? [])])
  for (const q of pkg.candidates) if (q.generator_model !== null) models.name(q.generator_model)
  for (const g of pkg.tracking.generation_answers) models.name(g.model_name)
  const voters = new Set<string>()
  for (const s of pkg.tracking.stages) {
    for (const v of s.question_votes.flatMap((x) => x.votes)) voters.add(models.name(v.model_name))
    for (const a of s.challenger_attempts) models.name(a.model_name)
    for (const j of s.attempt_judgments) {
      models.name(j.attempt_model)
      for (const v of j.judge_votes) voters.add(models.name(v.model_name))
    }
  }
  const known = models.known
  const model = models.name
  const removals = recordRemovals(pkg.tracking)
  assertSameKept(pkg.candidates, removals, pkg.kept)

  const lookup = new Map<number, StageLookup>()
  for (const s of pkg.tracking.stages)
    lookup.set(stageNumber(s.stage_name), {
      votes: byRecord(s.question_votes),
      events: byRecord(s.events),
      attempts: byRecord(s.challenger_attempts),
      judgments: byRecord(s.attempt_judgments),
      checked: s.validities.length,
    })

  const questionAnswer = new Map<string, string>()
  const sqlAnswer = new Map<string, string>()
  for (const g of pkg.tracking.generation_answers) for (const id of g.question_ids) (g.step === 'question' ? questionAnswer : sqlAnswer).set(id, model(g.model_name))

  function vote(stage: ValidationStage, recordId: string, mv: ModelVoteRaw, at: StageLookup): RunVote {
    const rule = stage.decision_rule!
    const out: RunVote = {
      model: model(mv.model_name),
      vote: mv.vote === null ? 'none' : supportsKeeping(rule, mv.vote) ? 'pass' : 'fail',
      raw: mv.vote,
      rationale: lastAnswer(mv.tries),
    }
    if (mv.wrote_question) out.wrote_question = true
    if (mv.competitor !== null && mv.competitor !== undefined) out.against = competitorId(mv.competitor, d.taxonomy)
    const attempt = at.attempts.get(recordId)?.find((a) => a.model_name === mv.model_name)
    if (attempt) {
      out.sql = attempt.sql
      out.executes = attempt.row_count !== null
      if (attempt.problem !== null) out.problem = attempt.problem
      if (attempt.row_count !== null) out.row_count = attempt.row_count
    }
    const judgment = at.judgments.get(recordId)?.find((j) => j.attempt_model === mv.model_name)
    if (judgment) {
      out.judged_valid = judgment.accepted
      out.judgments = judgment.judge_votes.map((j) => ({
        model: model(j.model_name),
        accepted: j.vote === true,
        rationale: lastAnswer(j.tries),
        ...(j.wrote_question ? { wrote_question: true } : {}),
      }))
    }
    return out
  }

  /** What a stage did with one record. */
  function check(stage: ValidationStage, q: RunRecord, meaning: number | null): StageCheck {
    const at = lookup.get(stage.id)
    const removal = removals.get(q.question_id)
    const here = removal?.stage === stage.id
    const events = at?.events.get(q.question_id) ?? []
    const logged = at?.votes.get(q.question_id)?.[0]
    if (stage.uses_council && !logged)
      throw new Error(`${stageName(stage.id)}: no votes for ${q.question_id}, which reached this stage and is of a kind it checks`)
    const votes = logged && at ? logged.votes.map((mv) => vote(stage, q.question_id, mv, at)) : []
    if (logged) {
      const recomputed = stageDecision(stage.decision_rule, votes).pass
      if (recomputed !== logged.aggregate_result)
        throw new Error(
          `${stageName(stage.id)}: the decision recomputed from the votes of ${q.question_id} is ${recomputed ? 'kept' : 'removed'}, the run says ${logged.aggregate_result ? 'kept' : 'removed'}`,
        )
    }
    return {
      meaning,
      outcome: here && !removal.partner ? 'fail' : 'pass',
      reasons: events.filter((e) => e.event !== PARTNER && e.detail).map((e) => stripModelPaths(e.detail!, known)),
      partner_removed: here && removal.partner,
      votes,
    }
  }

  const groups = new Map<string, RunRecord[]>()
  for (const q of pkg.candidates) {
    const key = questionKey(q.question_id)
    const g = groups.get(key)
    if (g) g.push(q)
    else groups.set(key, [q])
  }

  const index: QuestionIndexRow[] = []
  const files = new Map<string, QuestionsFile>()
  const removedQuestions = new Map<number, number>()
  let longestSql = { id: '', chars: 0 }

  for (const [id, unsorted] of groups) {
    const records = [...unsorted].sort((a, b) => meaningIndex(a.question_id) - meaningIndex(b.question_id))
    const first = records[0]
    const type = typeOf(first)
    const subcategory = subcategoryId(first.category, d.taxonomy)
    if (first.generator_model === null || first.requested_difficulty === null)
      throw new Error(`${first.question_id}: generator_model or requested_difficulty is null, so it is not a question of a generation run`)
    const generator = model(first.generator_model)
    const stops = records.flatMap((q) => removals.get(q.question_id)?.stage ?? [])
    const rejectedAt = stops.length ? Math.min(...stops) : undefined
    if (rejectedAt !== undefined) removedQuestions.set(rejectedAt, (removedQuestions.get(rejectedAt) ?? 0) + 1)

    const validation: StageRun[] = RUN_STAGES.map((stage) => {
      if (rejectedAt !== undefined && stage.id > rejectedAt) return { stage: stage.id, outcome: 'unreached', checks: [] }
      if (!stageApplies(stage, type, subcategory)) return { stage: stage.id, outcome: 'skipped', checks: [] }
      if (partial && rejectedAt === undefined && stage.id > reached!) return { stage: stage.id, outcome: 'pending', checks: [] }
      const perRecord = records.map((q, j) => check(stage, q, records.length > 1 ? j : null))
      const once = records.length === 1 || JUDGED_ONCE.has(stage.id)
      const checks = once
        ? [{ ...perRecord[0], meaning: null, outcome: perRecord.some((c) => c.outcome === 'fail') ? ('fail' as const) : ('pass' as const), reasons: [...new Set(perRecord.flatMap((c) => c.reasons))], partner_removed: false }]
        : perRecord
      return { stage: stage.id, outcome: rejectedAt === stage.id ? 'fail' : 'pass', checks }
    })

    for (const q of records) if (q.sql && q.sql.length > longestSql.chars) longestSql = { id, chars: q.sql.length }

    const detail: QuestionDetail = {
      id,
      type,
      subcategory,
      db_id: first.db_id,
      style: first.question_style,
      requested_difficulty: first.requested_difficulty,
      generator_model: generator,
      nlq: first.question,
      evidence: splitEvidence(first.evidence),
      meanings: records.map((q) => ({
        record_id: q.question_id,
        hidden_knowledge: type === 'ambiguous' ? (q.hidden_knowledge ?? null) : null,
        gt_sql: q.sql,
        feedback: type === 'unanswerable' ? (q.hidden_knowledge ?? null) : null,
        difficulty: q.question_difficulty,
      })),
      outcome: rejectedAt !== undefined ? 'rejected' : partial ? 'pending' : 'accepted',
      ...(rejectedAt !== undefined ? { rejected_at_stage: rejectedAt } : {}),
      ...(partial && rejectedAt === undefined ? { validated_through: reached } : {}),
      generation: [
        { step: 'question' as const, model: questionAnswer.get(first.question_id) ?? generator, meaning: null },
        ...records.filter((q) => sqlAnswer.has(q.question_id)).map((q, j) => ({ step: 'sql' as const, model: sqlAnswer.get(q.question_id)!, meaning: records.length > 1 ? j : null })),
      ],
      validation,
      provenance: 'logged',
    }

    const name = `${first.db_id}/${subcategory}.json`
    let file = files.get(name)
    if (!file) files.set(name, (file = { collection: collection.id, db_id: first.db_id, subcategory, source: collection.source, questions: [] }))
    file.questions.push(detail)
    index.push({
      id,
      collection: collection.id,
      db_id: first.db_id,
      subcategory,
      type,
      style: detail.style,
      requested_difficulty: detail.requested_difficulty,
      generator_model: generator,
      nlq: detail.nlq,
      outcome: detail.outcome,
      ...(rejectedAt !== undefined ? { rejected_at_stage: rejectedAt } : {}),
      ...(partial && rejectedAt === undefined ? { validated_through: reached } : {}),
      meanings: records.length,
    })
  }

  // a fixed order, so that two imports of the same run write the same files
  // the writers of the run are in its settings; a package without them names only the writers of its questions
  const generators = declaredWriters ? declaredWriters.map(model) : known.filter((m) => index.some((r) => r.generator_model === m))
  // the council: the validators of its settings; a package without them, the models that voted and wrote
  const council = [...new Set(declaredCouncil ? declaredCouncil.map(model) : known.filter((m) => voters.has(m) || generators.includes(m)))]
  const rank = (r: { style: string; requested_difficulty: string; generator_model: string | null; id: string }) =>
    [d.styles.indexOf(r.style), d.difficulties.indexOf(r.requested_difficulty), generators.indexOf(r.generator_model ?? '')] as const
  const order = <T extends Parameters<typeof rank>[0]>(a: T, b: T) => {
    const [x, y] = [rank(a), rank(b)]
    return x[0] - y[0] || x[1] - y[1] || x[2] - y[2] || a.id.localeCompare(b.id)
  }
  for (const f of files.values()) f.questions.sort(order)
  const subOrder = d.taxonomy.categories.flatMap((c) => c.subcategories.map((s) => s.id))
  index.sort((a, b) => a.db_id.localeCompare(b.db_id) || subOrder.indexOf(a.subcategory) - subOrder.indexOf(b.subcategory) || order(a, b))

  let left = pkg.candidates.length
  const stages = RUN_STAGES.map((stage) => {
    const here = [...removals.values()].filter((r) => r.stage === stage.id)
    const counts: StageRunCounts = {
      checked_records: lookup.get(stage.id)?.checked ?? 0,
      removed_records: here.filter((r) => !r.partner).length,
      partner_records: here.filter((r) => r.partner).length,
      left_records: (left -= here.length),
      removed_questions: removedQuestions.get(stage.id) ?? 0,
    }
    return { ...stage, run_counts: { [collection.id]: counts } }
  })

  return {
    index,
    files: new Map([...files].sort(([a], [b]) => a.localeCompare(b))),
    stages,
    generators,
    council,
    agents: models.added,
    databases: [...new Set(index.map((r) => r.db_id))].sort(),
    longestSql,
  }
}
