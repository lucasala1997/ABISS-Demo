import fs from 'node:fs'
import path from 'node:path'
import type { DialogueRun, DialoguesFile, QuestionDialogues } from '../../../src/data/detailSchema'
import type { BenchmarkedEntry, QuestionIndexRow, RelevancyIdT, Turn } from '../../../src/data/schema'
import { splitEvidence } from '../convert'
import type { DemoJson } from './generation'
import { modelName, runModels, slug, subcategoryId } from './names'
import { meaningIndex, questionKey, type RunCategory, type RunRecord } from './raw'

/*
 * The result file of a tested system and its council tracking file, as the format description of the run code gives
 * them (final benchmark), turned into the dialogue files of the demo. One conversation = one question record (one
 * interpretation), one category use. What the run derives from other fields is derived again here and compared: the
 * label of a turn from its votes, the EX outcome from its reason, the verdict on a feedback from its graders.
 */

interface InteractionRaw {
  system_response: {
    system_question: string | null
    system_sql: string | null
    system_feedback: string | null
    check_results?: { one_action?: { passed: boolean; problems: string[] } } | null
  }
  user_response: string | null
  relevance: string | null
}

interface ConversationRaw {
  question: RunRecord
  category_use: string
  interactions: InteractionRaw[]
  predicted_category: RunCategory | null
  solved: boolean | null
  explained: boolean | null
  matches_other_meaning?: boolean | null
  ex_status: string | null
}

export interface ResultsRaw {
  agent_name: string
  dataset_name: string
  conversations: ConversationRaw[]
  run_metadata: { oracle_knowledge?: boolean; council_models?: string[] }
}

const EX_STATUS = ['match', 'mismatch', 'error', 'timeout', 'no_result'] as const
type ExStatus = (typeof EX_STATUS)[number]

/** The label the votes of a turn give: the most frequent one, and Irrelevant when the top count is shared. */
function votedLabel(labels: string[]): string {
  const counts = new Map<string, number>()
  for (const l of labels) counts.set(l, (counts.get(l) ?? 0) + 1)
  const top = Math.max(...counts.values())
  const winners = [...counts].filter(([, n]) => n === top)
  return winners.length === 1 ? winners[0][0] : 'Irrelevant'
}

interface RelevancyVotesRaw {
  question_index: number
  interaction_step: number
  per_model_labels: [string, string][]
  winning_label: string
  fixed_refusal: boolean
  label_records: { model_name: string; is_tested_system: boolean | null }[]
  resolved_fragments: string[]
  technical_without_node: boolean
  answer_order: string[]
  answer_records: { model_name: string; answer: string; violations: string[]; clean: boolean }[]
  all_answers_leaked: boolean
  answer_model: string | null
}

interface FeedbackVotesRaw {
  question_index: number
  aggregate_result: boolean
  votes: { vote: boolean | null }[]
}

export interface BenchTrackingRaw {
  relevancy_votes: RelevancyVotesRaw[]
  feedback_votes: FeedbackVotesRaw[]
}

export interface ResultFile {
  name: string
  result: ResultsRaw
  tracking: BenchTrackingRaw
}

export interface DialogueImport {
  kind: 'benchmark' | 'legacy'
  /** "<db_id>/<subcategory>.json" → the dialogues on the questions of that database and subcategory */
  files: Map<string, DialoguesFile>
  /** question id → which systems and modes have a dialogue, with the outcome of each interpretation */
  benchmarked: Map<string, BenchmarkedEntry[]>
  /** systems the demo did not know yet, and the members of a council other than the paper's (in_council false) */
  agents: { id: string; name: string; in_council?: false }[]
  /** the questions of an earlier run, which are not in the index of the collection */
  legacyRows: QuestionIndexRow[]
  /** result files left out, each with its reason */
  skipped: string[]
}

const TRACKING = '_council_tracking.json'
const MODES: Record<string, string> = { ground_truth: 'ground_truth', predicted: 'predicted', no_category: 'taxonomy_only', no_taxonomy: 'taxonomy_free' }
const LABELS: Record<string, RelevancyIdT> = { Relevant: 'relevant', Technical: 'technical', Irrelevant: 'irrelevant' }

/** The result files of a folder, each with the tracking file next to it. */
export function readResults(dir: string): ResultFile[] {
  const names = fs.readdirSync(dir).filter((f) => f.endsWith('.json') && !f.endsWith(TRACKING)).sort()
  return names.map((name) => {
    const tracking = path.join(dir, name.replace(/\.json$/, TRACKING))
    if (!fs.existsSync(tracking)) throw new Error(`${name}: its tracking file ${path.basename(tracking)} is missing`)
    return { name, result: JSON.parse(fs.readFileSync(path.join(dir, name), 'utf8')), tracking: JSON.parse(fs.readFileSync(tracking, 'utf8')) }
  })
}

export function buildBenchmark(resultFiles: ResultFile[], d: DemoJson, collection: { id: string; source: string }): DialogueImport {
  const rows = new Map((d.question_index ?? []).filter((r) => r.collection === collection.id && r.run !== 'legacy').map((r) => [r.id, r]))
  // the models of the simulated user: a member of another council the demo does not know yet becomes an agent
  const models = runModels(d)
  const agents: DialogueImport['agents'] = []
  const files = new Map<string, DialoguesFile>()
  const byQuestion = new Map<string, QuestionDialogues>()
  const benchmarked = new Map<string, BenchmarkedEntry[]>()
  const skipped: string[] = []
  let elsewhere = 0

  const systemId = (name: string): string => {
    try {
      const all = [...d.models.agents, ...models.added]
      const full = modelName(name, all.map((a) => a.name))
      return all.find((a) => a.name === full)!.id
    } catch {
      const id = slug(name)
      if (!agents.some((a) => a.id === id)) agents.push({ id, name })
      return id
    }
  }

  for (const { name, result, tracking } of resultFiles) {
    const stop = (message: string): never => {
      throw new Error(`${name}: ${message}`)
    }
    if (result.run_metadata.oracle_knowledge) {
      skipped.push(`${name}: oracle-knowledge condition`)
      continue
    }
    // by its size only: a council of three other models (the lighter council of the booth) is kept, its models are named below
    if (result.run_metadata.council_models && result.run_metadata.council_models.length !== d.models.council.length) {
      skipped.push(`${name}: council of ${result.run_metadata.council_models.length}, the demo shows the council of ${d.models.council.length}`)
      continue
    }
    // a results folder can hold the files of more datasets: those on the questions of another collection are left out
    if (!result.conversations.some((c) => rows.has(questionKey(c.question.question_id)))) {
      skipped.push(`${name}: none of its questions is in the collection "${collection.id}" (dataset "${result.dataset_name}")`)
      elsewhere++
      continue
    }
    if (tracking.relevancy_votes.some((r) => r.technical_without_node === undefined) || result.conversations.some((c) => c.ex_status === undefined))
      stop('a record has no technical_without_node or no ex_status: the files are in the format of an earlier version of the run code')
    for (const m of result.run_metadata.council_models ?? []) models.name(m)
    const system = systemId(result.agent_name)
    const userTurns = new Map(tracking.relevancy_votes.map((r) => [`${r.question_index}:${r.interaction_step}`, r]))
    for (const f of tracking.feedback_votes) {
      const c = result.conversations[f.question_index] ?? stop(`a feedback is graded for conversation ${f.question_index}, which the result file does not have`)
      const yes = f.votes.filter((v) => v.vote === true).length
      const no = f.votes.filter((v) => v.vote === false).length
      if (c.explained !== yes > no) stop(`conversation ${f.question_index} (${c.question.question_id}): explained is ${c.explained}, but its graders voted ${yes} yes and ${no} no`)
    }

    result.conversations.forEach((c, ci) => {
      const recordId = c.question.question_id
      const id = questionKey(recordId)
      const meaning = meaningIndex(recordId)
      const row = rows.get(id) ?? stop(`conversation ${ci}: question ${recordId} is not in the index of the collection "${collection.id}"`)
      const mode = MODES[c.category_use] ?? stop(`conversation ${ci} (${recordId}): unknown category use "${c.category_use}"`)
      if (c.ex_status !== null && !EX_STATUS.includes(c.ex_status as ExStatus)) stop(`conversation ${ci} (${recordId}): unknown ex_status "${c.ex_status}"`)
      if ((c.solved === true) !== (c.ex_status === 'match')) stop(`conversation ${ci} (${recordId}): solved is ${c.solved}, but ex_status is ${c.ex_status}`)

      const turns: Turn[] = []
      c.interactions.forEach((it, step) => {
        const s = it.system_response
        if (s.system_question !== null) turns.push({ role: 'agent', action: 'clarification', text: s.system_question })
        else if (s.system_sql !== null) turns.push({ role: 'agent', action: 'sql', sql: s.system_sql })
        else if (s.system_feedback !== null) turns.push({ role: 'agent', action: 'feedback', text: s.system_feedback })
        else turns.push({ role: 'agent', action: 'failed', text: (s.check_results?.one_action?.problems ?? []).join('; ') })
        if (it.user_response === null) return
        const t = userTurns.get(`${ci}:${step}`) ?? stop(`conversation ${ci} (${recordId}), turn ${step}: no record of the simulated user in the tracking file`)
        const at = `conversation ${ci} (${recordId}), turn ${step}`
        const relevancy = LABELS[it.relevance ?? ''] ?? stop(`${at}: unknown label "${it.relevance}"`)
        if (it.relevance !== t.winning_label) stop(`${at}: the conversation says ${it.relevance}, the tracking file ${t.winning_label}`)
        const voted = votedLabel(t.per_model_labels.map(([, label]) => label))
        if (t.technical_without_node) {
          if (voted !== 'Technical' || t.winning_label !== 'Irrelevant') stop(`${at}: technical_without_node on a turn whose votes give ${voted} and whose label is ${t.winning_label}`)
        } else if (voted !== t.winning_label) stop(`${at}: the votes give ${voted}, the run recorded ${t.winning_label}`)
        const tested = new Set(t.label_records.filter((l) => l.is_tested_system === true).map((l) => l.model_name))
        const asked = t.answer_order.length > 0 || t.answer_records.length > 0
        turns.push({
          role: 'simulated_user',
          relevancy,
          votes: t.per_model_labels.map(([m, label]) => ({ model: models.name(m), label: LABELS[label] ?? stop(`${at}: unknown label "${label}"`), ...(tested.has(m) ? { tested_system: true } : {}) })),
          text: it.user_response,
          ...(t.fixed_refusal ? { fixed_refusal: true } : {}),
          ...(t.resolved_fragments.length ? { resolved_fragments: t.resolved_fragments } : {}),
          ...(t.technical_without_node ? { technical_without_node: true } : {}),
          ...(asked
            ? {
                choice: {
                  order: t.answer_order.map((m) => models.name(m)),
                  answer_model: t.answer_model === null ? null : models.name(t.answer_model),
                  all_leaked: t.all_answers_leaked,
                  answers: t.answer_records.map((a) => ({ model: models.name(a.model_name), text: a.answer, clean: a.clean, violations: a.violations })),
                },
              }
            : {}),
        })
      })

      let q = byQuestion.get(id)
      if (!q) {
        q = { question_id: id, question: { nlq: c.question.question, type: row.type, evidence: splitEvidence(c.question.evidence), meanings: Array.from({ length: row.meanings }, () => ({ hidden_knowledge: null, gt_sql: null, feedback: null })) }, runs: [] }
        byQuestion.set(id, q)
        const fileName = `${row.db_id}/${row.subcategory}.json`
        let file = files.get(fileName)
        if (!file) files.set(fileName, (file = { collection: collection.id, db_id: row.db_id, subcategory: row.subcategory, source: collection.source, dialogues: [] }))
        file.dialogues.push(q)
      }
      if (meaning >= q.question.meanings.length) stop(`conversation ${ci}: ${recordId} is interpretation ${meaning + 1} of a question the index gives ${row.meanings}`)
      q.question.meanings[meaning] = {
        hidden_knowledge: row.type === 'ambiguous' ? (c.question.hidden_knowledge ?? null) : null,
        gt_sql: c.question.sql,
        feedback: row.type === 'unanswerable' ? (c.question.hidden_knowledge ?? null) : null,
      }
      const run: DialogueRun = {
        system,
        mode,
        meaning,
        turns,
        predicted_subcategory: c.predicted_category ? subcategoryId(c.predicted_category, d.taxonomy) : null,
        correct: c.solved,
        explained: c.explained,
        ...(c.matches_other_meaning !== undefined && c.matches_other_meaning !== null ? { matches_other_meaning: c.matches_other_meaning } : {}),
        ...(c.ex_status !== null ? { ex_status: c.ex_status as ExStatus } : {}),
        provenance: 'logged',
      }
      q.runs.push(run)

      const entries = benchmarked.get(id) ?? []
      benchmarked.set(id, entries)
      let entry = entries.find((e) => e.system === system)
      if (!entry) entries.push((entry = { system, results: {} }))
      const outcomes = (entry.results[mode] ??= Array.from({ length: row.meanings }, () => null))
      outcomes[meaning] = row.type === 'unanswerable' ? c.explained : c.solved
    })
  }

  if (resultFiles.length && elsewhere === resultFiles.length) throw new Error(`no result file is about the questions of the collection "${collection.id}":\n  ${skipped.join('\n  ')}`)
  return { kind: 'benchmark', files: new Map([...files].sort(([a], [b]) => a.localeCompare(b))), benchmarked, agents: [...models.added, ...agents.filter((a) => !models.added.some((m) => m.id === a.id))], legacyRows: [], skipped }
}
