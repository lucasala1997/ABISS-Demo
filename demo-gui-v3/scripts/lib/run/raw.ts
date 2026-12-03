import fs from 'node:fs'
import path from 'node:path'

/*
 * The files of a generation run, as the format description of the run code gives them (question file, tracking file,
 * initial checkpoint). Only the fields the import reads are typed.
 */

export interface RunCategory {
  name: string
  subname: string | null
  answerable: boolean
  solvable: boolean
}

export interface RunRecord {
  db_id: string
  question: string
  evidence: string | null
  sql: string | null
  category: RunCategory
  question_style: string
  question_difficulty: string
  requested_difficulty: string | null
  generator_model: string | null
  question_id: string
  /** ambiguous: the clarification of this interpretation; unanswerable: the expected feedback */
  hidden_knowledge?: string
  is_solvable?: boolean
  ambiguity_group_id?: string | null
}

export interface AnswerTry {
  retry_index: number
  status: string
  copy: unknown
  free_answer: string | null
}

export interface ModelVoteRaw {
  model_name: string
  vote: boolean | number | null
  competitor: string | null
  tries: AnswerTry[]
  wrote_question: boolean | null
}

export interface QuestionVotesRaw {
  question_index: number
  question_text: string
  votes: ModelVoteRaw[]
  aggregate_result: boolean
  question_id: string | null
}

export interface StageEventRaw {
  event: string
  db_id: string
  question_text: string
  question_id: string | null
  ambiguity_group_id: string | null
  detail: string | null
}

export interface AttemptJudgmentRaw {
  question_index: number
  question_id: string | null
  question_text: string
  attempt_model: string
  attempt_sql: string
  judge_votes: ModelVoteRaw[]
  accepted: boolean
}

export interface ChallengerAttemptRaw {
  question_index: number
  question_id: string | null
  model_name: string
  sql: string | null
  problem: string | null
  row_count: number | null
  tries: AnswerTry[]
}

export interface StageResultRaw {
  stage_name: string
  validities: boolean[]
  question_votes: QuestionVotesRaw[]
  events: StageEventRaw[]
  attempt_judgments: AttemptJudgmentRaw[]
  challenger_attempts: ChallengerAttemptRaw[]
}

export interface GenerationAnswerRaw {
  model_name: string
  step: 'question' | 'sql'
  question_ids: string[]
  tries: AnswerTry[]
}

export interface Tracking {
  stages: StageResultRaw[]
  generation_answers: GenerationAnswerRaw[]
  run_manifest: { settings: Record<string, unknown> } | null
}

export interface RunPackage {
  dir: string
  /** every question written, before the checks */
  candidates: RunRecord[]
  /** the questions that passed every stage */
  kept: RunRecord[]
  tracking: Tracking
}

const TRACKING = '_council_tracking.json'
const read = (p: string) => JSON.parse(fs.readFileSync(p, 'utf8'))

/** The 16 hexadecimal digits that the records of one question share: q_<key>_<j>. */
export function questionKey(recordId: string): string {
  const m = recordId.match(/^q_([0-9a-f]{16})_(\d+)$/)
  if (!m) throw new Error(`"${recordId}" is not a question id of the run (expected q_<16 hex digits>_<n>)`)
  return m[1]
}

export const meaningIndex = (recordId: string) => Number(recordId.slice(recordId.lastIndexOf('_') + 1))

export function loadRunPackage(dir: string): RunPackage {
  const questionsDir = path.join(dir, 'questions')
  const files = fs.readdirSync(questionsDir).filter((f) => f.endsWith('.json'))
  const tracking = files.filter((f) => f.endsWith(TRACKING))
  const questions = files.filter((f) => !f.endsWith(TRACKING))
  if (tracking.length !== 1 || questions.length !== 1)
    throw new Error(`${questionsDir}: expected one question file and one tracking file, found ${questions.length} and ${tracking.length}`)
  const initial = path.join(dir, 'intermediate', 'intermediate_initial.json')
  if (!fs.existsSync(initial)) throw new Error(`${initial} is missing: it holds the questions removed by the stages`)
  return {
    dir,
    candidates: read(initial).questions,
    kept: read(path.join(questionsDir, questions[0])),
    tracking: read(path.join(questionsDir, tracking[0])),
  }
}
