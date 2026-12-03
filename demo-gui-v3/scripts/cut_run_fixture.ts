/*
 * npm run cut:fixture -- <run package> <out folder> <question key>... [--max-answer 300]
 * Cuts a small package with the same shape out of a real generation run, for the tests of the import: only the
 * questions with the given keys (the 16 hexadecimal digits of their ids), with both interpretations of a pair.
 * The lists indexed by position (validities, question_index) are rebuilt on the cut. The answers of the models longer
 * than --max-answer characters are shortened: the tests do not read them, and the cut stays small.
 */
import fs from 'node:fs'
import path from 'node:path'
import { stageNumber } from './lib/run/names'
import { recordRemovals } from './lib/run/outcomes'
import { loadRunPackage, questionKey, type StageResultRaw } from './lib/run/raw'

const args = process.argv.slice(2)
const maxAt = args.indexOf('--max-answer')
const maxAnswer = maxAt >= 0 ? Number(args.splice(maxAt, 2)[1]) : 300
const [src, out, ...keys] = args
if (!src || !out || !keys.length) {
  console.error('usage: npm run cut:fixture -- <run package> <out folder> <question key>... [--max-answer 300]')
  process.exit(2)
}

const pkg = loadRunPackage(path.resolve(src))
const wanted = new Set(keys)
const inCut = (id: string | null) => id !== null && wanted.has(questionKey(id))
const candidates = pkg.candidates.filter((q) => inCut(q.question_id))
const missing = keys.filter((k) => !candidates.some((q) => questionKey(q.question_id) === k))
if (missing.length) throw new Error(`not in the package: ${missing.join(', ')}`)
const removals = recordRemovals(pkg.tracking)

const stages: StageResultRaw[] = []
for (const s of pkg.tracking.stages) {
  const n = stageNumber(s.stage_name)
  const question_votes = s.question_votes.filter((q) => inCut(q.question_id)).map((q, i) => ({ ...q, question_index: i }))
  const indexOf = new Map(question_votes.map((q) => [q.question_id, q.question_index]))
  const renumber = <T extends { question_id: string | null }>(list: T[]) => list.filter((x) => inCut(x.question_id)).map((x) => ({ ...x, question_index: indexOf.get(x.question_id) ?? 0 }))
  let validities: boolean[]
  if (s.question_votes.length) validities = question_votes.map((q) => q.aggregate_result)
  else {
    // a stage without votes checked every question still in the run (stage 2: only those with a reference SQL)
    const checked = candidates.filter((q) => (removals.get(q.question_id)?.stage ?? 99) >= n && (n !== 2 || q.sql !== null))
    validities = checked.map((q) => {
      const r = removals.get(q.question_id)
      return !(r && r.stage === n && !r.partner)
    })
  }
  if (!validities.length) continue
  stages.push({
    stage_name: s.stage_name,
    validities,
    question_votes,
    events: s.events.filter((e) => inCut(e.question_id)),
    attempt_judgments: renumber(s.attempt_judgments),
    challenger_attempts: renumber(s.challenger_attempts),
  })
}
const tracking = {
  stages,
  generation_answers: pkg.tracking.generation_answers.filter((g) => g.question_ids.some(inCut)),
  run_manifest: pkg.tracking.run_manifest,
}

let shortened = 0
const shorten = (x: unknown): unknown => {
  if (Array.isArray(x)) return x.map(shorten)
  if (x === null || typeof x !== 'object') return x
  return Object.fromEntries(
    Object.entries(x).map(([k, v]) => {
      if (k === 'free_answer' && typeof v === 'string' && v.length > maxAnswer) {
        shortened++
        return [k, `${v.slice(0, maxAnswer)}…`]
      }
      return [k, shorten(v)]
    }),
  )
}

const write = (rel: string, data: unknown, indent: number) => {
  const p = path.join(path.resolve(out), rel)
  fs.mkdirSync(path.dirname(p), { recursive: true })
  fs.writeFileSync(p, JSON.stringify(data, null, indent) + '\n', 'utf8')
  return fs.statSync(p).size
}
const initial = JSON.parse(fs.readFileSync(path.join(pkg.dir, 'intermediate', 'intermediate_initial.json'), 'utf8'))
let bytes = write('intermediate/intermediate_initial.json', { ...initial, questions: candidates }, 4)
bytes += write('questions/cut.json', pkg.kept.filter((q) => inCut(q.question_id)), 4)
bytes += write('questions/cut_council_tracking.json', shorten(tracking), 2)
fs.writeFileSync(
  path.join(path.resolve(out), 'README.txt'),
  `A cut of a real generation run, made with "npm run cut:fixture" for the tests of the import.\nIt holds ${candidates.length} records of ${keys.length} questions. ${shortened} model answers longer than ${maxAnswer} characters are shortened.\nThe lists indexed by position (validities, question_index) are rebuilt on the cut.\n`,
)
console.log(`${candidates.length} records of ${keys.length} questions, ${stages.length} stages, ${(bytes / 1024).toFixed(0)} KB in ${path.resolve(out)}`)
