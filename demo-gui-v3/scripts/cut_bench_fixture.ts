/*
 * npm run cut:bench -- <results folder> <out folder> <result file name> <question key>... [--max-answer 300]
 * Cuts a small result file, with its council tracking file, out of a real benchmark run, for the tests of the import:
 * only the conversations on the questions with the given keys (the 16 hexadecimal digits of their ids), every
 * interpretation and every category use. question_index, which is the position of a conversation, is rebuilt on the cut.
 * The answers of the models longer than --max-answer characters are shortened, and of run_metadata only the keys the
 * import reads are kept: the tests do not read the rest, and the cut stays small.
 */
import fs from 'node:fs'
import path from 'node:path'
import { questionKey } from './lib/run/raw'

const args = process.argv.slice(2)
const maxAt = args.indexOf('--max-answer')
const maxAnswer = maxAt >= 0 ? Number(args.splice(maxAt, 2)[1]) : 300
const [src, out, name, ...keys] = args
if (!src || !out || !name || !keys.length) {
  console.error('usage: npm run cut:bench -- <results folder> <out folder> <result file name> <question key>... [--max-answer 300]')
  process.exit(2)
}

const TRACKING = '_council_tracking.json'
const KEPT_METADATA = ['db_name', 'max_steps', 'council_models', 'question_file_sha256', 'category_uses', 'recusal', 'oracle_knowledge']
const read = (file: string) => JSON.parse(fs.readFileSync(path.join(path.resolve(src), file), 'utf8'))
const result = read(name)
const tracking = read(name.replace(/\.json$/, TRACKING))

const wanted = new Set(keys)
const position = new Map<number, number>()
const conversations = (result.conversations as { question: { question_id: string } }[]).filter((c, i) => {
  if (!wanted.has(questionKey(c.question.question_id))) return false
  position.set(i, position.size)
  return true
})
const missing = keys.filter((k) => !conversations.some((c) => questionKey(c.question.question_id) === k))
if (missing.length) throw new Error(`not in ${name}: ${missing.join(', ')}`)
const renumber = <T extends { question_index: number }>(list: T[]) => list.filter((x) => position.has(x.question_index)).map((x) => ({ ...x, question_index: position.get(x.question_index)! }))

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

const write = (file: string, data: unknown) => {
  const p = path.join(path.resolve(out), 'results', file)
  fs.mkdirSync(path.dirname(p), { recursive: true })
  fs.writeFileSync(p, JSON.stringify(data, null, 1) + '\n', 'utf8')
  return fs.statSync(p).size
}
const run_metadata = Object.fromEntries(KEPT_METADATA.filter((k) => k in result.run_metadata).map((k) => [k, result.run_metadata[k]]))
let bytes = write(name, shorten({ ...result, conversations, run_metadata }))
bytes += write(name.replace(/\.json$/, TRACKING), shorten({ relevancy_votes: renumber(tracking.relevancy_votes), feedback_votes: renumber(tracking.feedback_votes) }))
fs.writeFileSync(
  path.join(path.resolve(out), 'README.txt'),
  `A cut of a real benchmark run, made with "npm run cut:bench" for the tests of the import.\nIt holds the ${conversations.length} conversations of ${name} on ${keys.length} questions (${keys.join(', ')}). ${shortened} model answers longer than ${maxAnswer} characters are shortened.\nquestion_index is rebuilt on the cut, and of run_metadata only these keys are kept: ${KEPT_METADATA.join(', ')}.\n`,
  'utf8',
)
console.log(`${conversations.length} conversations, ${Math.round(bytes / 1024)} KB in ${path.resolve(out)}`)
