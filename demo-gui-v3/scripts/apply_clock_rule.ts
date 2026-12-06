/*
 * npm run apply:clock-rule -- [--data <demo json>] [--write]
 *
 * Applies ABISS's clock rule of stage 2 to the stored BIRD and Spider runs (see scripts/lib/run/clock.ts): the 12
 * ambiguous candidates below have a reference SQL that reads the current date or time, which stage 2 of ABISS now removes
 * (validators/sql_executability.py, db_datasets/sql_clock.py). The runs were made before the rule, so the traces show
 * them accepted; the benchmark released with the paper leaves them out (BIRD 2,098 questions / 2,871 interpretations,
 * Spider 2,203 / 2,984, 4,301 / 5,855 in all). This script makes each a removal at stage 2, as a trace of the importer
 * shows one, updates the index of the demo JSON and recomputes the counts of the steps of the two collections from the
 * traces. Run it again after a new import of the BIRD or Spider run; on data that already has the rule it changes nothing.
 * Dry run by default: --write saves, only if every file validates.
 *
 * The list comes from ABISS's own check: reads_the_clock (abiss/db_datasets/sql_clock.py, sqlglot 30.25.0) over the
 * reference SQL of every accepted candidate of the stored runs finds these 12 and no other. The interpretations listed
 * are those whose reference reads the clock, with the call that reads it.
 */
import fs from 'node:fs'
import path from 'node:path'
import { parseQuestionsFile } from '../src/data/detailSchema'
import { parseDemoData } from '../src/data/schema'
import { DEFAULT_DATA, readJson, writeJson } from './lib/cli'
import { isClockRemoval, looksLikeClock, markRejected, rejectAtStage2, stageCounts, type TraceQuestion } from './lib/run/clock'

const CLOCK_CANDIDATES: Record<string, { collection: 'BIRD' | 'Spider'; db: string; clock: number[]; call: string }> = {
  d9573675c78c4d0e: { collection: 'BIRD', db: 'student_club', clock: [0], call: "datetime('now')" },
  '402332840dcd59fb': { collection: 'BIRD', db: 'student_club', clock: [1], call: "datetime('now')" },
  '979e53ff1865ae2a': { collection: 'Spider', db: 'hr_1', clock: [0], call: "julianday('now')" },
  dfd4c75c4ff71d30: { collection: 'Spider', db: 'hr_1', clock: [1], call: "julianday('now')" },
  '85044f6f7e867d0a': { collection: 'Spider', db: 'hr_1', clock: [0], call: "date('now', '-10 years')" },
  e328ea7ce68b057a: { collection: 'Spider', db: 'hr_1', clock: [0, 1], call: "date('now', '-5 years')" },
  '86f94189cd64fd1f': { collection: 'Spider', db: 'department_store', clock: [1], call: 'CURRENT_DATE' },
  '5e3fbc977e8b170f': { collection: 'Spider', db: 'department_store', clock: [0], call: "julianday('now')" },
  a42eb44837f2fa23: { collection: 'Spider', db: 'customer_complaints', clock: [0, 1], call: "julianday('now')" },
  '0d777671f0a093ab': { collection: 'Spider', db: 'customer_complaints', clock: [0], call: "julianday('now')" },
  '234cf9e8e78c08f4': { collection: 'Spider', db: 'customer_complaints', clock: [0], call: "datetime('now')" },
  '03f34217b44cfc63': { collection: 'Spider', db: 'company_office', clock: [1], call: "strftime('%Y', 'now')" },
}
const COLLECTIONS = ['BIRD', 'Spider'] as const

interface IndexRow { id: string; collection: string; db_id: string; subcategory: string; outcome: string; benchmarked?: unknown }
interface QuestionsFile { questions: TraceQuestion[] }

const write = process.argv.includes('--write')
const at = process.argv.indexOf('--data')
const dataPath = path.resolve(at >= 0 ? process.argv[at + 1] : DEFAULT_DATA)
const dataDir = path.dirname(dataPath)
const data = readJson(dataPath)
const index: IndexRow[] = data.question_index
const stageIds: number[] = data.validation_stages.map((s: { id: number }) => s.id)
const fail = (message: string): never => {
  console.error(message)
  process.exit(1)
}

// the trace files of the two collections, all read: the counts of the steps come from every candidate
const files = new Map<string, QuestionsFile>()
for (const collection of COLLECTIONS) {
  const root = path.join(dataDir, 'questions', collection)
  for (const db of fs.readdirSync(root).sort())
    for (const name of fs.readdirSync(path.join(root, db)).sort())
      if (name.endsWith('.json')) files.set(path.join(collection, db, name), readJson(path.join(root, db, name)))
}
const traces = (collection: string) => [...files].filter(([k]) => k.startsWith(collection + path.sep)).flatMap(([, f]) => f.questions)

// before: the counts of the traces are those of the demo JSON, so recomputing them changes nothing else
for (const collection of COLLECTIONS) {
  const counts = stageCounts(traces(collection), stageIds)
  for (const s of data.validation_stages)
    if (JSON.stringify(counts.get(s.id)) !== JSON.stringify(s.run_counts?.[collection]))
      fail(`${collection}, step ${s.id}: the traces give ${JSON.stringify(counts.get(s.id))}, the demo JSON ${JSON.stringify(s.run_counts?.[collection])}`)
}

const changed = new Set<string>()
let applied = 0
for (const [id, c] of Object.entries(CLOCK_CANDIDATES)) {
  const rows = index.filter((r) => r.id === id)
  if (rows.length !== 1 || rows[0].collection !== c.collection || rows[0].db_id !== c.db) fail(`${id}: not once in the index of ${c.collection} › ${c.db}`)
  const row = rows[0]
  const key = path.join(c.collection, c.db, `${row.subcategory}.json`)
  const file = files.get(key) ?? fail(`${id}: no trace file ${key}`)
  const pos = file.questions.findIndex((q) => q.id === id)
  if (pos < 0) fail(`${id}: not in ${key}`)
  const q = file.questions[pos]
  // the loose check agrees with ABISS's: these interpretations read the clock, the others do not
  q.meanings.forEach((m, i) => {
    if (looksLikeClock(m.gt_sql) !== c.clock.includes(i)) fail(`${id}: interpretation ${i} ${c.clock.includes(i) ? 'does not read' : 'reads'} the clock: ${m.gt_sql}`)
  })
  const dialogues = path.join(dataDir, 'dialogues', key)
  if (row.benchmarked || (fs.existsSync(dialogues) && fs.readFileSync(dialogues, 'utf8').includes(`"${id}"`)))
    fail(`${id}: it has dialogues in the benchmark; removing it would change the stored benchmark`)
  if (isClockRemoval(q) && row.outcome === 'rejected') continue
  file.questions[pos] = rejectAtStage2(q, c.clock)
  index[index.indexOf(row)] = markRejected(row)
  changed.add(key)
  applied++
  console.log(`${c.collection} › ${c.db} › ${row.subcategory}: ${id} removed at stage 2 (interpretation ${c.clock.join(' and ')}: ${c.call})`)
}

// any other accepted candidate of the stored runs whose reference looks like it reads the clock: stop, the list is old
for (const collection of COLLECTIONS)
  for (const q of traces(collection))
    if (q.outcome === 'accepted' && q.meanings.some((m) => looksLikeClock(m.gt_sql)))
      fail(`${q.id} (${collection}): accepted, and its reference looks like it reads the clock; check it with ABISS's reads_the_clock and add it`)

for (const collection of COLLECTIONS) {
  const counts = stageCounts(traces(collection), stageIds)
  data.validation_stages = data.validation_stages.map((s: { id: number; run_counts?: Record<string, unknown> }) => ({
    ...s,
    run_counts: { ...s.run_counts, [collection]: counts.get(s.id) },
  }))
  const rows = index.filter((r) => r.collection === collection)
  const accepted = rows.filter((r) => r.outcome === 'accepted')
  const records = traces(collection).filter((q) => q.outcome === 'accepted').reduce((n, q) => n + q.meanings.length, 0)
  console.log(`${collection}: ${accepted.length} accepted questions of ${rows.length}, ${records} interpretations (left after step 10: ${counts.get(10)?.left_records})`)
}

const parsed = parseDemoData(data)
if (!parsed.ok) fail(`the demo JSON would not validate: ${JSON.stringify(parsed.issues.slice(0, 5))}`)
for (const key of changed) {
  const r = parseQuestionsFile(files.get(key))
  if (!r.ok) fail(`questions/${key} would not validate: ${r.issues[0].path}: ${r.issues[0].message}`)
}
if (!applied) console.log('the stored runs already have the clock rule: nothing to change')
else if (!write) console.log(`\n${applied} candidates, ${changed.size} trace files (dry run: add --write to save)`)
else {
  for (const key of changed) {
    const p = path.join(dataDir, 'questions', key)
    const tmp = `${p}.${process.pid}.tmp`
    fs.writeFileSync(tmp, JSON.stringify(files.get(key)) + '\n', 'utf8')
    fs.renameSync(tmp, p)
  }
  writeJson(dataPath, data)
  console.log(`\nwritten: ${applied} candidates, ${changed.size} trace files and ${dataPath}`)
}
