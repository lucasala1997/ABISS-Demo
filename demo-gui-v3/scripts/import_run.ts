/*
 * npm run import:run -- [--generation <run package>] [--databases <root of the SQLite databases>] [--benchmark <results folder>]
 *                       --collection <id> --source "<text>" [--upload] [--collection-name <name>] [--database-name <name>]
 *                       [--default-generate <id>] [--default-benchmark <id>] [--default-modes <id>]
 *                       [--data <demo json>] [--write]
 *
 * Imports a run of the pipeline into the demo: the index of its questions and the steps of the run go into the demo JSON,
 * the trace of every candidate into data/questions/<collection>/<db>/<subcategory>.json, the dialogues of the benchmark
 * into data/dialogues/<collection>/<db>/<subcategory>.json. Every input is optional: only the parts asked for change.
 * The import recomputes the outcome of every question and the decision of every council stage, and stops when they
 * differ from those of the run. Dry run by default: --write saves, only if every file validates.
 * --upload: the collection was uploaded at the booth (a .zip of several databases, named by the visitor): its questions
 * replace only those of the databases of the run, as for Uploaded, and it is listed with status upload.
 * --collection-name: the name shown for the collection (the visitor's "DataHealth_DBs"; --collection is its id).
 * --database-name: the name shown for the one database of the run (a single upload as typed; its id is the lowercase).
 * --partial: --generation is a run still at work, read from its checkpoints (intermediate/): its candidates still in are
 *   "pending", with the stages that the run has not ended yet (an upload whose candidates show while they are validated).
 */
import path from 'node:path'
import { parseDialoguesFile, parseQuestionsFile } from '../src/data/detailSchema'
import { parseDemoData } from '../src/data/schema'
import { DEFAULT_DATA, readJson, writeJson } from './lib/cli'
import { applyDatabases, applyDialogues, applyGeneration, isUpload, setDefaults, setDisplayNames, writeDetailFiles } from './lib/run/apply'
import { buildBenchmark, readResults, type DialogueImport } from './lib/run/benchmark'
import { legacyDialogues } from './lib/run/legacy'
import { descriptionsSha256, fileSha256, readDatabase } from './lib/run/databases'
import { buildGeneration, type DemoJson, type GenerationImport } from './lib/run/generation'
import { internalNames } from './lib/run/names'
import { loadPartialRunPackage, loadRunPackage, type RunPackage } from './lib/run/raw'
import type { Table } from '../src/data/schema'

const FLAGS = new Set(['write', 'upload', 'partial'])
const opt: Record<string, string | true> = {}
const argv = process.argv.slice(2)
for (let i = 0; i < argv.length; i++) {
  const a = argv[i]
  if (!a.startsWith('--')) throw new Error(`unexpected argument "${a}"`)
  const key = a.slice(2)
  if (FLAGS.has(key)) opt[key] = true
  else if (argv[i + 1] === undefined || argv[i + 1].startsWith('--')) throw new Error(`--${key} needs a value`)
  else opt[key] = argv[++i]
}
const str = (k: string) => (typeof opt[k] === 'string' ? (opt[k] as string) : undefined)
const need = (k: string, why: string) => {
  const v = str(k)
  if (!v) throw new Error(`--${k} is required ${why}`)
  return v
}

const dataPath = path.resolve(str('data') ?? DEFAULT_DATA)
const dataDir = path.dirname(dataPath)
let data: DemoJson = readJson(dataPath)
const say = (line = '') => console.log(line)

let generation: GenerationImport | undefined
let pkg: RunPackage | undefined
let collectionId: string | undefined

if (str('generation')) {
  const dir = path.resolve(str('generation')!)
  collectionId = need('collection', 'with --generation')
  const source = need('source', 'with --generation: the text that says where the questions come from')
  const bad = internalNames(source)
  if (bad.length) throw new Error(`--source holds a working name of the group (${bad.join(', ')}): write a neutral text`)
  if (dataPath === DEFAULT_DATA && /smoke/i.test(dir)) throw new Error(`${dir} is a test of the pipeline: it is not data of the demo. Use --data with a copy of the JSON.`)
  say(`reading ${dir} …`)
  const collection = { id: collectionId, source, upload: opt.upload === true }
  if (opt.partial === true) {
    const partial = loadPartialRunPackage(dir)
    pkg = partial
    generation = buildGeneration(pkg, data, collection, partial.reached)
    say(`a run at work: its last step ended is ${partial.reached < 0 ? 'none (candidates written)' : partial.reached}`)
  } else {
    pkg = loadRunPackage(dir)
    generation = buildGeneration(pkg, data, collection)
  }
  if (collection.upload || isUpload(collectionId)) {
    // every database of the run, also one for which nothing was written (0 written, 0 accepted): those of its settings
    const runDbs = (pkg.tracking.run_manifest?.settings as { db_ids?: unknown } | undefined)?.db_ids
    const listed = Array.isArray(runDbs) ? runDbs.filter((x): x is string => typeof x === 'string') : []
    generation = { ...generation, databases: [...new Set([...generation.databases, ...listed])].sort() }
  }
  data = applyGeneration(data, generation, collection)

  const rows = generation.index
  const perStage = new Map<number, number>()
  for (const r of rows) if (r.rejected_at_stage !== undefined) perStage.set(r.rejected_at_stage, (perStage.get(r.rejected_at_stage) ?? 0) + 1)
  const cells = new Map<string, number>()
  for (const r of rows) {
    const k = [r.db_id, r.subcategory, r.style, r.requested_difficulty].join('|')
    cells.set(k, (cells.get(k) ?? 0) + 1)
  }
  say(`questions: ${rows.length}`)
  say(`accepted: ${rows.filter((r) => r.outcome === 'accepted').length}`)
  say(`rejected by stage 0–10: ${Array.from({ length: 11 }, (_, n) => perStage.get(n) ?? 0).join('/')}`)
  say(`combinations: ${cells.size}, candidates per combination: ${Math.min(...cells.values())} to ${Math.max(...cells.values())}`)
  say(`databases: ${generation.databases.length}, detail files: ${generation.files.size}`)
  say(`longest gt_sql: ${generation.longestSql.id} (${generation.longestSql.chars} chars)`)
  if (generation.agents.length) say(`council of the run: ${generation.council.join(', ')} (new models, outside the paper's council: ${generation.agents.map((a) => a.name).join(', ')})`)
}

if (str('databases')) {
  const root = path.resolve(str('databases')!)
  collectionId = need('collection', 'with --databases')
  // an uploaded database comes with its own folder: the other uploaded databases are not under this root
  const ids = generation && (isUpload(collectionId) || opt.upload === true)
    ? generation.databases
    : data.databases.filter((db) => db.dataset.toLowerCase() === collectionId!.toLowerCase()).map((db) => db.id)
  if (!ids.length) throw new Error(`the demo has no database of the collection "${collectionId}": import its generation run first`)
  const settings = pkg?.tracking.run_manifest?.settings as { database_sha256?: Record<string, string>; column_descriptions_sha256?: Record<string, string | null> } | undefined
  const tables = new Map<string, Table[]>()
  const different: string[] = []
  for (const id of ids) {
    const folder = path.join(root, id)
    tables.set(id, readDatabase(folder, id))
    if (settings?.database_sha256 && settings.database_sha256[id] !== fileSha256(path.join(folder, `${id}.sqlite`))) different.push(`${id}: the SQLite file is not the one of the run`)
    if (settings?.column_descriptions_sha256 && (settings.column_descriptions_sha256[id] ?? null) !== descriptionsSha256(folder)) different.push(`${id}: the description files are not those of the run`)
  }
  if (different.length) throw new Error(`the databases in ${root} differ from those of the run:\n  ${different.join('\n  ')}`)
  data = applyDatabases(data, tables)
  const n = [...tables.values()].reduce((sum, t) => sum + t.length, 0)
  say(`databases: ${tables.size} read, ${n} tables${settings?.database_sha256 ? ', same files as the run' : ' (hashes not checked: pass --generation too)'}`)
}

// the dialogues: those of the benchmark of the run, or, until it arrives, those recorded before the final run
let dialogues: DialogueImport | undefined
if (str('benchmark')) {
  const dir = path.resolve(str('benchmark')!)
  collectionId = need('collection', 'with --benchmark')
  const source = need('source', 'with --benchmark: the text that says where the dialogues come from')
  const bad = internalNames(source)
  if (bad.length) throw new Error(`--source holds a working name of the group (${bad.join(', ')}): write a neutral text`)
  if (dataPath === DEFAULT_DATA && /smoke/i.test(dir)) throw new Error(`${dir} is a test of the pipeline: it is not data of the demo. Use --data with a copy of the JSON.`)
  dialogues = buildBenchmark(readResults(dir), data, { id: collectionId, source })
} else if (collectionId && !(data.question_index ?? []).some((r) => r.collection === collectionId && r.run !== 'legacy' && r.benchmarked)) {
  const legacy = legacyDialogues(data)
  if (legacy.legacyRows.some((r) => r.collection === collectionId)) dialogues = legacy
}
// an upload's benchmark changes only the databases of its dialogues: Uploaded holds the databases of other uploads
const dialogueDbs = dialogues && collectionId && dialogues.kind === 'benchmark' && (isUpload(collectionId) || opt.upload === true)
  ? [...new Set([...dialogues.files.values()].map((f) => f.db_id))].sort()
  : undefined
if (dialogues && collectionId) {
  data = applyDialogues(data, dialogues, collectionId, dialogueDbs)
  const councilModels = dialogues.agents.filter((a) => a.in_council === false)
  const systems = dialogues.agents.filter((a) => a.in_council !== false)
  const runs = [...dialogues.files.values()].reduce((n, f) => n + f.dialogues.reduce((m, q) => m + q.runs.length, 0), 0)
  say(`dialogues (${dialogues.kind === 'legacy' ? 'recorded before the final run' : 'benchmark'}): ${dialogues.files.size} files, ${runs} dialogues${systems.length ? `, new systems: ${systems.map((a) => a.name).join(', ')}` : ''}${councilModels.length ? `, new models of the council of the run: ${councilModels.map((a) => a.name).join(', ')}` : ''}`)
  for (const s of dialogues.skipped) say(`  left out: ${s}`)
}

if (str('collection-name') || str('database-name')) {
  if (!collectionId) throw new Error('--collection-name and --database-name need --generation or --databases')
  if (str('database-name') && generation?.databases.length !== 1) throw new Error('--database-name names the one database of a run: this run has several (use --collection-name)')
  data = setDisplayNames(data, { collection: collectionId, collectionName: str('collection-name'), database: generation?.databases[0], databaseName: str('database-name') })
  say(`display names: ${[str('collection-name'), str('database-name')].filter(Boolean).join(', ')}`)
}

const defaults = { generate: str('default-generate'), benchmark: str('default-benchmark'), modes: str('default-modes') }
if (Object.values(defaults).some(Boolean)) {
  data = setDefaults(data, defaults)
  say(`defaults: ${JSON.stringify(data.demo_defaults)}`)
}

const parsed = parseDemoData(data)
if (!parsed.ok) {
  console.error('the demo JSON would not validate:')
  for (const i of parsed.issues.slice(0, 20)) console.error(`  ${i.path}: ${i.message}`)
  process.exit(1)
}
for (const [name, file] of generation?.files ?? []) {
  const r = parseQuestionsFile(file)
  if (!r.ok) {
    console.error(`questions/${collectionId}/${name} would not validate: ${r.issues[0].path}: ${r.issues[0].message}`)
    process.exit(1)
  }
}

for (const [name, file] of dialogues?.files ?? []) {
  const r = parseDialoguesFile(file)
  if (!r.ok) {
    console.error(`dialogues/${collectionId}/${name} would not validate: ${r.issues[0].path}: ${r.issues[0].message}`)
    process.exit(1)
  }
}

if (!opt.write) say('\n(dry run: add --write to save)')
else {
  if (generation && collectionId) {
    const only = isUpload(collectionId) || opt.upload === true ? generation.databases : undefined
    say(`written ${writeDetailFiles(dataDir, 'questions', collectionId, generation.files, only)} files in ${path.join(dataDir, 'questions', collectionId)}`)
  }
  if (dialogues && collectionId) say(`written ${writeDetailFiles(dataDir, 'dialogues', collectionId, dialogues.files, dialogueDbs)} files in ${path.join(dataDir, 'dialogues', collectionId)}`)
  writeJson(dataPath, data)
  say(`written ${dataPath}`)
}
