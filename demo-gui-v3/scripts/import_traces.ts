/*
 * npm run import:traces -- <folder> [--write] [--data path] [--dataset BIRD]
 * Imports the run logs exported for the demo (screen1_generation_traces_*.json,
 * screen1_vote_meanings_*.json, screen3_dialogues_4_modes_*.json) into the demo JSON:
 * - validation_stages: decision rule and meaning of the votes;
 * - screen 1: the accepted trace and the rejected one (question text and votes in April). The accepted trace goes on the
 *   annotated example that holds the same question, if any; otherwise on its own example ex_<subcategory>_run.
 *   A screen1_generation_trace_source_index_<n>_*.json in the folder replaces the accepted trace of the main file;
 * - --stage7 <file> [--rejected <question_id>]: the rejected candidate comes from an export of the run files instead, with
 *   database, evidence, feedback, the query of each model and the vote of each judge. A database outside the demo comes from
 *   dev_tables.json;
 * - --generation <file> [--accepted <question_id>]: the accepted trace comes from an export of the run files, with the rules of
 *   the code of the final run instead of those of the April export. It needs --stage7, because a rule holds for the whole run;
 * - --benchmark <file>: the dialogues in the 4 modes come from an export of the run files. With these three options the April
 *   files are not read. A test of the pipeline ("smoke" in the name or in the source) is refused on the JSON of the demo;
 * - screen 3: the dialogues in the 4 modes, on the annotated example that holds the same question, if any;
 *   otherwise the example of that subcategory is replaced by the logged question. A
 *   screen3_dialogues_*_q<n>_*.json in the folder is used instead of the main dialogues file.
 * - screen 2: the recorded branches of Ask the agent (scenario2_branches). The collective one is the Ground Truth
 *   dialogue of screen 3; the distributive one comes from ask_the_agent_*_distributive.json, in the folder or in a
 *   subfolder. Until it arrives, the distributive branch stays empty and its button disabled.
 * - timings: the run measures whole batches, so a vote, a question or a turn has no time of its own (the ABISS authors, 5 Nov) and
 *   meta.timings_are_estimates stays true. Only a call made on its own, as the distributive turn, keeps its measured time.
 * - models.agents[].in_council follows models.council.
 * Illustrative traces are dropped. Dry run by default; --write saves the JSON, only if it validates.
 */
import fs from 'node:fs'
import path from 'node:path'
import { parseDemoData } from '../src/data/schema'
import { DEFAULT_DATA, parseArgs, readJson, writeJson } from './lib/cli'
import { addMissingDatabase, annotatedMatch, isTestRun, keptTrace, markCouncilAgents, modeComparison, normalizeDialogues, rejectedTrace, runAccepted, runDialogues, runStageMeta, scenario2Branches, stage7Candidate, stage7StageTexts, stageMeta } from './lib/traces'

const { pos, opt } = parseArgs(process.argv.slice(2))
if (!pos[0]) {
  console.error('usage: npm run import:traces -- <folder> [--write]')
  process.exit(2)
}
const dir = path.resolve(pos[0])
const dataPath = typeof opt.data === 'string' ? path.resolve(opt.data) : DEFAULT_DATA
const dataset = typeof opt.dataset === 'string' ? opt.dataset : 'BIRD'
const S3_OVERRIDE = /^screen3_dialogues_.*_q\d+_.*\.json$/
const find = (prefix: string) => {
  const f = fs.readdirSync(dir).find((x) => x.startsWith(prefix) && x.endsWith('.json') && !S3_OVERRIDE.test(x))
  if (!f) throw new Error(`no ${prefix}*.json in ${dir}`)
  return f
}
const data = readJson(dataPath)

// the exports of the run files, each replacing a part of the April files
const runFile = (name: string) => {
  const value = opt[name]
  if (typeof value !== 'string') return undefined
  const file = path.resolve(value)
  const content = readJson(file)
  if (opt.write && dataPath === DEFAULT_DATA && isTestRun(path.basename(file), content.source))
    throw new Error(`${path.basename(file)} is a test of the pipeline: it is not data of the demo. Use --data with a copy of the JSON.`)
  return { name: path.basename(file), content }
}
const stage7 = runFile('stage7')
const generation = runFile('generation')
const benchmark = runFile('benchmark')
if (generation && !stage7) throw new Error('--generation needs --stage7: the rules of the final run hold for the whole run')

const aprilFiles: string[] = []
const april = (name: string) => {
  aprilFiles.push(name)
  return readJson(path.join(dir, name))
}
const screen1Name = generation ? undefined : find('screen1_generation_traces')
const screen1 = screen1Name ? april(screen1Name) : undefined
const meanings = generation ? undefined : april(find('screen1_vote_meanings'))
const s3overrides = benchmark ? [] : fs.readdirSync(dir).filter((x) => S3_OVERRIDE.test(x))
if (s3overrides.length > 1) throw new Error(`more than one set of dialogues to use: ${s3overrides.join(', ')}`)
const screen3File = benchmark?.name ?? s3overrides[0] ?? find('screen3_dialogues')
const screen3 = benchmark ? runDialogues(benchmark.content) : normalizeDialogues(april(screen3File))
const overrides = generation ? [] : fs.readdirSync(dir).filter((x) => x.startsWith('screen1_generation_trace_source_index_') && x.endsWith('.json'))
if (overrides.length > 1) throw new Error(`more than one accepted trace to use: ${overrides.join(', ')}`)
const override = overrides[0] ? april(overrides[0]) : undefined

type Ex = { id: string; subcategory: string; db_id?: string; status: string; nlq?: string; gt_sql?: string[]; used_in?: string[]; annotation?: { record_index: number }; alternatives_record_indices?: number[] }
type Tr = { example_id: string | null; provenance: string; outcome?: string; question?: { nlq: string } }

// 1. meaning of the votes and decision rule of each council stage
const meta = generation ? runStageMeta() : stageMeta(meanings)
for (const s of data.validation_stages)
  for (const [k, v] of Object.entries(meta[s.id] ?? {})) if (v !== undefined) s[k] = v
if (stage7 && !generation) Object.assign(data.validation_stages.find((s: { id: number }) => s.id === 7), stage7StageTexts)
console.log(`validation_stages: decision rules for stages ${Object.keys(meta).join(', ')}`)

// 2. screen 1
const keptOf = (() => {
  if (generation) return (id: string) => runAccepted(generation.content, data, { id, dataset, questionId: typeof opt.accepted === 'string' ? opt.accepted : undefined })
  const keptFile = override ?? screen1
  const keptKey = Object.keys(keptFile).find((k) => k.startsWith('kept_'))
  if (!keptKey) throw new Error(`${screen1Name}: expected a "kept_*" entry`)
  const stagesMeanings = meanings.stages as Record<string, { compared_categories_in_order?: string[] }>
  const pairwiseOrder = Object.entries(stagesMeanings).find(([, m]) => m.compared_categories_in_order)?.[1].compared_categories_in_order ?? []
  return (id: string) => keptTrace(keptFile[keptKey], data, { id, dataset, source: keptFile.source, pairwiseOrder })
})()
const probe = keptOf('probe')
const runId = `ex_${probe.example.subcategory}_run`
const annotatedId = annotatedMatch(data.examples, { question: probe.example.nlq, sql: probe.example.gt_sql[0] })
const keptId = annotatedId ?? runId
const kept = keptOf(keptId)
const rejected = (() => {
  if (stage7) return stage7Candidate(stage7.content, data, { dataset, questionId: typeof opt.rejected === 'string' ? opt.rejected : undefined })
  const rejKey = Object.keys(screen1).find((k) => k.startsWith('rejected_'))
  if (!rejKey) throw new Error(`${screen1Name}: expected a "rejected_*" entry`)
  return rejectedTrace(screen1[rejKey], data, { dataset, source: screen1.source, notLogged: meanings.not_logged_in_april ?? [] })
})()

if (annotatedId) {
  // the annotated example stays as it is: it only gains screen 1; a run example of an earlier import goes away
  const ex: Ex = data.examples.find((e: Ex) => e.id === annotatedId)
  ex.used_in = [...new Set([...(ex.used_in ?? []), 'scenario1'])]
  data.examples = data.examples.filter((e: Ex) => e.id !== runId)
  console.log(`examples: accepted trace on the annotated ${annotatedId} (record ${ex.annotation?.record_index}), ${runId} removed if present`)
} else {
  const at = data.examples.findIndex((e: Ex) => e.id === runId)
  if (at >= 0) data.examples[at] = kept.example
  else data.examples.push(kept.example)
  console.log(`examples: ${at >= 0 ? 'replaced' : 'added'} ${runId} (${kept.example.subcategory}, ${kept.example.db_id})`)
}
for (const e of data.examples as Ex[])
  if (e.id !== keptId && (generation || e.subcategory === kept.example.subcategory) && e.used_in) e.used_in = e.used_in.filter((u) => u !== 'scenario1')

// a new rejected candidate replaces the previous one, even with a different question; the accepted trace of a new run replaces every earlier one, because a run must not sit next to another
const dropTrace = (t: Tr) => t.provenance === 'illustrative' || t.example_id === keptId || t.example_id === runId || (t.example_id === null && t.outcome === 'rejected') || (generation !== undefined && t.outcome === 'accepted')
const rejectedDb = rejected.question?.db_id
if (rejectedDb) {
  const tablesFile = path.join(dir, 'dev_tables.json')
  const tables = fs.existsSync(tablesFile) ? readJson(tablesFile) : []
  if (addMissingDatabase(data, rejectedDb, tables, { dataset, file: 'dev_tables.json', date: new Date().toISOString().slice(0, 10) })) console.log(`databases: added ${rejectedDb} for the rejected candidate`)
}
const droppedS1 = data.scenario1_generation_traces.filter(dropTrace)
data.scenario1_generation_traces = [...data.scenario1_generation_traces.filter((t: Tr) => !dropTrace(t)), kept.trace, rejected]
console.log(`scenario1_generation_traces: dropped ${droppedS1.length} (${droppedS1.map((t: Tr) => t.example_id).join(', ')}), added accepted ${keptId}${overrides[0] ? ` (from ${overrides[0]})` : ''} + rejected at stage ${rejected.rejected_at_stage}`)

// 3. screen 3: on the annotated example with the same question, otherwise the logged question replaces the example of its subcategory
const s3probe = modeComparison(screen3, data, { id: 'probe', dataset })
const s3question = screen3.conversations[0].question
const s3annotated = annotatedMatch(data.examples, s3question)
let s3id: string
if (s3annotated) {
  s3id = s3annotated
  console.log(`examples: dialogues of ${screen3File} on the annotated ${s3id}`)
} else {
  const slot = data.examples.findIndex((e: Ex) => e.subcategory === s3probe.example.subcategory && e.id !== keptId)
  if (slot < 0) throw new Error(`no example of subcategory "${s3probe.example.subcategory}" to replace`)
  const old: Ex = data.examples[slot]
  s3id = old.id
  const alternatives = [...new Set([...(old.alternatives_record_indices ?? []), ...(old.annotation ? [old.annotation.record_index] : [])])].sort((a, b) => a - b)
  data.examples[slot] = { ...modeComparison(screen3, data, { id: s3id, dataset }).example, alternatives_record_indices: alternatives }
  console.log(`examples: ${s3id} now holds the logged question of ${screen3File}${old.annotation ? ` (annotated record ${old.annotation.record_index} moved to alternatives)` : ''}`)
}
const s3 = modeComparison(screen3, data, { id: s3id, dataset })
const dropCmp = (c: { example_id: string; provenance: string }) => c.provenance === 'illustrative' || c.example_id === s3id || benchmark !== undefined
const droppedS3 = data.scenario3_mode_comparisons.filter(dropCmp).length
data.scenario3_mode_comparisons = [...data.scenario3_mode_comparisons.filter((c: { example_id: string; provenance: string }) => !dropCmp(c)), s3.comparison]
console.log(`scenario3_mode_comparisons: dropped ${droppedS3}, added ${s3id} (agent ${s3.comparison.agent_model})`)

// 3b. screen 2: the recorded branches of the question with two readings
const BRANCH_FILE = /^ask_the_agent_.*_distributive\.json$/
const BRANCH_EXAMPLE = 'ex_scope'
const branchFiles = [dir, ...fs.readdirSync(dir, { withFileTypes: true }).filter((e) => e.isDirectory()).map((e) => path.join(dir, e.name))].flatMap((folder) =>
  fs.readdirSync(folder).filter((x) => BRANCH_FILE.test(x)).map((x) => path.join(folder, x)),
)
if (branchFiles.length > 1) throw new Error(`more than one distributive branch to use: ${branchFiles.join(', ')}`)
if (s3id === BRANCH_EXAMPLE) {
  const example = data.examples.find((e: Ex) => e.id === s3id)
  data.scenario2_branches = scenario2Branches(s3.comparison, data, example, branchFiles[0] ? readJson(branchFiles[0]) : undefined)
  console.log(`scenario2_branches: collective from ${screen3File}, distributive ${branchFiles[0] ? `from ${path.relative(dir, branchFiles[0])}` : 'not available yet'}`)
} else {
  if (branchFiles[0]) throw new Error(`${path.relative(dir, branchFiles[0])} is for ${BRANCH_EXAMPLE}, but the dialogues are on ${s3id}`)
  delete data.scenario2_branches
}

// 4. models marked as council members; the times stay estimates, because the run measures whole batches
markCouncilAgents(data.models)
data.meta.timings_are_estimates = true

// 5. databases[].used_by follows the examples
for (const db of data.databases) db.used_by = (data.examples as Ex[]).filter((e) => e.db_id === db.id).map((e) => e.id)

data.meta.provenance_values.logged = 'copied from real ABISS run logs (trace, dialogue or NLQ object)'
data.meta.traces_imported = { folder: path.basename(dir), files: [...new Set([...aprilFiles, ...branchFiles.map((f) => path.relative(dir, f)), ...[stage7, generation, benchmark].flatMap((f) => (f ? [f.name] : []))])], date: new Date().toISOString().slice(0, 10) }

const check = parseDemoData(data)
if (!check.ok) {
  console.error('\nthe result does not validate:')
  for (const i of check.issues) console.error(`  ${i.path}: ${i.message}`)
  process.exit(1)
}
if (opt.write) {
  writeJson(dataPath, data)
  console.log(`\nwritten ${dataPath}`)
} else console.log('\n(dry run: the result validates; add --write to save)')
