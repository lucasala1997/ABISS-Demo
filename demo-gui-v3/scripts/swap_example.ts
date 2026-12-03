/*
 * npm run swap -- <subcategory> <record_index> [--write] [--force] [--data path] [--annotations path]
 * Replaces the demo example of a subcategory with another annotated record (e.g. one of its
 * alternatives_record_indices). Dry run by default: prints the change; --write saves the JSON.
 */
import { DEFAULT_ANNOTATIONS, DEFAULT_DATA, parseArgs, readJson, writeJson } from './lib/cli'
import { exampleFromRecord, isCorrect, type AnnotationRecord } from './lib/convert'
import path from 'node:path'

const { pos, opt } = parseArgs(process.argv.slice(2))
const [sub, idxArg] = pos
if (!sub || idxArg === undefined || Number.isNaN(Number(idxArg))) {
  console.error('usage: npm run swap -- <subcategory> <record_index> [--write] [--force]')
  process.exit(2)
}
const dataPath = typeof opt.data === 'string' ? path.resolve(opt.data) : DEFAULT_DATA
const annPath = typeof opt.annotations === 'string' ? path.resolve(opt.annotations) : DEFAULT_ANNOTATIONS
const data = readJson(dataPath)
const ann = readJson(annPath)
const idx = Number(idxArg)
const record: AnnotationRecord | undefined = ann.records?.[idx]
if (!record) {
  console.error(`record ${idx} not found in ${annPath} (${ann.records?.length ?? 0} records)`)
  process.exit(1)
}

const slot = data.examples.findIndex((e: { subcategory: string }) => e.subcategory === sub)
if (slot < 0) {
  console.error(`no example slot for subcategory "${sub}" in ${dataPath}`)
  process.exit(1)
}
const old = data.examples[slot]
const built = exampleFromRecord(record, idx, data.taxonomy, path.basename(annPath), ann.annotator ?? 'unknown')
if (built.subcategory !== sub) {
  console.error(`record ${idx} is "${built.subcategory}", not "${sub}"`)
  process.exit(1)
}
if (!isCorrect(record, sub) && !opt.force) {
  console.error(`record ${idx} is not judged correct by ${ann.annotator}:`, record.quality_annotations, '\nuse --force to swap anyway')
  process.exit(1)
}

const oldIdx: number | undefined = old.annotation?.record_index
const alternatives = [...new Set([...(old.alternatives_record_indices ?? []), ...(oldIdx !== undefined ? [oldIdx] : [])])]
  .filter((i) => i !== idx)
  .sort((a, b) => a - b)
const next = {
  id: old.id,
  status: 'selected_provisional',
  ...built,
  used_in: old.used_in ?? ['scenario1', 'scenario3'],
  alternatives_record_indices: alternatives,
}

console.log(`${old.id}: record ${oldIdx ?? '—'} → ${idx}`)
for (const k of ['db_id', 'style', 'difficulty', 'nlq', 'evidence', 'hidden_knowledge', 'gt_sql', 'feedback'] as const) {
  const a = JSON.stringify(old[k] ?? null)
  const b = JSON.stringify(next[k] ?? null)
  if (a !== b) console.log(`  ${k}:\n    - ${a}\n    + ${b}`)
}
console.log(`  alternatives_record_indices: ${JSON.stringify(alternatives)}`)

data.examples[slot] = next
for (const db of data.databases) {
  db.used_by = db.used_by.filter((id: string) => id !== old.id)
  if (db.id === next.db_id) db.used_by.push(old.id)
}
if (!data.databases.some((db: { id: string }) => db.id === next.db_id)) {
  data.databases.push({
    id: next.db_id,
    dataset: next.dataset,
    name: next.db_id,
    description: null,
    used_by: [old.id],
    schema_status: 'TO_FILL_FROM_BIRD_dev_tables.json',
    tables: [],
    knowledge_base: [],
  })
  console.warn(`! database "${next.db_id}" added to databases[] with an empty schema (run import:schemas)`)
}

const traces = [
  ...data.scenario1_generation_traces.filter((t: { example_id: string }) => t.example_id === old.id).map(() => 'scenario1_generation_traces'),
  ...data.scenario3_mode_comparisons.filter((t: { example_id: string }) => t.example_id === old.id).map(() => 'scenario3_mode_comparisons'),
]
if (traces.length) console.warn(`! ${old.id} has traces in ${traces.join(', ')}: they describe the old question and must be replaced`)

if (opt.write) {
  writeJson(dataPath, data)
  console.log(`written ${dataPath}`)
} else console.log('\n(dry run: add --write to save)')
