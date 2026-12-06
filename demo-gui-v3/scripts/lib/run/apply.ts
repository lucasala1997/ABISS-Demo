import fs from 'node:fs'
import path from 'node:path'
import type { CategoryMode, Collection, Table } from '../../../src/data/schema'
import type { DialogueImport } from './benchmark'
import type { DemoJson, GenerationImport } from './generation'
import { internalNames, sameModels, type CouncilAgent } from './names'

/* Puts the result of an import into the demo JSON and writes the detail files. Nothing here reads the run. */

const same = (a: string, b: string) => a.toLowerCase() === b.toLowerCase()

/** The collection of the databases that visitors upload (the gateway's server.UPLOADED). */
export const UPLOADED = 'Uploaded'
export const isUpload = (collection: string) => same(collection, UPLOADED)
/** The separator of the id of a database of an uploaded collection, <collection>.<db> (the gateway's jobs.member_id): its
 * name stays <db>, as BIRD › financial; a cleaned name never holds it, so the ids of two collections never meet. */
export const COLLECTION_SEP = '.'

/** A collection, as an import names it; upload: one uploaded at the booth (Uploaded, or a .zip of several databases). */
export interface CollectionInput {
  id: string
  source: string
  upload?: boolean
}
const uploaded = (c: CollectionInput) => c.upload === true || isUpload(c.id)

/** The collections of the demo: the replayed runs, the uploaded databases, then the datasets that have paper results only. */
function withCollection(d: DemoJson, entry: Collection): Collection[] {
  const kept = (d.collections ?? []).filter((c) => (c.status === 'replay' || c.status === 'upload') && !same(c.id, entry.id))
  const withQuestions = [...kept, entry]
  const ordered = [...withQuestions.filter((c) => c.status === 'replay'), ...withQuestions.filter((c) => c.status === 'upload')]
  const resultsOnly = Object.keys(d.paper_results.ablation)
    .filter((k) => !ordered.some((c) => same(c.id, k)))
    .map((k): Collection => ({ id: k, name: k.charAt(0).toUpperCase() + k.slice(1), status: 'results_only', source: 'Paper results only: the demo holds no questions of this collection yet', n_databases: 0 }))
  return [...ordered, ...resultsOnly]
}

/** The agents of the demo, with those of a run's other council that it does not have yet (same id: kept as it is). */
const withAgents = <A extends { id: string }>(agents: A[], added: CouncilAgent[]) => [...agents, ...added.filter((a) => !agents.some((x) => x.id === a.id))]

/** The council written on the entry of a collection: only one that is not the paper's (the paper's collections stay as they were). */
const councilEntry = (d: DemoJson, council: string[]) => (council.length && !sameModels(council, d.models.council) ? { council } : {})

/** A database of the collection that no earlier import listed: its tables come with the --databases step. */
const newDatabase = (id: string, collection: string) => {
  const prefix = `${collection}${COLLECTION_SEP}`
  const name = id.startsWith(prefix) ? id.slice(prefix.length) : id
  return { id, dataset: collection, name, description: null, used_by: [], schema_status: 'tables not imported yet', tables: [], knowledge_base: [] }
}

/**
 * The run of one or more uploaded databases: their questions replace only those they had before, the other uploaded
 * databases stay, the writers of the run join those of the demo, and the steps keep the counts of the replayed runs
 * (counts per collection would mix the runs of different uploads). The council of the run, when it is not the paper's,
 * becomes that of the collection: Uploaded holds the databases of several uploads, and the GUI checks the writers of each.
 */
function applyUpload(d: DemoJson, g: GenerationImport, collection: CollectionInput): DemoJson {
  const imported = new Set(g.databases)
  const databases = [...d.databases, ...g.databases.filter((id) => !d.databases.some((x) => x.id === id)).map((id) => newDatabase(id, collection.id))]
  return {
    ...d,
    models: { ...d.models, agents: withAgents(d.models.agents, g.agents), generators: [...new Set([...(d.models.generators ?? []), ...g.generators])] },
    databases,
    collections: withCollection(d, { id: collection.id, name: collection.id, status: 'upload', source: collection.source, n_databases: databases.filter((x) => same(x.dataset, collection.id)).length, ...councilEntry(d, g.council) }),
    question_index: [...(d.question_index ?? []).filter((r) => !(same(r.collection, collection.id) && imported.has(r.db_id))), ...g.index],
  }
}

/**
 * The questions, the steps and the databases of a generation run, in place of those the collection had before. For the
 * collection of the uploaded databases, in place of those of the databases of the run only.
 */
export function applyGeneration(d: DemoJson, g: GenerationImport, collection: CollectionInput): DemoJson {
  if (uploaded(collection)) return applyUpload(d, g, collection)
  const previous = d.validation_stages
  const validation_stages = g.stages.map((s) => {
    const others = Object.entries(previous.find((p) => p.id === s.id)?.run_counts ?? {}).filter(([id]) => id !== collection.id)
    return { ...s, run_counts: { ...Object.fromEntries(others), ...s.run_counts } }
  })
  const missing = g.databases.filter((id) => !d.databases.some((x) => x.id === id))
  return {
    ...d,
    models: { ...d.models, agents: withAgents(d.models.agents, g.agents), generators: g.generators },
    validation_stages,
    databases: [
      ...d.databases,
      ...missing.map((id) => newDatabase(id, collection.id)),
    ],
    collections: withCollection(d, { id: collection.id, name: collection.id, status: 'replay', source: collection.source, n_databases: g.databases.length, ...councilEntry(d, g.council) }),
    question_index: [...(d.question_index ?? []).filter((r) => r.collection !== collection.id || r.run === 'legacy'), ...g.index],
  }
}

/** The tables of the databases of a collection, as read from their SQLite files. */
export function applyDatabases(d: DemoJson, tables: Map<string, Table[]>): DemoJson {
  return {
    ...d,
    databases: d.databases.map((db) => {
      const t = tables.get(db.id)
      return t ? { ...db, tables: t, schema_status: 'tables, column descriptions and first rows read from the SQLite database' } : db
    }),
  }
}

/**
 * The dialogues of a collection. The benchmark of the final run marks the questions of the index that have dialogues and
 * replaces the questions of the earlier run; the dialogues of the earlier run only add their own questions.
 */
export function applyDialogues(d: DemoJson, imp: DialogueImport, collection: string, databases?: string[]): DemoJson {
  const legacyIds = new Set(imp.legacyRows.map((r) => r.id))
  // databases: only these change (an upload's benchmark: the other databases of Uploaded keep their dialogues)
  const touched = (r: { db_id: string }) => !databases || databases.includes(r.db_id)
  const rows = (d.question_index ?? [])
    .filter((r) => !(r.run === 'legacy' && (legacyIds.has(r.id) || (imp.kind === 'benchmark' && r.collection === collection && touched(r)))))
    .map((r) => {
      if (imp.kind !== 'benchmark' || r.collection !== collection || r.run === 'legacy' || !touched(r)) return r
      const rest = { ...r }
      delete rest.benchmarked
      const now = imp.benchmarked.get(r.id)
      return now ? { ...rest, benchmarked: now } : rest
    })
  const agents = imp.agents.filter((a) => !d.models.agents.some((x) => x.id === a.id))
  return { ...d, models: { ...d.models, agents: [...d.models.agents, ...agents] }, question_index: [...rows, ...imp.legacyRows] }
}

/**
 * The names shown for an upload, as the visitor typed them (ids stay lowercase): that of its collection (a collection of
 * several databases) or of its one database (a single upload). Only the name changes.
 */
export function setDisplayNames(d: DemoJson, n: { collection: string; collectionName?: string; database?: string; databaseName?: string }): DemoJson {
  // the visitor's own words (the gateway checked their characters): not checked for the group's working names
  return {
    ...d,
    collections: (d.collections ?? []).map((c) => (n.collectionName && same(c.id, n.collection) ? { ...c, name: n.collectionName } : c)),
    databases: d.databases.map((db) => (n.databaseName && db.id === n.database ? { ...db, name: n.databaseName } : db)),
  }
}

/** The question each screen opens on. */
export function setDefaults(d: DemoJson, wanted: { generate?: string; benchmark?: string; modes?: string }): DemoJson {
  const ids = new Set((d.question_index ?? []).map((r) => r.id))
  for (const [screen, id] of Object.entries(wanted))
    if (id !== undefined && !ids.has(id)) throw new Error(`--default-${screen}: question "${id}" is not in the index of the demo`)
  const set = Object.fromEntries(Object.entries(wanted).filter(([, id]) => id !== undefined))
  return { ...d, demo_defaults: { ...d.demo_defaults, ...set } }
}

/**
 * Writes the detail files of one collection, after removing those it had; with `databases`, after removing only those
 * of these databases (the other uploaded databases keep theirs). Returns how many it wrote.
 */
export function writeDetailFiles(dataDir: string, kind: 'questions' | 'dialogues', collection: string, files: Map<string, unknown>, databases?: string[]): number {
  const root = path.join(dataDir, kind, collection)
  for (const dir of databases ? databases.map((db) => path.join(root, db)) : [root]) fs.rmSync(dir, { recursive: true, force: true })
  for (const [name, content] of files) {
    const p = path.join(root, name)
    fs.mkdirSync(path.dirname(p), { recursive: true })
    fs.writeFileSync(p, JSON.stringify(content) + '\n', 'utf8')
  }
  return files.size
}

export interface OverviewTexts {
  formats?: string[]
  formatsSource?: string
  taxonomyOrigin?: string
  taxonomySource?: string
}

/** The texts of the Overview that are not data of a run: the accepted input formats and the note on the taxonomy. */
export function setOverview(d: DemoJson, t: OverviewTexts): DemoJson {
  for (const text of [t.formatsSource, t.taxonomyOrigin, t.taxonomySource, ...(t.formats ?? [])]) {
    const bad = text ? internalNames(text) : []
    if (bad.length) throw new Error(`"${text}" holds a working name of the group (${bad.join(', ')}): write a neutral text`)
  }
  if (t.formats && !t.formatsSource) throw new Error('the formats need a source: who confirmed them, and when')
  if (t.taxonomyOrigin && !t.taxonomySource) throw new Error('the note on the taxonomy needs a source')
  return {
    ...d,
    overview: {
      ...d.overview,
      ...(t.formats && t.formatsSource ? { input_formats: { items: t.formats, source: t.formatsSource } } : {}),
      ...(t.taxonomyOrigin && t.taxonomySource ? { taxonomy_origin: { text: t.taxonomyOrigin, source: t.taxonomySource } } : {}),
    },
  }
}

/** Changes what one category mode says the system sees (the line on top of its column in Four Modes). */
export function setModeSees(d: DemoJson, id: string, text: string): DemoJson {
  const modes = (d.category_modes ?? []) as CategoryMode[]
  if (!modes.some((m) => m.id === id)) throw new Error(`the demo has no category mode "${id}": it has ${modes.map((m) => m.id).join(', ')}`)
  if (!text.trim()) throw new Error('the text of what the system sees is empty')
  const bad = internalNames(text)
  if (bad.length) throw new Error(`"${text}" holds a working name of the group (${bad.join(', ')}): write a neutral text`)
  return { ...d, category_modes: modes.map((m) => (m.id === id ? { ...m, system_sees: text.trim() } : m)) }
}
