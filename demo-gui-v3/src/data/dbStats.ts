import { uploadedCollections } from '../live/uploaded'
import type { Selection } from './questions'
import type { DemoData, QuestionIndexRow, TypeIdT } from './schema'
import { dbById, dbLabel } from './selectors'

/*
 * The numbers of the Results screen for one database (or every database given, with 'all'): computed from the rows of
 * question_index and their recorded dialogues. The unit is the question as written: an ambiguous question counts once,
 * whatever its number of interpretations. Pure functions; the screen only draws them.
 */

/** what the computation needs from the demo JSON besides the rows: the stages and the subcategories of the taxonomy */
export interface StatsContext {
  stages: readonly { id: number; name: string; pre_check?: boolean }[]
  /** in the order of the taxonomy */
  subcategories: readonly { id: string; type: TypeIdT }[]
}

export interface Counts {
  candidates: number
  kept: number
}

export interface DialogueStat {
  system: string
  mode: string
  /** share of correct SQL over the answerable and ambiguous interpretations with a dialogue; null when there are none */
  ex: number | null
  /** share of explained refusals over the unanswerable questions with a dialogue; null when there are none */
  fb: number | null
  /** the dialogues counted */
  n: number
}

export interface DbStats extends Counts {
  /** kept over candidates, 0 when nothing was written */
  keptShare: number
  /** removed by the check before stage 1 (it has no number of its own) */
  removedPreCheck: number
  /** the numbered stages in order, zeros included */
  removedByStage: { stage: number; name: string; removed: number }[]
  byType: ({ type: TypeIdT } & Counts)[]
  bySubcategory: ({ subcategory: string; type: TypeIdT } & Counts)[]
  /** a writer model that was not recorded is null */
  byWriter: ({ model: string | null } & Counts)[]
  /** null when the database has no recorded dialogue */
  dialogues: DialogueStat[] | null
}

const TYPES: TypeIdT[] = ['answerable', 'ambiguous', 'unanswerable']

export const share = (part: number, whole: number) => (whole > 0 ? part / whole : 0)

const count = (rows: QuestionIndexRow[]): Counts => ({ candidates: rows.length, kept: rows.filter((r) => r.outcome === 'accepted').length })

function dialogueStats(rows: QuestionIndexRow[]): DialogueStat[] | null {
  const cells = new Map<string, { system: string; mode: string; ex: [number, number]; fb: [number, number] }>()
  const systems: string[] = []
  for (const r of rows)
    for (const b of r.benchmarked ?? []) {
      if (!systems.includes(b.system)) systems.push(b.system)
      for (const [mode, values] of Object.entries(b.results)) {
        const key = JSON.stringify([b.system, mode])
        const cell = cells.get(key) ?? { system: b.system, mode, ex: [0, 0], fb: [0, 0] }
        cells.set(key, cell)
        const tally = r.type === 'unanswerable' ? cell.fb : cell.ex
        for (const v of values)
          if (v !== null) {
            tally[1]++
            if (v) tally[0]++
          }
      }
    }
  const out = [...cells.values()]
    .filter((c) => c.ex[1] + c.fb[1] > 0)
    .sort((a, b) => systems.indexOf(a.system) - systems.indexOf(b.system))
    .map((c) => ({ system: c.system, mode: c.mode, ex: c.ex[1] ? c.ex[0] / c.ex[1] : null, fb: c.fb[1] ? c.fb[0] / c.fb[1] : null, n: c.ex[1] + c.fb[1] }))
  return out.length ? out : null
}

export function dbStats(index: QuestionIndexRow[], dbId: string, ctx: StatsContext): DbStats {
  const ofDb = index.filter((r) => dbId === 'all' || r.db_id === dbId)
  // a question of an earlier run is kept only for its dialogues: it was not written in the run the screen counts
  const rows = ofDb.filter((r) => r.run !== 'legacy')
  const total = count(rows)
  const rejected = rows.filter((r) => r.outcome === 'rejected')
  const preCheck = new Set(ctx.stages.filter((s) => s.pre_check).map((s) => s.id))
  const writers = [...new Set(rows.map((r) => r.generator_model))]
  return {
    ...total,
    keptShare: share(total.kept, total.candidates),
    removedPreCheck: rejected.filter((r) => r.rejected_at_stage !== undefined && preCheck.has(r.rejected_at_stage)).length,
    removedByStage: ctx.stages
      .filter((s) => !s.pre_check)
      .sort((a, b) => a.id - b.id)
      .map((s) => ({ stage: s.id, name: s.name, removed: rejected.filter((r) => r.rejected_at_stage === s.id).length })),
    byType: TYPES.map((type) => ({ type, ...count(rows.filter((r) => r.type === type)) })),
    bySubcategory: ctx.subcategories.map((s) => ({ subcategory: s.id, type: s.type, ...count(rows.filter((r) => r.subcategory === s.id)) })),
    byWriter: writers.map((model) => ({ model, ...count(rows.filter((r) => r.generator_model === model)) })).sort((a, b) => b.candidates - a.candidates),
    dialogues: dialogueStats(ofDb),
  }
}

/** Which bars are drawn highlighted: the largest, ties together; none when every value is 0. */
export function highlighted(values: number[]): boolean[] {
  const max = Math.max(0, ...values)
  return values.map((v) => max > 0 && v === max)
}

/** The export of one database, served by the gateway; relative to the page like every call of the gateway. */
export const downloadUrl = (dbId: string): string | null => (dbId === 'all' ? null : `api/export/${encodeURIComponent(dbId)}.zip`)

/**
 * The selection a row of the subcategory table opens Generate & Validate with: same collection and database, that
 * subcategory, any writer (a writer chosen before could leave no candidates); the screen resolves the rest.
 */
export const subcategoryTarget = (sel: Pick<Selection, 'collection' | 'db' | 'generator'>, subcategory: string): Partial<Selection> => ({
  collection: sel.collection,
  db: sel.db,
  subcategory,
  generator: 'any',
})

/** The council a collection's run recorded (collections[].council: the lighter council of the booth), or undefined: the paper's. */
export const recordedCouncil = (d: Pick<DemoData, 'collections'>, collection: string): string[] | undefined => d.collections?.find((c) => c.id === collection)?.council

/** The council of a collection: the one its run recorded, else the paper's (models.council). */
export const councilOf = (d: Pick<DemoData, 'collections' | 'models'>, collection: string): string[] => recordedCouncil(d, collection) ?? d.models.council

/** M5: the note of a database whose candidates one model wrote (an upload in the live mode, or one model in process):
 * that model was the whole council, so it also judged its own questions. Null for the paper's three-model council, and
 * for a writer of a larger council the collection recorded (a run at work whose other writers have not finished). */
export function councilNote(collection: string, byWriter: DbStats['byWriter'], upload = collection === 'Uploaded', council?: string[]): string | null {
  const models = byWriter.filter((w) => w.model !== null)
  if (!upload || models.length !== 1) return null
  return council && council.length > 1 && council.includes(models[0].model!) ? null : 'Made by one model that also judged its questions'
}

export interface CouncilLabel {
  label: string
  /** the members, or null: the paper's council (models.council) */
  models: string[] | null
}

const sameMembers = (a: string[], b: string[]) => a.length === b.length && a.every((m) => b.includes(m))
const named = (models: string[]): CouncilLabel => ({ label: models.length === 1 ? `${models[0]} alone` : `council · ${models.length} LLMs`, models })

/**
 * The council as the sentence of Generate & Validate names it. paper: the paper's council (models.council). council: the
 * one the collection's run recorded (recordedCouncil), when it is not the paper's: it is named with its members. An upload
 * (Uploaded, or an uploaded collection of several databases) holds the databases of several runs, so each database is
 * named by its writers: those of the recorded council take its name; one model alone (councilNote) judged its questions
 * alone; writers outside the paper's council are their own council. "All databases" names the council every database
 * shares, and says "varies by database" when they differ.
 */
export function councilLabel(index: QuestionIndexRow[], collection: string, dbId: string, paper: string[], opts: { upload?: boolean; council?: string[] } = {}): CouncilLabel {
  const { upload = collection === 'Uploaded' } = opts
  const own = opts.council && !sameMembers(opts.council, paper) ? opts.council : null
  const paperLabel: CouncilLabel = { label: `council · ${paper.length} LLMs`, models: null }
  if (!upload) return own ? named(own) : paperLabel
  const rows = index.filter((r) => r.collection === collection && r.run !== 'legacy')
  const writers = (db: string) => [...new Set(rows.filter((r) => db === 'all' || r.db_id === db).map((r) => r.generator_model))].filter((m): m is string => m !== null)
  const ofWriters = (w: string[]): CouncilLabel => {
    if (own && w.every((m) => own.includes(m))) return named(own)
    if (w.length === 1) return named(w)
    if (w.length > 1 && !w.every((m) => paper.includes(m))) return named(w)
    return paperLabel
  }
  if (dbId !== 'all') return ofWriters(writers(dbId))
  const each = [...new Set(rows.map((r) => r.db_id))].map((db) => ofWriters(writers(db)))
  if (each.length > 1 && !each.every((x) => x.label === each[0].label && sameMembers(x.models ?? paper, each[0].models ?? paper)))
    return { label: 'council · varies by database', models: null }
  return each[0] ?? ofWriters([])
}

/** The options of the council menu: the council first, then its members (in this run), then the other models (not in this run). */
export function councilMenu(d: Pick<DemoData, 'models' | 'collections' | 'question_index'>, sel?: { collection: string; db: string }) {
  const paper = d.models.council
  const { label, models } = sel
    ? councilLabel(d.question_index ?? [], sel.collection, sel.db, paper, { upload: d.collections?.find((c) => c.id === sel.collection)?.status === 'upload', council: recordedCouncil(d, sel.collection) })
    : { label: `council · ${paper.length} LLMs`, models: null }
  const members = models ?? paper
  return {
    label,
    members,
    options: [
      { value: 'council', label, count: 0, disabled: false, note: '' },
      ...members.map((m) => ({ value: m, label: m, count: 0, disabled: true, note: 'in this run' })),
      ...d.models.agents.filter((a) => !members.includes(a.name)).map((a) => ({ value: a.name, label: a.name, count: 0, disabled: true, note: 'not in this run' })),
    ],
  }
}

/** A row of the database table of a collection: its tables, the candidates written and those accepted. */
export interface CollectionRow {
  id: string
  /** the database's own name (that of <collection>.<db> is <db>) */
  label: string
  /** null when its tables are not in the data */
  tables: number | null
  written: number
  accepted: number
}

/**
 * The database table of a collection, as the Overview shows "BIRD · 11 databases": every database of the collection in
 * its index (and, for an uploaded collection, every one of its databases, even without a question), by id.
 */
export function collectionTable(d: DemoData, collection: string): CollectionRow[] {
  // the questions of the run: a database with rows of an earlier run only (legacy) is not one of its databases
  const rows = (d.question_index ?? []).filter((r) => r.collection === collection && r.run !== 'legacy')
  const upload = d.collections?.find((c) => c.id === collection)?.status === 'upload'
  const ids = new Set(rows.map((r) => r.db_id))
  if (upload) for (const db of d.databases) if (db.dataset === collection) ids.add(db.id)
  return [...ids].sort().map((id) => {
    const mine = rows.filter((r) => r.db_id === id)
    const tables = dbById(d, id)?.tables.length
    return { id, label: dbLabel(d, id), tables: tables ? tables : null, written: mine.length, accepted: mine.filter((r) => r.outcome === 'accepted').length }
  })
}

/** Why the Results screen offers no download of a database (null when it does): a database of an uploaded collection for
 * which nothing was written has its own line. The gateway would answer with an empty benchmark. */
export function noDownloadHint(candidates: number, uploaded: boolean): string | null {
  if (candidates > 0) return null
  return uploaded ? 'No candidate was written for this database' : 'Nothing to download yet'
}

/** The download of a whole uploaded collection (a .zip of several databases): its databases in ABISS's dataset layout. */
export const collectionDownloadUrl = (d: DemoData, collection: string): string | null =>
  uploadedCollections(d).some((c) => c.id === collection) ? `api/export/${encodeURIComponent(collection)}.zip` : null
