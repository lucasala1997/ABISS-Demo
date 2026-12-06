import type { ApiResult, KeysSpec, SchemaTable, ScriptPreview, UploadReport } from './api'
import type { Job } from './jobs'

/* The logic of the upload dialog that does not need React: the count line, the run.sh editor, the start. */

const plural = (n: number, one: string) => `${n.toLocaleString('en')} ${n === 1 ? one : `${one}s`}`

/** "≈ 12 candidates (18 questions: ambiguous ones have two readings)": the candidates are what the Results tile counts. */
export function countLine(p: Pick<ScriptPreview, 'candidates' | 'questions'>, databases = 1): string {
  const head = `≈ ${plural(p.candidates, 'candidate')}`
  const line = p.questions === p.candidates ? head : `${head} (${plural(p.questions, 'question')}: ambiguous ones have two readings)`
  return databases > 1 ? `${line} over ${databases} databases` : line
}

export interface SchemaGroup {
  name: string
  format: string
  tables: SchemaTable[]
  warnings: string[]
}

/** The schema panel of the dialog: one group per database (a collection has several), with its tables. */
export function schemaGroups(r: UploadReport): SchemaGroup[] {
  if (r.collection && r.databases) return r.databases.map((x) => ({ name: x.db_id, format: x.source_format, tables: x.tables, warnings: x.warnings }))
  return [{ name: r.db_id, format: r.source_format, tables: r.tables, warnings: r.warnings }]
}

/** The run.sh textarea of operator mode: the edited script, else the generated one; disabled while neither is there. */
export function scriptEditor(generated: string | null | undefined, edited: string | null): { value: string; disabled: boolean } {
  if (edited !== null) return { value: edited, disabled: false }
  return generated == null ? { value: '', disabled: true } : { value: generated, disabled: false }
}

/** The run.sh sent with the job: the edited one, only in operator mode (else the gateway generates it). */
export const scriptToSend = (operator: boolean, edited: string | null): string | undefined => (operator && edited !== null ? edited : undefined)

export interface StartDeps {
  /** POST api/jobs */
  post: () => Promise<ApiResult<Job>>
  /** the dialog is still open */
  mounted: () => boolean
  /** polls the jobs at once (the chip and the menu show the new job) */
  refresh: () => void
  /** removes the upload from the gateway */
  discard: () => void
}

/**
 * Starts the generation. A start that succeeds polls the jobs at once, also when the dialog was closed meanwhile; one that
 * fails after the dialog closed removes the upload (nobody can try again); in the open dialog the upload stays for a retry.
 */
export async function startGeneration(deps: StartDeps): Promise<ApiResult<Job>> {
  const r = await deps.post()
  if (r.ok) deps.refresh()
  else if (!deps.mounted()) deps.discard()
  return r
}

/* ---------- the keys of a CSV or Excel upload, as the visitor checks them ---------- */

/** The formats whose keys the gateway inferred (no keys are declared in them): those the visitor may change. */
export const keysEditable = (format: string) => format === 'csv' || format === 'xlsx'

/** The keys of the tables as they are, the starting point of the editor. */
export function keysOf(tables: SchemaTable[]): KeysSpec {
  return Object.fromEntries(
    tables.map((t) => [
      t.name,
      {
        primary_key: t.keys.find((k) => k.kind === 'primary')?.column ?? null,
        foreign_keys: Object.fromEntries(t.keys.filter((k) => k.kind === 'foreign' && k.references).map((k) => [k.column, { table: k.references!.table, column: k.references!.column }])),
      },
    ]),
  )
}

/** What a column of a table may reference: the primary key of every other table that has one (as the editor sets it). */
export function referenceTargets(spec: KeysSpec, table: string): { table: string; column: string }[] {
  return Object.entries(spec)
    .filter(([name, k]) => name !== table && k.primary_key !== null)
    .map(([name, k]) => ({ table: name, column: k.primary_key! }))
    .sort((a, b) => a.table.localeCompare(b.table))
}

/** A table's keys after its primary key changed: a column that becomes the primary key references nothing, and the
 * references of other tables to its old key go (the gateway would refuse them). */
export function setPrimaryKey(spec: KeysSpec, table: string, column: string | null): KeysSpec {
  const old = spec[table]?.primary_key ?? null
  const next: KeysSpec = {}
  for (const [name, k] of Object.entries(spec)) {
    const fks = Object.fromEntries(Object.entries(k.foreign_keys).filter(([c, r]) => !(name === table && c === column) && !(r.table === table && r.column === old && old !== column)))
    next[name] = { primary_key: name === table ? column : k.primary_key, foreign_keys: fks }
  }
  return next
}
