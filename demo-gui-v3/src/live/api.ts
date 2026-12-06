import { z } from 'zod'
import { JobSchema, type Job } from './jobs'
import { operatorRequested, operatorToken, tokenHeaders } from './operator'

export { operatorRequested }

/*
 * The endpoints of the gateway (gateway/abiss_gateway/server.py) used by the upload dialog: typed, zod-validated, and every
 * error in one line for the visitor. URLs are relative to the page (the build has base './'), as for api/jobs.
 */

/* ---------- the upload ---------- */

export const EXTENSIONS = ['.sqlite', '.db', '.sql', '.csv', '.xlsx', '.zip'] as const
/** server.MAX_UPLOAD_BYTES */
export const MAX_UPLOAD_MB = 200

const NAME_RE = /^[a-z][a-z0-9_]{1,40}$/
const NAME_ERROR =
  'Invalid database name: use 2 to 41 characters, start with a letter, and keep to letters, ' +
  'digits, spaces and underscores (accents are dropped, other characters are not allowed)'

/** Accents dropped (combining marks only), whitespace runs to '_', the case kept: the steps of server.clean_label. */
const asTyped = (raw: string) =>
  raw
    .normalize('NFKD')
    .replace(/\p{Mn}/gu, '')
    .trim()
    .replace(/\s+/g, '_')

/** The first steps of server.clean_name: those of the label, lowercase. */
const normalise = (raw: string) => asTyped(raw).toLowerCase()

/**
 * The database name as the gateway cleans it, or its message when the gateway would refuse it. name: the id
 * (server.clean_name, lowercase); label: the name shown, as typed (server.clean_label: "DataHealth DBs" → DataHealth_DBs).
 */
export function cleanName(raw: string): { ok: true; name: string; label: string } | { ok: false; error: string } {
  const label = asTyped(raw)
  const name = label.toLowerCase()
  return /^[A-Za-z0-9_]*$/.test(label) && NAME_RE.test(name) ? { ok: true, name, label } : { ok: false, error: NAME_ERROR }
}

/**
 * A name for the field, from the file name: without its extension, cleaned as the gateway does, any other character turned
 * into '_', a leading digit prefixed with "db_", at most 41 characters. Empty when nothing usable is left.
 */
export function nameFromFile(fileName: string): string {
  const stem = fileName.replace(/\.[^.]*$/, '')
  let name = normalise(stem)
    .replace(/[^a-z0-9_]+/g, '_')
    .replace(/_{2,}/g, '_')
    .replace(/^_+|_+$/g, '')
  if (/^[0-9]/.test(name)) name = `db_${name}`
  name = name.slice(0, 41).replace(/_+$/, '')
  return cleanName(name).ok ? name : ''
}

/** Why a file cannot be uploaded (its format, its size), in one line; null when it can. */
export function fileProblem(file: { name: string; size: number }, maxMb: number = MAX_UPLOAD_MB): string | null {
  const ext = /\.[^.]+$/.exec(file.name)?.[0].toLowerCase() ?? ''
  if (!(EXTENSIONS as readonly string[]).includes(ext)) {
    const list = `${EXTENSIONS.slice(0, -1).join(', ')} or ${EXTENSIONS.at(-1)}`
    return `Unsupported file type${ext ? ` ${ext}` : ''}: use ${list}`
  }
  if (file.size > maxMb * 2 ** 20) return `The file is larger than ${maxMb} MB`
  return null
}

/* ---------- answers and errors ---------- */

export type ApiResult<T> = { ok: true; data: T } | { ok: false; status: number | null; error: string }

export const GATEWAY_DOWN = 'The gateway cannot be reached'
export const NOT_GATEWAY = 'No gateway answers on this page: uploads are unavailable'
export const UNEXPECTED = 'The gateway gave an answer this page does not understand'

/** The one line for an answer that is not the expected JSON. */
function errorWithoutJson(status: number): string {
  if (status === 413) return 'The file is larger than the gateway accepts'
  // a static server: the page itself, or no POST
  if ((status >= 200 && status < 300) || status === 404 || status === 405) return NOT_GATEWAY
  // the dev proxy without the gateway, or a proxy in front of it
  if (status === 500 || status === 502 || status === 503 || status === 504) return GATEWAY_DOWN
  return `The gateway answered ${status}`
}

/** token: the operator's (I5), sent in X-Operator-Token; by default the one of the session. */
async function call<T>(schema: z.ZodType<T>, url: string, init: RequestInit, fetcher: typeof fetch, token: string | null = operatorToken()): Promise<ApiResult<T>> {
  let res: Response
  try {
    res = await fetcher(url, { cache: 'no-store', ...init, headers: { Accept: 'application/json', ...tokenHeaders(token), ...init.headers } })
  } catch {
    return { ok: false, status: null, error: GATEWAY_DOWN }
  }
  let body: unknown
  try {
    if (!(res.headers.get('Content-Type') ?? '').includes('application/json')) throw new Error('not JSON')
    body = JSON.parse(await res.text())
  } catch {
    return { ok: false, status: res.status, error: errorWithoutJson(res.status) }
  }
  if (!res.ok) {
    const error = body && typeof body === 'object' && typeof (body as { error?: unknown }).error === 'string' ? (body as { error: string }).error : null
    return { ok: false, status: res.status, error: error ?? `The gateway answered ${res.status}` }
  }
  const parsed = schema.safeParse(body)
  return parsed.success ? { ok: true, data: parsed.data } : { ok: false, status: res.status, error: UNEXPECTED }
}

const postJson = (body: unknown): RequestInit => ({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })

/* ---------- the shapes ---------- */

/** council_server: the gateway runs the live mode (--council-server); absent from a gateway before it. operator_ok: the
 * request carried the right operator token */
const Health = z.looseObject({ pod: z.string(), operator: z.boolean(), council_server: z.boolean().optional(), operator_ok: z.boolean().optional() })
export type Health = z.infer<typeof Health>

export const TYPES = ['answerable', 'ambiguous', 'unanswerable'] as const
export type Kind = (typeof TYPES)[number]

const RunSettings = z.object({
  models: z.array(z.string()),
  categories: z.array(z.string()),
  styles: z.array(z.string()),
  difficulties: z.array(z.string()),
  n_samples: z.number().int(),
  /** smaller systems under test added to the benchmark (gateway --extra-system); never part of the council */
  extra_systems: z.array(z.string()).optional(),
})
/** The settings of a run as the form edits them (RunSettings of gateway/abiss_gateway/jobs.py, without the seed). */
export type RunSettingsT = z.infer<typeof RunSettings>

const Settings = z.looseObject({
  /** the live mode (gateway --council-server): one model behind a resident vLLM server writes and judges; absent from a
   * gateway before it, which runs the paper's three-model council in process */
  council_server: z.boolean().optional(),
  /** the mini run */
  defaults: RunSettings.extend({ seed: z.number().int() }),
  models: z.array(z.string()),
  categories: z.array(z.string()),
  styles: z.array(z.string()),
  difficulties: z.array(z.string()),
  category_kinds: z.record(z.string(), z.enum(TYPES)),
  n_samples_range: z.tuple([z.number().int(), z.number().int()]),
  /** the size of an upload (gateway --max-upload-mb); absent from a gateway before it, which takes MAX_UPLOAD_MB */
  max_upload_mb: z.number().int().optional(),
  /** the smaller systems a visitor may add to the benchmark (gateway --extra-system); absent or empty: none */
  extra_systems: z.array(z.string()).optional(),
})
export type GatewaySettings = z.infer<typeof Settings>

const Key = z.looseObject({
  column: z.string(),
  kind: z.enum(['primary', 'foreign']),
  references: z.looseObject({ table: z.string(), column: z.string() }).nullable(),
  /** inferred from the column names by the conversion, not declared in the file */
  inferred: z.boolean(),
  /** confirmed or set by the visitor (POST api/keys) */
  chosen: z.boolean().optional(),
})
export type SchemaKey = z.infer<typeof Key>

const Table = z.looseObject({
  name: z.string(),
  columns: z.array(z.looseObject({ name: z.string(), type: z.string() })),
  rows: z.number().int(),
  keys: z.array(Key),
})
export type SchemaTable = z.infer<typeof Table>

const Upload = z.looseObject({
  upload_id: z.string(),
  db_id: z.string(),
  source_format: z.string(),
  tables: z.array(Table),
  warnings: z.array(z.string()),
  /** the name as the visitor typed it ("DataHealth_DBs"); db_id is its lowercase. Absent from a gateway before it */
  label: z.string().optional(),
  /** a .zip of several databases: db_id is the collection's name, and each database has its schema */
  collection: z.boolean().optional(),
  databases: z.array(z.looseObject({ db_id: z.string(), source_format: z.string(), tables: z.array(Table), warnings: z.array(z.string()) })).optional(),
})
export type UploadReport = z.infer<typeof Upload>

/** candidates: what the Results tile will count (an ambiguous pair once); questions: both readings of every pair */
const Script = z.looseObject({ script: z.string(), candidates: z.number().int(), questions: z.number().int() })
export type ScriptPreview = z.infer<typeof Script>

/* ---------- the endpoints ---------- */

/** GET api/health: whether the pod answers, and whether the gateway runs with --operator. */
export const getHealth = (fetcher: typeof fetch = fetch, token: string | null = operatorToken()) => call(Health, 'api/health', {}, fetcher, token)

/** GET api/settings: the mini-run defaults and the allowed values. */
export const getSettings = (fetcher: typeof fetch = fetch) => call(Settings, 'api/settings', {}, fetcher)

/** POST api/uploads: the file and its database name; the gateway converts it to SQLite and reports what it read. */
export function postUpload(file: File, name: string, fetcher: typeof fetch = fetch): Promise<ApiResult<UploadReport>> {
  const form = new FormData()
  form.append('file', file)
  form.append('name', name)
  // no Content-Type: the browser writes the multipart boundary
  return call(Upload, 'api/uploads', { method: 'POST', body: form }, fetcher)
}

/** The keys of the tables of one database as the visitor sets them: table -> primary key (or null), foreign keys. */
export type KeysSpec = Record<string, { primary_key: string | null; foreign_keys: Record<string, { table: string; column: string }> }>

/** POST api/keys: the keys of an uploaded CSV or Excel database (db: the database of a collection), checked and set by
 * the gateway before the run; it answers the upload with its schema updated. */
export const postKeys = (uploadId: string, db: string | null, tables: KeysSpec, fetcher: typeof fetch = fetch) =>
  call(Upload, 'api/keys', postJson({ upload_id: uploadId, ...(db ? { db } : {}), tables }), fetcher)

/** POST api/script: the run.sh of the upload and the questions the writers will write with these settings. */
export const postScript = (uploadId: string, settings: RunSettingsT, fetcher: typeof fetch = fetch) =>
  call(Script, 'api/script', postJson({ upload_id: uploadId, settings: runSettings(settings) }), fetcher)

/** POST api/jobs: the generation of the upload; script only in operator mode (the gateway answers 403 otherwise). */
export function postJob(uploadId: string, settings: RunSettingsT, script: string | undefined, fetcher: typeof fetch = fetch): Promise<ApiResult<Job>> {
  const body = { upload_id: uploadId, settings: runSettings(settings), ...(script !== undefined ? { script } : {}) }
  return call(JobSchema, 'api/jobs', postJson(body), fetcher)
}

/** DELETE api/uploads/<db>, quietly (an upload that was never started): true when it is gone. keepalive: the request
 * outlives the page (pagehide). */
export async function deleteUpload(dbId: string, fetcher: typeof fetch = fetch, keepalive = false): Promise<boolean> {
  try {
    const res = await fetcher(`api/uploads/${encodeURIComponent(dbId)}`, { method: 'DELETE', headers: tokenHeaders(), ...(keepalive ? { keepalive: true } : {}) })
    return res.ok || res.status === 404
  } catch {
    return false
  }
}

/** A reload or a closed tab (pagehide) removes the upload that is not started yet, so that it does not hold one of the
 * booth's few upload slots until the gateway sweeps it. The function that stops listening. */
export function removeOnPageHide(target: EventTarget, pending: () => string | null, fetcher: typeof fetch = fetch): () => void {
  const onHide = () => {
    const db = pending()
    if (db) void deleteUpload(db, fetcher, true)
  }
  target.addEventListener('pagehide', onHide)
  return () => target.removeEventListener('pagehide', onHide)
}

/** only the fields of the form: the gateway refuses unknown settings, and keeps its own seed */
const runSettings = (s: RunSettingsT): RunSettingsT => ({
  models: s.models,
  categories: s.categories,
  styles: s.styles,
  difficulties: s.difficulties,
  n_samples: s.n_samples,
  // only when chosen: a gateway without --extra-system refuses the field's values
  ...(s.extra_systems?.length ? { extra_systems: s.extra_systems } : {}),
})

/* ---------- the form ---------- */

/** The list with the value added or removed, in the order of the gateway. */
export function toggle(list: readonly string[], value: string, allowed: readonly string[]): string[] {
  const next = new Set(list)
  if (next.has(value)) next.delete(value)
  else next.add(value)
  return allowed.filter((v) => next.has(v))
}

/** Whether the gateway runs the live mode: the models are then a single choice. */
export const liveMode = (settings: GatewaySettings | null) => settings?.council_server === true

export const SINGLE_MODEL_PROBLEM = 'Live mode: choose exactly one model'
export const LIVE_MODE_NOTE = 'Live mode: one model writes and judges (the paper’s council has three)'
/** jobs.COUNCIL_SIZE_ERROR: a two-model council was never run (the importer recomputes every decision) */
export const COUNCIL_SIZE_PROBLEM = 'One model or the full council of three'
/** jobs.EXTRA_COUNCIL_ERROR: a smaller system is benchmarked only after a run of the council of three */
export const EXTRA_COUNCIL_PROBLEM = 'A smaller system is evaluated only with the council of three'

/** What the gateway would refuse in the settings (RunSettings.validate), or null; singleModel: the live mode; allModels: the
 * models the gateway offers (in process, a council is one model or all of them). */
export function settingsProblem(s: RunSettingsT, singleModel = false, allModels = 3): string | null {
  const lists: [string, string[]][] = [
    ['model', s.models],
    ['category', s.categories],
    ['style', s.styles],
    ['difficulty', s.difficulties],
  ]
  const empty = lists.find(([, v]) => v.length === 0)
  if (empty) return `Choose at least one ${empty[0]}`
  if (singleModel) return s.models.length !== 1 ? SINGLE_MODEL_PROBLEM : null
  if (s.models.length !== 1 && s.models.length !== allModels) return COUNCIL_SIZE_PROBLEM
  return s.extra_systems?.length && s.models.length !== allModels ? EXTRA_COUNCIL_PROBLEM : null
}

/** The categories grouped by type (answerable, ambiguous, unanswerable), each in the order of the gateway. */
export function groupCategories(categories: readonly string[], kinds: Readonly<Record<string, Kind>>): { type: Kind; categories: string[] }[] {
  return TYPES.map((type) => ({ type, categories: categories.filter((c) => kinds[c] === type) })).filter((g) => g.categories.length > 0)
}

/** The selection with every one of group chosen (on) or none of it, in the order of the gateway: a category block's header. */
export function setGroup(selected: readonly string[], group: readonly string[], on: boolean, allowed: readonly string[]): string[] {
  return allowed.filter((c) => (group.includes(c) ? on : selected.includes(c)))
}

/** Every subcategory the gateway offers is chosen: what ABISS generates by default. */
export const isFullTaxonomy = (selected: readonly string[], allowed: readonly string[]) => allowed.length > 0 && allowed.every((c) => selected.includes(c))

/**
 * The full-taxonomy button: a click selects every subcategory and remembers the selection of before; a click on the
 * active button gives that selection back. Everything chosen by hand: nothing to give back, nothing changes.
 */
export function fullTaxonomyClick(selected: readonly string[], allowed: readonly string[], before: readonly string[] | null): { next: string[]; before: string[] | null } {
  if (!isFullTaxonomy(selected, allowed)) return { next: [...allowed], before: [...selected] }
  return before ? { next: allowed.filter((c) => before.includes(c)), before: null } : { next: [...selected], before: null }
}

/** Editing run.sh: the page is opened with ?operator=1, the gateway runs with --operator, and it took the token. */
export const operatorMode = (search: string, health: Health | null) => operatorRequested(search) && health?.operator === true && health?.operator_ok === true
