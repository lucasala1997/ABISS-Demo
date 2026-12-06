import { useMemo } from 'react'
import { z } from 'zod'
import { create } from 'zustand'
import { reloadDemoData, useDemoStore } from '../data/context'
import { operatorToken, tokenHeaders } from './operator'
import type { Selection } from '../data/questions'
import { UPLOADED, uploadedNamesInData } from './uploaded'

/*
 * The generation jobs of the gateway (python -m abiss_gateway): polled from GET /api/jobs every 3 s. Without a gateway
 * (a static server, the dev server alone) the request fails: the store stays empty and unavailable, the polls space out
 * quietly up to one a minute, and the GUI is the replay of v2.
 */

export const PHASES = ['queued', 'sending', 'starting', 'generating', 'validating', 'importing', 'benchmarking', 'ready', 'failed', 'cancelled'] as const
export type Phase = (typeof PHASES)[number]

/** The Job of the gateway (gateway/abiss_gateway/manager.py, serialised by server.job_json; times in epoch seconds). */
export const JobSchema = z.looseObject({
  id: z.string(),
  db_id: z.string(),
  phase: z.enum(PHASES),
  stage: z.number().int().nullable(),
  message: z.string(),
  created: z.number(),
  started: z.number().nullable(),
  finished: z.number().nullable(),
  settings: z.record(z.string(), z.unknown()),
  /** empty for a visitor: the gateway shows run.sh to the operator only */
  script: z.string(),
  connection_ok: z.boolean(),
  /** a collection (an upload of several databases, one job): their names, db_id being the collection's; absent or null
   * for one database */
  databases: z.array(z.string()).nullable().optional(),
  /** the name as the visitor typed it ("DataHealth_DBs"), db_id being its lowercase; absent or null for an older job */
  label: z.string().nullable().optional(),
  /** after the import of its questions the job benchmarks the three systems on them (gateway v4); absent for an older
   * gateway, whose jobs end at the import */
  benchmark: z.boolean().optional(),
  /** its questions are in the demo data (Generate and Validate, Results), also while it benchmarks or after a failed
   * benchmark */
  generation_imported: z.boolean().optional(),
  /** the checkpoints of its run at work are in the data: the last step they ended (-1 the candidates written, 0 to 10);
   * its candidates show on Generate and Validate while they are validated. Absent or null before (and on an older
   * gateway) */
  partial_stage: z.number().int().nullable().optional(),
})
export type Job = z.infer<typeof JobSchema>

export const POLL_MS = 3000
export const ABSENT_MAX_MS = 60_000

/** The jobs of a response body, or null when it is not a list of jobs. */
export function parseJobs(x: unknown): Job[] | null {
  const r = z.array(JobSchema).safeParse(x)
  return r.success ? r.data : null
}

/** GET /api/jobs: the jobs, or null when the gateway is absent (network error, HTTP error, a page, a body that is not jobs). */
export async function fetchJobs(fetcher: typeof fetch = fetch): Promise<Job[] | null> {
  try {
    const res = await fetcher('api/jobs', { cache: 'no-store', headers: { Accept: 'application/json', ...tokenHeaders() } })
    if (!res.ok || !(res.headers.get('Content-Type') ?? '').includes('application/json')) return null
    return parseJobs(JSON.parse(await res.text()))
  } catch {
    return null
  }
}

/** The gateway's message for an import whose run folder is gone from the pod (manager.RUN_GONE) */
const RUN_GONE = "The run's files are no longer on the pod"

const BUSY: Phase[] = ['queued', 'sending', 'starting', 'generating', 'validating', 'importing', 'benchmarking']
export const isBusy = (j: Job) => BUSY.includes(j.phase)
/** Whether the job's questions are in the data: ready, benchmarking, or failed or cancelled after its questions were
 * imported (the benchmark failed): the database can be explored on Generate and Validate and Results. */
export const questionsIn = (j: Job) =>
  j.phase === 'ready' || j.phase === 'benchmarking' || j.generation_imported === true || (isBusy(j) && j.partial_stage != null)
/** Every busy job can be cancelled, an import too (one whose download never gets through would else hold the queue) */
export const canCancel = (j: Job) => isBusy(j)

export type CardAction = 'cancel' | 'retry' | 'remove' | 'open'

/** The buttons of a job's card, in order. A ready database is removed by the operator only (the gateway answers 403 to a
 * visitor): plan-B databases must not be one click from gone. Open needs the database in the data (the card checks it). */
export function cardActions(j: Job, operator: boolean): CardAction[] {
  if (j.phase === 'benchmarking' || (isBusy(j) && j.partial_stage != null)) return ['cancel', 'open']
  if (canCancel(j)) return ['cancel']
  if (j.phase === 'failed' || j.phase === 'cancelled') return questionsIn(j) ? ['retry', 'remove', 'open'] : ['retry', 'remove']
  if (j.phase === 'ready') return operator ? ['remove', 'open'] : ['open']
  return []
}

/** The latest job of every database (a database that failed and was started again has two). */
export function latestByDb(jobs: Job[]): Record<string, Job> {
  const out: Record<string, Job> = {}
  for (const j of jobs) if (!out[j.db_id] || j.created >= out[j.db_id].created) out[j.db_id] = j
  return out
}

/** Where a job is, in a word or two: the note next to its database in the menu. */
export function jobNote(j: Job): string {
  switch (j.phase) {
    case 'queued':
      return 'queued'
    case 'sending':
    case 'starting':
      return 'starting'
    case 'generating':
      return 'writing'
    case 'validating':
      return j.stage !== null ? `stage ${j.stage}/10` : 'validating'
    case 'importing':
      return 'importing'
    case 'benchmarking':
      return 'benchmarking'
    case 'ready':
      return 'ready'
    case 'failed':
      return 'failed'
    case 'cancelled':
      return 'cancelled'
  }
}

export type StepState = 'done' | 'active' | 'todo' | 'failed'
export interface Step {
  key: string
  label: string
  state: StepState
}

const STEP_LABELS = ['Converted', 'Models ready', 'Candidates written', 'Validation', 'Import', 'Benchmark', 'Ready'] as const
/** The failures of the benchmark (manager.BENCH_FAILED, manager.DIALOGUE_IMPORT_FAILED): at the step Benchmark */
const BENCH_FAILURE = /^(Benchmark failed|Dialogue import failed)/

/** The step a job is at (0–6): conversion is done before a job exists; ready is past the last step. */
function stepOf(j: Job): number {
  switch (j.phase) {
    case 'queued':
    case 'sending':
    case 'starting':
      return 1
    case 'generating':
      return 2
    case 'validating':
      return 3
    case 'importing':
      return 4
    case 'benchmarking':
      return 5
    case 'ready':
      return 7
    case 'failed':
    case 'cancelled':
      // the gateway does not say where: the benchmark's own failures and a job with its questions in → benchmark, an
      // import error → import, a stage was seen → validation, started → writing
      if (BENCH_FAILURE.test(j.message) || j.generation_imported) return 5
      if (j.message.startsWith('Import failed') || j.message === RUN_GONE) return 4
      if (j.stage !== null) return 3
      return j.started !== null ? 2 : 1
  }
}

/** The stepper of the progress panel: converted → models ready → candidates written → validation stage n/10 → import →
 * benchmark → ready. A job without a benchmark (an older gateway, the live mode, no accepted question) has no step
 * Benchmark. */
export function steps(j: Job): Step[] {
  const at = stepOf(j)
  const stopped = j.phase === 'failed' || j.phase === 'cancelled'
  const all = STEP_LABELS.map((label, i) => {
    const state: StepState = i < at ? 'done' : i > at ? 'todo' : stopped ? 'failed' : j.phase === 'queued' ? 'todo' : 'active'
    const text = i === 3 && j.stage !== null && (state === 'active' || state === 'failed') ? `Validation stage ${j.stage}/10` : label
    return { key: STEP_LABELS[i], label: text, state }
  })
  const benchmarked = j.benchmark === true && !(j.phase === 'ready' && j.generation_imported !== true)
  return benchmarked || at === 5 ? all : all.filter((s) => s.key !== 'Benchmark')
}

/** Seconds of work of a job: from its start (in the queue, from its submit) to its end, or to now. */
export const elapsed = (j: Job, nowSec: number) => Math.max(0, (j.finished ?? nowSec) - (j.started ?? j.created))

export function formatElapsed(seconds: number): string {
  const s = Math.floor(seconds)
  const two = (n: number) => String(n).padStart(2, '0')
  const h = Math.floor(s / 3600)
  const m = Math.floor((s % 3600) / 60)
  return h > 0 ? `${h}:${two(m)}:${two(s % 60)}` : `${m}:${two(s % 60)}`
}

/** The chip next to the screen tabs: the databases at work, else those that failed, else those uploaded; null without jobs. */
export function chipText(jobs: Job[]): string | null {
  const latest = Object.values(latestByDb(jobs))
  if (latest.length === 0) return null
  // a collection's job counts each of its databases
  const count = (js: Job[]) => js.reduce((n, j) => n + (j.databases?.length || 1), 0)
  const busy = count(latest.filter(isBusy))
  if (busy > 0) return `${busy} ${busy === 1 ? 'database' : 'databases'} processing`
  const failed = latest.filter((j) => j.phase === 'failed').length
  if (failed > 0) return `${failed} failed`
  return `${count(latest)} uploaded`
}

/** The name a job is shown by: as the visitor typed it, else (an older job) its id. */
export const jobLabel = (j: Pick<Job, 'db_id' | 'label'>) => j.label || j.db_id

/** Where Open goes: Uploaded › the database, or the collection of a collection's job (the screen opens its first database). */
export const openTarget = (j: Pick<Job, 'db_id' | 'databases'>): Partial<Selection> =>
  j.databases?.length ? { collection: j.db_id } : { collection: UPLOADED, db: j.db_id }

/** The toast's words after the name in bold: "<db> is ready", "<collection>: 2 databases ready", and while the benchmark
 * runs "<db>: questions ready, benchmark running". */
export const toastText = (t: Pick<Toast, 'db_id' | 'databases' | 'label' | 'kind'>): { name: string; text: string } => {
  const name = t.label || t.db_id
  if (t.kind === 'candidates') return { name, text: ': first candidates written, validation running' }
  if (t.kind === 'questions') return { name, text: t.databases?.length ? `: questions of ${t.databases.length} databases ready, benchmark running` : ': questions ready, benchmark running' }
  return t.databases?.length ? { name, text: `: ${t.databases.length} databases ready` } : { name, text: ' is ready' }
}

/** The data of a job changes when it turns benchmarking (its questions are in) or ready */
const NEWS: Phase[] = ['benchmarking', 'ready']

/** The jobs seen earlier in this session in another phase and now benchmarking or ready (after a page load nothing is
 * "new"): each such change brings new data, and a toast. */
export function readyTransitions(seen: Readonly<Record<string, Phase>>, jobs: Job[]): Job[] {
  return jobs.filter((j) => NEWS.includes(j.phase) && seen[j.id] !== undefined && seen[j.id] !== j.phase)
}

/** The pending toast of a job in this phase: `<job id>:candidates`, `<job id>:questions` or `<job id>:ready` */
const pendingKey = (j: Job) => `${j.id}:${j.phase === 'benchmarking' ? 'questions' : j.phase === 'ready' ? 'ready' : 'candidates'}`
const kindOf = (j: Job): Toast['kind'] => (j.phase === 'benchmarking' ? 'questions' : j.phase === 'ready' ? 'ready' : 'candidates')

/** The wait before the next poll: 3 s while the gateway answers, doubling up to a minute while it does not. */
export const nextDelay = (prev: number, ok: boolean) => (ok ? POLL_MS : Math.min(ABSENT_MAX_MS, Math.max(POLL_MS, prev) * 2))

export interface PollerDeps {
  fetchJobs: () => Promise<Job[] | null>
  schedule: (fn: () => void, ms: number) => unknown
  cancel?: (handle: unknown) => void
  onUpdate: (available: boolean, jobs: Job[]) => void
}

/** One poll after the other (never two at once); tick() also polls at once, e.g. after a cancel. */
export function createPoller(deps: PollerDeps) {
  let delay = POLL_MS
  let handle: unknown = null
  let stopped = false
  let running: Promise<void> | null = null
  const tick = (): Promise<void> => {
    if (stopped) return Promise.resolve()
    if (running) return running
    if (handle !== null) deps.cancel?.(handle)
    handle = null
    running = (async () => {
      const jobs = await deps.fetchJobs()
      running = null
      if (stopped) return
      delay = nextDelay(delay, jobs !== null)
      deps.onUpdate(jobs !== null, jobs ?? [])
      handle = deps.schedule(() => void tick(), delay)
    })()
    return running
  }
  return {
    tick,
    stop: () => {
      stopped = true
      if (handle !== null) deps.cancel?.(handle)
      handle = null
    },
  }
}

/* ---------- the store ---------- */

export interface Toast {
  /** the job id and what is new: `<job id>:candidates` (validation running), `<job id>:questions` (benchmark running),
   * `<job id>:ready` */
  id: string
  /** candidates: the first candidates are in, being validated; questions: the questions are in, the dialogues follow;
   * ready: everything is in */
  kind?: 'candidates' | 'questions' | 'ready'
  db_id: string
  /** the databases of a collection's job */
  databases?: string[]
  /** the name as the visitor typed it */
  label?: string
}

interface JobsState {
  /** the gateway answered the last poll */
  available: boolean
  jobs: Job[]
  /** the last phase seen of every job in this session */
  seen: Record<string, Phase>
  /** the last partial_stage seen of every job in this session (the data change at each of its steps) */
  seenPartial: Record<string, number | null>
  /** the toasts (`<job id>:questions`, `<job id>:ready`) of the jobs that turned benchmarking or ready in this session,
   * waiting for their database to be in the data */
  pendingReady: string[]
  /** when the last reload for a ready database succeeded (ms), to space out the reloads while its import is not done */
  lastReloadOk: number | null
  toasts: Toast[]
  panelOpen: boolean
  /** an error of the last action of the panel (cancel, retry, remove), in one line */
  actionError: string | null
  setPanel(open: boolean): void
  closeToast(id: string): void
}

export const useJobsStore = create<JobsState>((set) => ({
  available: false,
  jobs: [],
  seen: {},
  seenPartial: {},
  pendingReady: [],
  lastReloadOk: null,
  toasts: [],
  panelOpen: false,
  actionError: null,
  setPanel: (panelOpen) => set({ panelOpen, actionError: null }),
  closeToast: (id) => set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),
}))

/** after a good reload that still lacks a ready database (its import is not done), the next one waits this long */
export const MISSING_RELOAD_MS = 15_000

function dataUploadedIds(): string[] {
  const r = useDemoStore.getState().result
  return r?.ok ? uploadedNamesInData(r.data) : []
}

export interface ApplyDeps {
  /** reloads the demo JSON; true when the new data is in */
  reload: () => Promise<boolean>
  /** the uploaded databases in the data on show */
  inData: () => string[]
  now: () => number
}

const defaultDeps: ApplyDeps = { reload: reloadDemoData, inData: dataUploadedIds, now: () => Date.now() }
let reloading = false

/**
 * A poll's answer into the store. The demo JSON is reloaded when a job turned ready in this session, or when a ready job's
 * database is not in the data (a page loaded before the import, a reload that failed: every poll tries again, and after a
 * good reload that still lacks it, every 15 s). The toast of a job that turned ready shows once its database is in the data.
 */
export async function applyJobs(available: boolean, jobs: Job[], deps: ApplyDeps = defaultDeps): Promise<void> {
  const s = useJobsStore.getState()
  if (!available) {
    useJobsStore.setState({ available, jobs: [] })
    return
  }
  const turned = readyTransitions(s.seen, jobs).map(pendingKey)
  // a run at work whose checkpoints moved on: new candidates or a new stage are in the data. The first time, a toast
  const stepped = jobs.filter((j) => isBusy(j) && j.phase !== 'benchmarking' && j.partial_stage != null && s.seen[j.id] !== undefined && (s.seenPartial[j.id] ?? null) !== j.partial_stage)
  const firstCandidates = stepped.filter((j) => (s.seenPartial[j.id] ?? null) === null).map(pendingKey)
  const live = new Set(jobs.map(pendingKey))
  const pendingReady = [...new Set([...s.pendingReady, ...turned, ...firstCandidates])].filter((key) => live.has(key))
  useJobsStore.setState({
    available,
    jobs,
    seen: Object.fromEntries(jobs.map((j) => [j.id, j.phase])),
    seenPartial: Object.fromEntries(jobs.map((j) => [j.id, j.partial_stage ?? null])),
    pendingReady,
  })

  const inData = new Set(deps.inData())
  const missing = jobs.some((j) => questionsIn(j) && !inData.has(j.db_id))
  const spaced = s.lastReloadOk === null || deps.now() - s.lastReloadOk >= MISSING_RELOAD_MS
  if (reloading || !(turned.length > 0 || stepped.length > 0 || (missing && spaced))) return
  reloading = true
  let ok: boolean
  try {
    ok = await deps.reload()
  } finally {
    reloading = false
  }
  if (!ok) return // no toast; the next poll tries again
  const after = new Set(deps.inData())
  useJobsStore.setState((st) => {
    const byKey = new Map(st.jobs.map((j) => [pendingKey(j), j]))
    const show = st.pendingReady.filter((key) => byKey.has(key) && after.has(byKey.get(key)!.db_id))
    // a job's newer toast replaces its older one (questions ready, then ready)
    const jobsShown = new Set(show.map((key) => byKey.get(key)!.id))
    return {
      lastReloadOk: deps.now(),
      pendingReady: st.pendingReady.filter((key) => !show.includes(key)),
      toasts: [...st.toasts.filter((t) => !show.includes(t.id) && !jobsShown.has(t.id.slice(0, t.id.lastIndexOf(':')))), ...show.map((key): Toast => {
        const j = byKey.get(key)!
        return { id: key, kind: kindOf(j), db_id: j.db_id, ...(j.label ? { label: j.label } : {}), ...(j.databases?.length ? { databases: j.databases } : {}) }
      })],
    }
  })
}

let poller: ReturnType<typeof createPoller> | null = null

/** Starts polling the gateway (once; App calls it); returns the stop. */
export function startJobPolling(): () => void {
  poller?.stop()
  const p = createPoller({
    fetchJobs: () => fetchJobs(),
    schedule: (fn, ms) => setTimeout(fn, ms),
    cancel: (h) => clearTimeout(h as ReturnType<typeof setTimeout>),
    onUpdate: (available, jobs) => void applyJobs(available, jobs),
  })
  poller = p
  void p.tick()
  return () => {
    p.stop()
    if (poller === p) poller = null
  }
}

/** Polls at once (after an action of the panel). */
export const refreshJobs = () => poller?.tick() ?? Promise.resolve()

async function errorOf(res: Response): Promise<string> {
  try {
    const body = await res.json()
    if (body && typeof body.error === 'string') return body.error
  } catch {
    // not JSON
  }
  return `The gateway answered ${res.status}`
}

/** A POST of the panel on a job: its error, if any, in one line; then a poll at once. */
async function postJob(j: Job, action: 'cancel' | 'retry', fetcher: typeof fetch, poll: () => Promise<void>, token: string | null): Promise<void> {
  try {
    const res = await fetcher(`api/jobs/${encodeURIComponent(j.id)}/${action}`, { method: 'POST', headers: tokenHeaders(token) })
    useJobsStore.setState({ actionError: res.ok ? null : await errorOf(res) })
  } catch {
    useJobsStore.setState({ actionError: 'The gateway cannot be reached' })
  }
  await poll()
}

/** POST /api/jobs/{id}/cancel */
export const cancelJob = (j: Job, fetcher: typeof fetch = fetch, poll = refreshJobs, token = operatorToken()) => postJob(j, 'cancel', fetcher, poll, token)

/** POST /api/jobs/{id}/retry: a failed or cancelled job again, same database and settings. A job that failed at its import
 * is imported again (the same job); any other runs again as a new job and the gateway drops the old one. */
export const retryJob = (j: Job, fetcher: typeof fetch = fetch, poll = refreshJobs, token = operatorToken()) => postJob(j, 'retry', fetcher, poll, token)

export interface RemoveDeps {
  fetcher: typeof fetch
  /** reloads the demo JSON */
  reload: () => Promise<unknown>
  /** polls the jobs */
  poll: () => Promise<void>
  token: string | null
}

/** DELETE /api/uploads/{db_id}: the database leaves the gateway and the demo data; the gateway drops its finished jobs. */
export async function removeUpload(dbId: string, deps: Partial<RemoveDeps> = {}): Promise<void> {
  const { fetcher = fetch, reload = reloadDemoData, poll = refreshJobs, token = operatorToken() } = deps
  try {
    const res = await fetcher(`api/uploads/${encodeURIComponent(dbId)}`, { method: 'DELETE', headers: tokenHeaders(token) })
    // 404: already gone (removed from another tab); its jobs can go too
    if (!res.ok && res.status !== 404) {
      useJobsStore.setState({ actionError: await errorOf(res) })
      return
    }
  } catch {
    useJobsStore.setState({ actionError: 'The gateway cannot be reached' })
    return
  }
  useJobsStore.setState({ actionError: null })
  await reload()
  await poll()
}

/** The jobs of the gateway and the latest of each database. */
export function useJobs(): { jobs: Job[]; byDb: Record<string, Job>; available: boolean } {
  const jobs = useJobsStore((s) => s.jobs)
  const available = useJobsStore((s) => s.available)
  return useMemo(() => ({ jobs, byDb: latestByDb(jobs), available }), [jobs, available])
}
