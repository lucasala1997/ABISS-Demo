import * as Dialog from '@radix-ui/react-dialog'
import { Check, CircleCheck, X } from 'lucide-react'
import { AnimatePresence, motion } from 'motion/react'
import { useEffect, useState } from 'react'
import { useLocation } from 'wouter'
import { useData } from '../data/context'
import { cancelJob, cardActions, elapsed, formatElapsed, isBusy, jobLabel, openTarget, removeUpload, retryJob, steps, toastText, useJobs, useJobsStore, type Job, type Step } from '../live/jobs'
import { uploadedNamesInData } from '../live/uploaded'
import { operatorRequested, operatorToken } from '../live/operator'
import { useApp } from '../state/app'
import { cx } from './styles'
import { Eyebrow, Spinner } from './ui'

/** Seconds since the epoch, every second while mounted. */
function useNow(): number {
  const [now, setNow] = useState(() => Date.now() / 1000)
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now() / 1000), 1000)
    return () => clearInterval(t)
  }, [])
  return now
}

/** Generate & Validate on an uploaded database, or on an uploaded collection (its first database). */
function useOpenUploaded() {
  const [, navigate] = useLocation()
  const setSelection = useApp((s) => s.setSelection)
  return (j: Pick<Job, 'db_id' | 'databases'>) => {
    setSelection(openTarget(j))
    useJobsStore.getState().setPanel(false)
    navigate('/generate')
  }
}

function StepRow({ step }: { step: Step }) {
  return (
    <li className={cx('flex items-center gap-2.5 text-[0.85rem]', step.state === 'todo' ? 'text-ink-3' : step.state === 'failed' ? 'font-medium text-fail' : 'text-ink')}>
      <span className="grid size-4.5 flex-none place-items-center" aria-hidden>
        {step.state === 'done' && (
          <span className="grid size-4 place-items-center rounded-full bg-ink text-surface">
            <Check className="size-2.5" strokeWidth={3} />
          </span>
        )}
        {step.state === 'active' && <Spinner className="size-3.5" />}
        {step.state === 'todo' && <span className="size-3 rounded-full border-[1.5px] border-line-strong" />}
        {step.state === 'failed' && (
          <span className="grid size-4 place-items-center rounded-full bg-fail text-surface">
            <X className="size-2.5" strokeWidth={3} />
          </span>
        )}
      </span>
      <span>{step.label}</span>
      <span className="sr-only">({step.state})</span>
    </li>
  )
}

const btn = 'rounded-md border px-2.5 py-1 text-[0.8rem] font-medium transition-colors'
const quiet = cx(btn, 'border-line text-ink-2 hover:border-line-strong hover:text-ink')
const primary = cx(btn, 'border-accent bg-accent text-surface hover:opacity-90')
const danger = cx(btn, 'border-fail bg-fail text-surface hover:opacity-90')

/** The question of the confirm step of Cancel and Remove (I4): one click never stops a run nor deletes a database. */
const CONFIRM = {
  cancel: { question: 'Stop this run on the GPUs?', yes: 'Yes, cancel' },
  remove: { question: 'Remove this database, its questions and its download?', yes: 'Yes, remove' },
  removeCollection: { question: 'Remove this collection, its databases, their questions and the downloads?', yes: 'Yes, remove' },
} as const

/** Removing a ready database is the operator's (the gateway checks the token): ?operator=1 and a token in the session. */
const isOperatorPage = () => operatorRequested(location.search) && operatorToken() !== null

function JobCard({ job, now, inData }: { job: Job; now: number; inData: boolean }) {
  const openUploaded = useOpenUploaded()
  const [pending, setPending] = useState(false)
  const act = (f: () => Promise<void>) => async () => {
    setPending(true)
    try {
      await f()
    } finally {
      setPending(false)
    }
  }
  const [confirm, setConfirm] = useState<'cancel' | 'remove' | null>(null)
  const waiting = job.phase === 'queued'
  const actions = cardActions(job, isOperatorPage())
  const collection = !!job.databases?.length
  const ask = confirm === 'remove' && collection ? CONFIRM.removeCollection : confirm ? CONFIRM[confirm] : null
  return (
    <section className={cx('flex flex-col gap-3 rounded-xl border bg-surface p-3.5 shadow-card', job.phase === 'failed' ? 'border-fail/50' : 'border-line')} aria-label={`${collection ? 'Collection' : 'Database'} ${jobLabel(job)}`}>
      <div className="flex items-baseline justify-between gap-3">
        <span className="min-w-0 truncate font-mono text-[0.92rem] font-semibold">{jobLabel(job)}</span>
        <span className="flex-none text-[0.78rem] text-ink-3 tabular-nums">
          {waiting ? 'waiting' : 'elapsed'} {formatElapsed(elapsed(job, now))}
        </span>
      </div>
      {collection && (
        <p className="-mt-2 truncate text-[0.78rem] text-ink-3" title={job.databases!.join(', ')}>
          {job.databases!.length} databases, one run: <span className="font-mono">{job.databases!.join(', ')}</span>
        </p>
      )}
      {waiting && <p className="text-[0.85rem] text-ink-2">Queued: one database at a time runs on the GPUs.</p>}
      <ol className="flex flex-col gap-1.5">
        {steps(job).map((s) => (
          <StepRow key={s.key} step={s} />
        ))}
      </ol>
      {/* M3: what the job is doing now, under the stepper (the council server starting, a model loading) */}
      {isBusy(job) && !waiting && job.message && <p className="text-[0.82rem] text-ink-2">{job.message}</p>}
      {job.phase === 'failed' && (
        <p className="truncate text-[0.82rem] text-fail" title={job.message}>
          {job.message || 'The run failed.'}
        </p>
      )}
      {job.phase === 'cancelled' && <p className="text-[0.82rem] text-ink-3">Cancelled.</p>}
      {!job.connection_ok && isBusy(job) && <p className="text-[0.82rem] text-ambiguous">Connection lost, retrying…</p>}
      {confirm ? (
        <div className="flex flex-wrap items-center justify-end gap-1.5" role="group" aria-label="Confirm">
          <span className="mr-auto text-[0.82rem] text-ink">{ask!.question}</span>
          <button className={quiet} disabled={pending} onClick={() => setConfirm(null)}>
            Keep
          </button>
          <button
            className={danger}
            disabled={pending}
            onClick={act(async () => {
              setConfirm(null)
              await (confirm === 'cancel' ? cancelJob(job) : removeUpload(job.db_id))
            })}
          >
            {ask!.yes}
          </button>
        </div>
      ) : (
        <div className="flex flex-wrap justify-end gap-1.5">
          {actions.includes('cancel') && (
            <button className={quiet} disabled={pending} onClick={() => setConfirm('cancel')}>
              Cancel
            </button>
          )}
          {actions.includes('retry') && (
            <button className={quiet} disabled={pending} onClick={act(() => retryJob(job))}>
              Retry
            </button>
          )}
          {actions.includes('remove') && (
            <button className={quiet} disabled={pending} onClick={() => setConfirm('remove')}>
              Remove
            </button>
          )}
          {actions.includes('open') && inData && (
            <button className={primary} onClick={() => openUploaded(job)}>
              Open
            </button>
          )}
        </div>
      )}
    </section>
  )
}

/** The progress of the uploaded databases: one card per database (its latest job), with the stepper of the spec. */
export function JobPanel() {
  const d = useData()
  const { byDb } = useJobs()
  const open = useJobsStore((s) => s.panelOpen)
  const setPanel = useJobsStore((s) => s.setPanel)
  const error = useJobsStore((s) => s.actionError)
  const inData = new Set(uploadedNamesInData(d))
  const latest = Object.values(byDb).sort((a, b) => b.created - a.created)
  return (
    <Dialog.Root open={open} onOpenChange={setPanel} modal={false}>
      <Dialog.Portal>
        <Dialog.Content
          onInteractOutside={(e) => e.preventDefault()}
          className="fixed top-4 right-4 z-40 flex max-h-[calc(100vh-2rem)] w-[min(24rem,calc(100vw-2rem))] flex-col gap-3 overflow-y-auto rounded-2xl border border-line bg-bg p-4 shadow-2xl"
        >
          <div className="flex items-start justify-between gap-2">
            <div>
              <Eyebrow>Uploaded databases</Eyebrow>
              <Dialog.Title className="mt-0.5 text-[1.05rem] font-semibold">Benchmarks in the making</Dialog.Title>
              <Dialog.Description className="text-[0.8rem] leading-snug text-ink-2">The demo stays usable meanwhile. A database can be chosen in the sentence when it is ready.</Dialog.Description>
            </div>
            <Dialog.Close aria-label="Close" className="grid size-8 flex-none place-items-center rounded-md hover:bg-surface-2">
              <X className="size-4" />
            </Dialog.Close>
          </div>
          {error && <p className="rounded-md border border-fail/40 bg-fail-soft px-2.5 py-1.5 text-[0.82rem] text-fail">{error}</p>}
          {open && <JobCards jobs={latest} inData={inData} />}
          {latest.length === 0 && <p className="text-[0.85rem] text-ink-3">No uploaded database.</p>}
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  )
}

/** the cards, with a clock that ticks only while the panel is open */
function JobCards({ jobs, inData }: { jobs: Job[]; inData: Set<string> }) {
  const now = useNow()
  return jobs.map((j) => <JobCard key={j.id} job={j} now={now} inData={inData.has(j.db_id)} />)
}

/** "<db> is ready · Open" ("<collection>: 2 databases ready · Open"): the toast of a job that has finished; Open goes to
 * Generate & Validate on it. */
export function ReadyToasts() {
  const toasts = useJobsStore((s) => s.toasts)
  const close = useJobsStore((s) => s.closeToast)
  const present = useApp((s) => s.present)
  const openUploaded = useOpenUploaded()
  const toast = toasts.at(-1)
  useEffect(() => {
    if (!toast) return
    const t = setTimeout(() => close(toast.id), 20_000)
    return () => clearTimeout(t)
  }, [toast, close])
  return (
    // above the replay bar of the screens (sticky at the bottom, about 53 px high): the toast never covers its Live button
    <div className={cx('pointer-events-none fixed right-6 z-50 flex flex-col items-end gap-2', present ? 'bottom-24' : 'bottom-20')} role="status" aria-live="polite">
      <AnimatePresence>
        {toast && (
          <motion.div
            key={toast.id}
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 8 }}
            transition={{ duration: 0.25 }}
            className="pointer-events-auto flex items-center gap-3 rounded-xl border border-answerable/40 bg-surface py-2 pr-2 pl-3.5 text-[0.9rem] shadow-2xl"
          >
            <CircleCheck className="size-4 text-answerable" aria-hidden />
            <span>
              <span className="font-mono font-semibold">{toastText(toast).name}</span>
              {toastText(toast).text}
            </span>
            <span className="text-ink-3" aria-hidden>
              ·
            </span>
            <button
              className="rounded-md px-2 py-0.5 font-semibold text-accent hover:bg-accent-soft"
              onClick={() => {
                close(toast.id)
                openUploaded(toast)
              }}
            >
              Open
            </button>
            <button aria-label="Close" className="grid size-7 place-items-center rounded-md text-ink-3 hover:bg-surface-2" onClick={() => close(toast.id)}>
              <X className="size-3.5" />
            </button>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
