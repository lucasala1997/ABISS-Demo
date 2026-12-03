import { CircleAlert, Database } from 'lucide-react'
import { chipText, isBusy, latestByDb, useJobs, useJobsStore, type Job } from '../live/jobs'
import { cx } from './styles'
import { Spinner } from './ui'

/** Next to the screen tabs: how many uploaded databases are being processed; opens the progress panel. Nothing without jobs. */
export function JobChip() {
  const { jobs, available } = useJobs()
  const open = useJobsStore((s) => s.panelOpen)
  const setPanel = useJobsStore((s) => s.setPanel)
  return <JobChipView jobs={jobs} available={available} open={open} onToggle={() => setPanel(!open)} />
}

export function JobChipView({ jobs, available, open, onToggle }: { jobs: Job[]; available: boolean; open: boolean; onToggle: () => void }) {
  const text = chipText(jobs)
  if (!available || text === null) return null
  const latest = Object.values(latestByDb(jobs))
  const busy = latest.some(isBusy)
  const failed = !busy && latest.some((j) => j.phase === 'failed')
  return (
    <button
      onClick={onToggle}
      aria-expanded={open}
      aria-haspopup="dialog"
      className={cx(
        'mx-1 flex items-center gap-2 rounded-full border px-3 py-1.5 text-left text-[0.8rem] font-medium transition-colors',
        failed ? 'border-fail/50 bg-fail-soft text-fail hover:border-fail' : 'border-line-strong bg-surface text-ink-2 hover:border-accent hover:text-ink',
        open && 'border-accent ring-[3px] ring-accent-soft',
      )}
    >
      {busy ? <Spinner /> : failed ? <CircleAlert className="size-3.5" aria-hidden /> : <Database className="size-3.5 text-ink-3" aria-hidden />}
      <span>{text}</span>
    </button>
  )
}
