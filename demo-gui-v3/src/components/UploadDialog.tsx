import * as Dialog from '@radix-ui/react-dialog'
import { FileCode2, FileUp, KeyRound, Link2, Upload, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import {
  EXTENSIONS,
  cleanName,
  deleteUpload,
  removeOnPageHide,
  fileProblem,
  getHealth,
  getSettings,
  nameFromFile,
  operatorMode,
  operatorRequested,
  postJob,
  postKeys,
  postUpload,
  settingsProblem,
  liveMode,
  type GatewaySettings,
  type KeysSpec,
  type RunSettingsT,
  type SchemaKey,
  type SchemaTable,
  type UploadReport,
} from '../live/api'
import { keysEditable, keysOf, referenceTargets, schemaGroups, scriptToSend, setPrimaryKey, startGeneration } from '../live/dialog'
import { refreshJobs } from '../live/jobs'
import { askOperatorToken, setOperatorToken } from '../live/operator'
import { RunSettingsForm } from './RunSettingsForm'
import { cx } from './styles'
import { Eyebrow, Spinner, Tip } from './ui'

/*
 * "Bring your database": the visitor uploads a file, checks the schema the gateway read from it (keys inferred from the
 * column names are marked), sets the run and starts the generation. An upload that is not started (the file or the name
 * changed, the dialog closed) is removed from the gateway, so its name is free again.
 */

const btn = 'rounded-md border px-3 py-1.5 text-[0.85rem] font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50'
const primary = cx(btn, 'border-accent bg-accent text-surface hover:opacity-90')
const quiet = cx(btn, 'border-line text-ink-2 hover:border-line-strong hover:text-ink')

const formatSize = (bytes: number) => (bytes < 2 ** 20 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${(bytes / 2 ** 20).toFixed(1)} MB`)
const plural = (n: number, one: string) => `${n.toLocaleString('en')} ${n === 1 ? one : `${one}s`}`

function KeyBadge({ k }: { k: SchemaKey }) {
  const Icon = k.kind === 'primary' ? KeyRound : Link2
  const badge = (
    <span
      tabIndex={k.inferred ? 0 : undefined}
      className={cx(
        'inline-flex items-center gap-1 rounded-md border px-1.5 py-px font-mono text-[0.7rem] whitespace-nowrap',
        k.inferred ? 'border-accent bg-accent-soft text-accent' : 'border-line bg-surface-2 text-ink-2',
      )}
    >
      <Icon className="size-3" aria-hidden />
      <span className="sr-only">{k.kind === 'primary' ? 'primary key' : 'foreign key'}</span>
      {k.column}
      {k.references && ` → ${k.references.table}.${k.references.column}`}
      {k.inferred && <span className="sr-only">, inferred from column names</span>}
    </span>
  )
  return k.inferred ? <Tip content="inferred from column names">{badge}</Tip> : k.chosen ? <Tip content="chosen by you">{badge}</Tip> : badge
}

function TableRow({ t }: { t: SchemaTable }) {
  const columns = t.columns.map((c) => c.name).join(', ')
  return (
    <li className="flex flex-col gap-1 px-3 py-2">
      <div className="flex flex-wrap items-baseline gap-x-2">
        <span className="font-mono text-[0.85rem] font-semibold">{t.name}</span>
        <span className="text-[0.75rem] text-ink-3 tabular-nums">
          {plural(t.columns.length, 'column')} · {plural(t.rows, 'row')}
        </span>
      </div>
      <p className="truncate font-mono text-[0.72rem] text-ink-2" title={columns}>
        {columns}
      </p>
      {t.keys.length > 0 && (
        <div className="flex flex-wrap gap-1">
          {t.keys.map((k) => (
            <KeyBadge key={`${k.kind}:${k.column}:${k.references?.table ?? ''}`} k={k} />
          ))}
        </div>
      )}
    </li>
  )
}

/** CSV and Excel declare no keys: the gateway inferred them. The visitor confirms or corrects them before the run (POST
 * api/keys rebuilds the tables with them, after checking that they hold). */
function KeysEditor({ report, db, tables, onReport }: { report: UploadReport; db: string | null; tables: SchemaTable[]; onReport: (r: UploadReport) => void }) {
  const [open, setOpen] = useState(false)
  const [spec, setSpec] = useState<KeysSpec>(() => keysOf(tables))
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  useEffect(() => setSpec(keysOf(tables)), [tables])
  if (!open)
    return (
      <button className={cx(quiet, 'self-start')} onClick={() => setOpen(true)}>
        Check the keys
      </button>
    )
  const label = db ?? report.label ?? report.db_id
  return (
    <div role="group" aria-label={`Keys of ${label}`} className="flex flex-col gap-2 rounded-lg border border-accent/40 bg-accent-soft/30 p-2.5">
      <p className="text-[0.78rem] text-ink-2">These files declare no keys: the ones below were inferred from the column names and values. Confirm or correct them before starting.</p>
      <div className="flex max-h-60 flex-col gap-2 overflow-y-auto">
        {tables.map((t) => {
          const k = spec[t.name]
          const targets = referenceTargets(spec, t.name)
          return (
            <div key={t.name} className="flex flex-col gap-1">
              <label className="flex flex-wrap items-center gap-2 text-[0.8rem]">
                <span className="font-mono font-semibold">{t.name}</span>
                <span className="text-ink-3">primary key</span>
                <select aria-label={`Primary key of ${t.name}`} className="rounded border border-line bg-surface px-1 font-mono text-[0.78rem]" value={k.primary_key ?? ''} onChange={(e) => setSpec(setPrimaryKey(spec, t.name, e.target.value || null))}>
                  <option value="">none</option>
                  {t.columns.map((c) => (
                    <option key={c.name} value={c.name}>
                      {c.name}
                    </option>
                  ))}
                </select>
              </label>
              {targets.length > 0 && (
                <div className="flex flex-wrap gap-x-3 gap-y-1 pl-3 text-[0.75rem]">
                  {t.columns
                    .filter((c) => c.name !== k.primary_key)
                    .map((c) => {
                      const r = k.foreign_keys[c.name]
                      return (
                        <label key={c.name} className="flex items-center gap-1 font-mono">
                          {c.name} →
                          <select
                            aria-label={`${t.name}.${c.name} references`}
                            className="rounded border border-line bg-surface px-1"
                            value={r ? `${r.table}.${r.column}` : ''}
                            onChange={(e) => {
                              const fks = { ...k.foreign_keys }
                              const target = targets.find((x) => `${x.table}.${x.column}` === e.target.value)
                              if (target) fks[c.name] = target
                              else delete fks[c.name]
                              setSpec({ ...spec, [t.name]: { ...k, foreign_keys: fks } })
                            }}
                          >
                            <option value="">—</option>
                            {targets.map((x) => (
                              <option key={x.table} value={`${x.table}.${x.column}`}>
                                {x.table}.{x.column}
                              </option>
                            ))}
                          </select>
                        </label>
                      )
                    })}
                </div>
              )}
            </div>
          )
        })}
      </div>
      {error && (
        <p role="alert" className="text-[0.78rem] text-fail">
          {error}
        </p>
      )}
      <div className="flex justify-end gap-1.5">
        <button
          className={quiet}
          disabled={busy}
          onClick={() => {
            setOpen(false)
            setSpec(keysOf(tables))
            setError(null)
          }}
        >
          Cancel
        </button>
        <button
          className={primary}
          disabled={busy}
          onClick={async () => {
            setBusy(true)
            const r = await postKeys(report.upload_id, db, spec)
            setBusy(false)
            if (!r.ok) {
              setError(r.error)
              return
            }
            setError(null)
            setOpen(false)
            onReport(r.data)
          }}
        >
          Apply the keys
        </button>
      </div>
    </div>
  )
}

function SchemaList({ report, onReport }: { report: UploadReport; onReport: (r: UploadReport) => void }) {
  const groups = schemaGroups(report)
  if (report.collection)
    // a .zip of several databases: the collection, then the tables of each database
    return (
      <section className="flex flex-col gap-2" aria-label="Schema read from the file">
        <div className="flex items-baseline justify-between gap-2">
          <Eyebrow>Collection read from the file</Eyebrow>
          <span className="text-[0.75rem] text-ink-3">
            <span className="font-mono">{report.label ?? report.db_id}</span> · {plural(groups.length, 'database')}
          </span>
        </div>
        <div className="flex max-h-72 flex-col gap-2 overflow-y-auto">
          {groups.map((g) => (
            <section key={g.name} aria-label={`Database ${g.name}`} className="flex flex-col gap-1">
              <div className="flex items-baseline justify-between gap-2 px-0.5">
                <span className="font-mono text-[0.82rem] font-semibold">
                  {report.label ?? report.db_id} › {g.name}
                </span>
                <span className="text-[0.72rem] text-ink-3">
                  {g.format} · {plural(g.tables.length, 'table')}
                </span>
              </div>
              <ul className="flex flex-col divide-y divide-line rounded-lg border border-line bg-surface">
                {g.tables.map((t) => (
                  <TableRow key={t.name} t={t} />
                ))}
              </ul>
              {keysEditable(g.format) && <KeysEditor report={report} db={g.name} tables={g.tables} onReport={onReport} />}
              {g.warnings.map((w) => (
                <p key={w} className="text-[0.78rem] text-ambiguous">
                  {w}
                </p>
              ))}
            </section>
          ))}
        </div>
        {report.warnings.length > 0 && (
          <ul className="flex flex-col gap-0.5 text-[0.78rem] text-ambiguous">
            {report.warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        )}
      </section>
    )
  return (
    <section className="flex flex-col gap-2" aria-label="Schema read from the file">
      <div className="flex items-baseline justify-between gap-2">
        <Eyebrow>Schema read from the file</Eyebrow>
        <span className="text-[0.75rem] text-ink-3">
          {report.source_format} · {plural(report.tables.length, 'table')}
        </span>
      </div>
      <ul className="flex max-h-56 flex-col divide-y divide-line overflow-y-auto rounded-lg border border-line bg-surface">
        {report.tables.map((t) => (
          <TableRow key={t.name} t={t} />
        ))}
      </ul>
      {keysEditable(report.source_format) && <KeysEditor report={report} db={null} tables={report.tables} onReport={onReport} />}
      {report.warnings.length > 0 && (
        <ul className="flex flex-col gap-0.5 text-[0.78rem] text-ambiguous">
          {report.warnings.map((w) => (
            <li key={w}>{w}</li>
          ))}
        </ul>
      )}
    </section>
  )
}

function DropZone({ file, error, busy, disabled, onFile }: { file: File | null; error: string | null; busy: boolean; disabled: boolean; onFile: (f: File) => void }) {
  const [over, setOver] = useState(false)
  const off = disabled || busy
  return (
    <label
      onDragOver={(e) => {
        e.preventDefault()
        if (!off) setOver(true)
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault()
        setOver(false)
        const f = e.dataTransfer.files[0]
        if (f && !off) onFile(f)
      }}
      className={cx(
        'flex flex-col items-center gap-1.5 rounded-xl border-[1.5px] border-dashed p-5 text-center text-[0.88rem] transition-colors focus-within:border-accent',
        off ? 'cursor-not-allowed bg-surface-2 text-ink-3' : 'cursor-pointer bg-surface text-ink-2 hover:border-accent',
        over ? 'border-accent bg-accent-soft' : error ? 'border-fail/60' : 'border-line-strong',
      )}
    >
      <input
        type="file"
        className="sr-only"
        accept={EXTENSIONS.join(',')}
        disabled={off}
        onChange={(e) => {
          const f = e.target.files?.[0]
          if (f) onFile(f)
          e.target.value = '' // choosing the same file again is a change
        }}
      />
      {busy ? <Spinner className="size-5" /> : file ? <FileUp className="size-5 text-accent" aria-hidden /> : <Upload className="size-5" aria-hidden />}
      {file ? (
        <span>
          <span className="font-mono font-semibold text-ink">{file.name}</span> <span className="text-ink-3">{formatSize(file.size)}</span>
          {!busy && <span className="block text-[0.78rem] text-ink-3">Drop another file or click to change it</span>}
        </span>
      ) : (
        <span>
          <span className="font-medium text-ink">Drop a file here</span> or click to choose one
        </span>
      )}
      <span className="font-mono text-[0.75rem] text-ink-3">{EXTENSIONS.join(' ')}</span>
      {busy && <span className="text-[0.8rem]">Reading the file…</span>}
      {error && (
        <span role="alert" className="max-w-full truncate text-[0.82rem] font-medium text-fail" title={error}>
          {error}
        </span>
      )}
    </label>
  )
}

/** Next to Start in operator mode: the job will run the edited run.sh, not the generated one. */
export function EditedScriptMarker({ script }: { script: string | undefined }) {
  if (script === undefined) return null
  return (
    <span className="inline-flex items-center gap-1 rounded-md border border-ambiguous/50 bg-ambiguous-soft px-2 py-0.5 font-mono text-[0.75rem] text-ambiguous" title="Start sends the run.sh edited under Advanced">
      <FileCode2 className="size-3.5" aria-hidden />
      edited run.sh
    </span>
  )
}

/** The form of the dialog; mounted while the dialog is open, so every opening starts afresh. */
function UploadForm({ onDone }: { onDone: () => void }) {
  const [options, setOptions] = useState<GatewaySettings | null>(null)
  const [gatewayError, setGatewayError] = useState<string | null>(null)
  const [operator, setOperator] = useState(false)
  const [tokenRefused, setTokenRefused] = useState(false)
  const [file, setFile] = useState<File | null>(null)
  const [name, setName] = useState('')
  const [dropError, setDropError] = useState<string | null>(null)
  const [uploading, setUploading] = useState(false)
  const [report, setReport] = useState<UploadReport | null>(null)
  const [settings, setSettings] = useState<RunSettingsT | null>(null)
  const [editedScript, setEditedScript] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const [submitError, setSubmitError] = useState<string | null>(null)

  // the database of the upload not started yet; mounted: an upload that ends after the dialog closed is removed too;
  // starting: a start in flight when the dialog closes decides itself (removed only if it failed)
  const pending = useRef<string | null>(null)
  const mounted = useRef(true)
  const starting = useRef(false)
  useEffect(() => {
    mounted.current = true
    const ref = pending
    // a reload or a closed tab unmounts nothing: the page tells the gateway as it goes (a start in flight decides itself)
    const stopListening = removeOnPageHide(window, () => (starting.current ? null : ref.current))
    return () => {
      mounted.current = false
      stopListening()
      if (ref.current && !starting.current) void deleteUpload(ref.current)
    }
  }, [])
  const discard = () => {
    if (pending.current) void deleteUpload(pending.current)
    pending.current = null
    setReport(null)
    setEditedScript(null)
    setSubmitError(null)
  }

  useEffect(() => {
    let live = true
    void getSettings().then((r) => {
      if (!live) return
      if (r.ok) {
        setOptions(r.data)
        setSettings(r.data.defaults) // the seed stays out of the requests (api.runSettings)
      } else setGatewayError(r.error)
    })
    // api/health asks the pod: only when the page asks for operator mode. The token is asked once per session (I5); one
    // that the gateway did not take is forgotten, so that the next opening asks again
    if (operatorRequested(location.search)) {
      const token = askOperatorToken(location.search)
      void getHealth(fetch, token).then((r) => {
        if (!live) return
        const health = r.ok ? r.data : null
        setOperator(operatorMode(location.search, health))
        if (health?.operator && !health.operator_ok) {
          setOperatorToken(null)
          setTokenRefused(true)
        }
      })
    }
    return () => {
      live = false
    }
  }, [])

  const cleaned = cleanName(name)
  const chooseFile = (f: File) => {
    discard()
    setFile(f)
    setName(nameFromFile(f.name))
    setDropError(fileProblem(f, options?.max_upload_mb))
  }
  const changeName = (v: string) => {
    if (report) discard()
    setName(v)
    setDropError(file ? fileProblem(file, options?.max_upload_mb) : null)
  }

  const read = async () => {
    if (!file || !cleaned.ok) return
    setUploading(true)
    setDropError(null)
    // the name as typed (its case kept on screen); the gateway makes the id from it
    const r = await postUpload(file, cleaned.label)
    if (!mounted.current) {
      if (r.ok) void deleteUpload(r.data.db_id)
      return
    }
    setUploading(false)
    if (!r.ok) {
      setDropError(r.error)
      return
    }
    pending.current = r.data.db_id
    setReport(r.data)
  }

  const start = async () => {
    if (!report || !settings) return
    setSubmitting(true)
    setSubmitError(null)
    starting.current = true
    const r = await startGeneration({
      post: () => postJob(report.upload_id, settings, scriptToSend(operator, editedScript)),
      mounted: () => mounted.current,
      refresh: () => void refreshJobs(),
      discard: () => {
        if (pending.current) void deleteUpload(pending.current)
      },
    })
    starting.current = false
    if (r.ok) pending.current = null // the job owns the upload now
    if (!mounted.current) return
    setSubmitting(false)
    if (!r.ok) {
      setSubmitError(r.error)
      return
    }
    onDone()
  }

  const canRead = !!file && cleaned.ok && !uploading && !fileProblem(file, options?.max_upload_mb) && !report && !!options
  const canStart = !!report && !!settings && !settingsProblem(settings, liveMode(options), options?.models.length) && !submitting

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-col gap-1.5">
        <DropZone file={file} error={gatewayError ?? dropError} busy={uploading} disabled={!options} onFile={chooseFile} />
        <p className="text-[0.78rem] text-ink-3">Please upload only data you may share; uploads are removed at the end of the day. A .zip of several databases (one folder or file each, as BIRD and Spider) becomes a collection under the name below.</p>
        {tokenRefused && <p className="text-[0.78rem] text-fail">The operator token was not accepted: close and open the dialog again to enter it.</p>}
      </div>

      <div className="flex flex-col gap-1">
        <div className="flex flex-wrap items-end gap-2">
          <label className="flex min-w-0 flex-1 flex-col gap-1 text-[0.8rem] font-medium text-ink-2">
            Database name
            <input
              className="rounded-md border border-line bg-surface px-2.5 py-1.5 font-mono text-[0.88rem] text-ink focus:border-accent"
              value={name}
              placeholder="my_database"
              spellCheck={false}
              autoComplete="off"
              disabled={uploading}
              onChange={(e) => changeName(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && canRead && void read()}
            />
          </label>
          {!report && (
            <button type="button" className={primary} disabled={!canRead} onClick={() => void read()}>
              Read the file
            </button>
          )}
        </div>
        {name !== '' && !cleaned.ok && <p className="text-[0.78rem] text-fail">{cleaned.error}</p>}
        {cleaned.ok && cleaned.label !== name && (
          <p className="text-[0.78rem] text-ink-3">
            Saved as <span className="font-mono">{cleaned.label}</span>
          </p>
        )}
      </div>

      {report && (
        <>
          <SchemaList report={report} onReport={setReport} />
          {options && settings && (
            <section className="border-t border-line pt-4" aria-label="Run settings">
              <RunSettingsForm
                options={options}
                value={settings}
                onChange={setSettings}
                uploadId={report.upload_id}
                operator={operator}
                editedScript={editedScript}
                onEditScript={setEditedScript}
                databases={report.databases?.length ?? 1}
              />
            </section>
          )}
          <div className="flex flex-wrap items-center justify-end gap-2 border-t border-line pt-3">
            {submitError && (
              <p role="alert" className="mr-auto min-w-0 truncate text-[0.82rem] text-fail" title={submitError}>
                {submitError}
              </p>
            )}
            <EditedScriptMarker script={scriptToSend(operator, editedScript)} />
            <Dialog.Close asChild>
              <button type="button" className={quiet}>
                Cancel
              </button>
            </Dialog.Close>
            <button type="button" className={primary} disabled={!canStart} onClick={() => void start()}>
              {submitting ? 'Starting…' : 'Start generation'}
            </button>
          </div>
        </>
      )}
    </div>
  )
}

export function UploadDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  return (
    <Dialog.Root open={open} onOpenChange={(o) => !o && onClose()}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-black/25" />
        <Dialog.Content className="fixed top-1/2 left-1/2 z-50 flex max-h-[calc(100vh-2rem)] w-[min(680px,calc(100vw-2rem))] -translate-x-1/2 -translate-y-1/2 flex-col gap-4 overflow-y-auto rounded-2xl border border-line bg-bg p-5 shadow-2xl">
          <div className="flex items-start justify-between gap-2">
            <div>
              <Dialog.Title className="text-lg font-semibold">Bring your database</Dialog.Title>
              <Dialog.Description className="text-[0.85rem] text-ink-2">ABISS reads its schema and data, then writes and validates questions on it.</Dialog.Description>
            </div>
            <Dialog.Close aria-label="Close" className="grid size-8 flex-none place-items-center rounded-md hover:bg-surface-2">
              <X className="size-4" />
            </Dialog.Close>
          </div>
          <UploadForm onDone={onClose} />
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  )
}
