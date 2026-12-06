import { CheckCheck, ChevronRight, Layers } from 'lucide-react'
import { useEffect, useState } from 'react'
import {
  fullTaxonomyClick,
  groupCategories,
  isFullTaxonomy,
  LIVE_MODE_NOTE,
  liveMode,
  postScript,
  setGroup,
  settingsProblem,
  toggle,
  type GatewaySettings,
  type RunSettingsT,
  type ScriptPreview,
} from '../live/api'
import { countLine, scriptEditor } from '../live/dialog'
import { useData } from '../data/context'
import { abissName, pickerGroups, typeLabel } from '../data/selectors'
import { cx, TYPE_STYLE } from './styles'
import { Eyebrow, Spinner, TypeChip } from './ui'

/* The settings of the run of an uploaded database: what the writers write (models, subcategories, styles, difficulties,
 * samples), the count of the questions they write, and the generated run.sh (editable in operator mode only). */

const COUNT_DEBOUNCE_MS = 250

/** compact: the subcategory chips, several to a row inside their category block */
function Check({ checked, onChange, children, mono, compact }: { checked: boolean; onChange: () => void; children: React.ReactNode; mono?: boolean; compact?: boolean }) {
  return (
    <label
      className={cx(
        'inline-flex cursor-pointer items-center rounded-md border transition-colors select-none',
        compact ? 'gap-1 px-1.5 py-0.5 text-[0.78rem]' : 'gap-1.5 px-2 py-1 text-[0.8rem]',
        checked ? 'border-accent bg-accent-soft text-ink' : 'border-line text-ink-2 hover:border-line-strong',
        mono && 'font-mono text-[0.75rem]',
      )}
    >
      <input type="checkbox" className="size-3.5 accent-[var(--accent)]" checked={checked} onChange={onChange} />
      {children}
    </label>
  )
}

function Group({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <fieldset className="flex flex-col gap-1.5">
      <legend className="mb-1.5">
        <Eyebrow>{title}</Eyebrow>
      </legend>
      {children}
    </fieldset>
  )
}

/**
 * The subcategories, one block per category (the grammar of TaxonomyTree: the category on the left, its subcategories on
 * the right, never flowing into the next one), under the full-taxonomy button: ABISS generates all of them by default.
 * A click on the active button gives back the selection of before it (none when everything was chosen by hand).
 */
export function SubcategoryPicker({
  categories,
  kinds,
  value,
  onChange,
}: {
  categories: string[]
  kinds: GatewaySettings['category_kinds']
  value: string[]
  onChange: (next: string[]) => void
}) {
  const d = useData()
  const [before, setBefore] = useState<string[] | null>(null)
  const full = isFullTaxonomy(value, categories)
  const change = (next: string[]) => {
    setBefore(null)
    onChange(next)
  }
  const clickFull = () => {
    const r = fullTaxonomyClick(value, categories, before)
    setBefore(r.before)
    onChange(r.next)
  }
  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <button
          type="button"
          aria-pressed={full}
          onClick={clickFull}
          className={cx(
            'inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-[0.8rem] font-semibold transition-colors',
            full ? 'border-accent bg-accent-soft text-accent' : 'border-line-strong bg-surface text-ink hover:border-accent hover:text-accent',
          )}
        >
          {full ? <CheckCheck className="size-3.5" aria-hidden /> : <Layers className="size-3.5" aria-hidden />}
          Full taxonomy · ABISS default
        </button>
        <span className="text-[0.78rem] text-ink-3">{`ABISS generates all ${categories.length} subcategories by default; pick fewer for a quicker run`}</span>
      </div>
      <div className="overflow-hidden rounded-lg border border-line">
        {groupCategories(categories, kinds).map((g, i) => {
          const st = TYPE_STYLE[g.type]
          const chosen = g.categories.filter((c) => value.includes(c)).length
          const all = chosen === g.categories.length
          const label = typeLabel(d, g.type)
          return (
            <div key={g.type} role="group" aria-label={`${label} subcategories`} className={cx('grid sm:grid-cols-[8.25rem_minmax(0,1fr)]', i > 0 && 'border-t border-line')}>
              <div className={cx('flex items-center gap-2 border-l-4 px-2.5 py-1.5 whitespace-nowrap sm:flex-col sm:items-start sm:justify-center sm:gap-1', st.border, st.bg)}>
                <TypeChip type={g.type} size="sm" />
                <span className="flex items-center gap-2 text-[0.72rem] text-ink-2">
                  <span className="tabular-nums">{`${chosen} of ${g.categories.length}`}</span>
                  <button
                    type="button"
                    aria-label={all ? `Clear the ${label} subcategories` : `Select all ${label} subcategories`}
                    onClick={() => change(setGroup(value, g.categories, !all, categories))}
                    className="rounded px-1 py-0.5 font-medium text-accent hover:underline"
                  >
                    {all ? 'none' : 'all'}
                  </button>
                </span>
              </div>
              <div className="flex flex-wrap content-center items-center gap-x-3 gap-y-1.5 px-2 py-1.5">
                {pickerGroups(d, g.categories, g.type).map((grp) => (
                  <div key={grp.keys[0]} role={grp.label ? 'group' : undefined} aria-label={grp.label ?? undefined} className="flex flex-wrap items-center gap-1">
                    {grp.label && <span className="text-[0.72rem] font-medium text-ink-2">{grp.label}:</span>}
                    {grp.keys.map((c) => (
                      <Check key={c} compact checked={value.includes(c)} onChange={() => change(toggle(value, c, categories))}>
                        {abissName(d, c)}
                      </Check>
                    ))}
                  </div>
                ))}
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}

/** The questions the settings write, and run.sh, from the gateway: debounced, the last answer wins. */
function usePreview(uploadId: string, value: RunSettingsT, problem: string | null) {
  const [state, setState] = useState<{ preview: ScriptPreview | null; error: string | null; loading: boolean }>({ preview: null, error: null, loading: true })
  useEffect(() => {
    if (problem) return
    let live = true
    setState((s) => ({ ...s, loading: true }))
    const t = setTimeout(async () => {
      const r = await postScript(uploadId, value)
      if (!live) return
      setState((s) => (r.ok ? { preview: r.data, error: null, loading: false } : { preview: s.preview, error: r.error, loading: false }))
    }, COUNT_DEBOUNCE_MS)
    return () => {
      live = false
      clearTimeout(t)
    }
  }, [uploadId, value, problem])
  return state
}

/** The models: checkboxes for the in-process council; a single choice in the live mode (gateway --council-server), where
 * the one model behind the resident server writes and judges. */
export function ModelChoice({ models, value, single, onChange }: { models: string[]; value: string[]; single: boolean; onChange: (next: string[]) => void }) {
  if (!single)
    return (
      <div className="flex flex-wrap gap-1.5">
        {models.map((m) => (
          <Check key={m} mono checked={value.includes(m)} onChange={() => onChange(toggle(value, m, models))}>
            {m}
          </Check>
        ))}
      </div>
    )
  return (
    <div className="flex flex-col gap-1.5">
      <div role="radiogroup" aria-label="Model" className="inline-flex flex-wrap gap-1 self-start rounded-lg bg-surface-2 p-1">
        {models.map((m) => (
          <button
            key={m}
            type="button"
            role="radio"
            aria-checked={value.length === 1 && value[0] === m}
            onClick={() => onChange([m])}
            className={cx(
              'rounded-md px-2.5 py-0.5 font-mono text-[0.75rem] font-medium',
              value.length === 1 && value[0] === m ? 'bg-surface text-ink shadow-card' : 'text-ink-2 hover:text-ink',
            )}
          >
            {m}
          </button>
        ))}
      </div>
      <p className="text-[0.78rem] text-ink-3">{LIVE_MODE_NOTE}</p>
    </div>
  )
}

/** "≈ 12 candidates (18 questions: …) before validation": the candidates are what the Results tile will count. */
export function CountLine({ preview, loading, databases = 1 }: { preview: ScriptPreview; loading: boolean; databases?: number }) {
  return (
    <>
      <span className="font-semibold tabular-nums">{countLine(preview, databases)}</span>
      <span className="text-ink-3">before validation</span>
      {loading && <Spinner className="size-3" />}
    </>
  )
}

/** run.sh in operator mode: editable once the generated script has arrived (an edit never starts from an empty buffer). */
export function ScriptEditor({ generated, edited, onEdit }: { generated: string | null; edited: string | null; onEdit: (script: string | null) => void }) {
  const { value, disabled } = scriptEditor(generated, edited)
  return (
    <label className="flex flex-col gap-1 text-[0.78rem] text-ink-2">
      <span>
        run.sh (operator mode: the edited script runs as is)
        {edited !== null && (
          <button type="button" className="ml-2 text-accent hover:underline" onClick={() => onEdit(null)}>
            Undo edits
          </button>
        )}
        {disabled && <span className="ml-2 text-ink-3">Loading run.sh…</span>}
      </span>
      <textarea
        aria-label="run.sh"
        className="h-64 w-full resize-y rounded-lg border border-line bg-surface p-2.5 font-mono text-[0.72rem] leading-snug text-ink disabled:cursor-wait disabled:bg-surface-2"
        spellCheck={false}
        disabled={disabled}
        value={value}
        onChange={(e) => onEdit(e.target.value === generated ? null : e.target.value)}
      />
    </label>
  )
}

export function RunSettingsForm({
  options,
  value,
  onChange,
  uploadId,
  operator,
  editedScript,
  onEditScript,
  databases = 1,
}: {
  options: GatewaySettings
  value: RunSettingsT
  onChange: (next: RunSettingsT) => void
  uploadId: string
  /** ?operator=1 and a gateway started with --operator: run.sh can be edited */
  operator: boolean
  /** the operator's run.sh, null while it is the generated one */
  editedScript: string | null
  onEditScript: (script: string | null) => void
  /** the databases of the upload (a collection has several; the gateway counts the candidates of all) */
  databases?: number
}) {
  const single = liveMode(options)
  const problem = settingsProblem(value, single, options.models.length)
  const { preview, error, loading } = usePreview(uploadId, value, problem)
  const [advanced, setAdvanced] = useState(false)
  const flip = (key: 'models' | 'categories' | 'styles' | 'difficulties', v: string) => onChange({ ...value, [key]: toggle(value[key], v, options[key]) })
  const [lo, hi] = options.n_samples_range
  const samples = Array.from({ length: hi - lo + 1 }, (_, i) => lo + i)

  return (
    <div className="flex flex-col gap-4">
      <Group title="Models">
        <ModelChoice models={options.models} value={value.models} single={single} onChange={(models) => onChange({ ...value, models })} />
      </Group>

      {!!options.extra_systems?.length && !single && (
        <Group title="Systems under test">
          <p className="text-[0.8rem] text-ink-2">The three models above, and if you like a smaller one (it never writes or judges):</p>
          <div className="flex flex-wrap gap-1.5">
            {options.extra_systems.map((m) => (
              <Check key={m} mono checked={value.extra_systems?.includes(m) ?? false} onChange={() => onChange({ ...value, extra_systems: toggle(value.extra_systems ?? [], m, options.extra_systems ?? []) })}>
                {m}
              </Check>
            ))}
          </div>
        </Group>
      )}

      <Group title="Subcategories">
        <SubcategoryPicker categories={options.categories} kinds={options.category_kinds} value={value.categories} onChange={(categories) => onChange({ ...value, categories })} />
      </Group>

      <div className="flex flex-wrap gap-x-6 gap-y-4">
        <Group title="Styles">
          <div className="flex flex-wrap gap-1.5">
            {options.styles.map((s) => (
              <Check key={s} checked={value.styles.includes(s)} onChange={() => flip('styles', s)}>
                {s}
              </Check>
            ))}
          </div>
        </Group>
        <Group title="Difficulties">
          <div className="flex flex-wrap gap-1.5">
            {options.difficulties.map((d) => (
              <Check key={d} checked={value.difficulties.includes(d)} onChange={() => flip('difficulties', d)}>
                {d.replace('_', ' ')}
              </Check>
            ))}
          </div>
        </Group>
        <Group title="Samples">
          <div role="radiogroup" aria-label="Samples per combination" className="inline-flex gap-1 rounded-lg bg-surface-2 p-1">
            {samples.map((n) => (
              <button
                key={n}
                type="button"
                role="radio"
                aria-checked={value.n_samples === n}
                onClick={() => onChange({ ...value, n_samples: n })}
                className={cx('rounded-md px-2.5 py-0.5 text-[0.85rem] font-medium tabular-nums', value.n_samples === n ? 'bg-surface text-ink shadow-card' : 'text-ink-2 hover:text-ink')}
              >
                {n}
              </button>
            ))}
          </div>
        </Group>
      </div>

      <p className="flex items-center gap-2 text-[0.85rem]" aria-live="polite">
        {problem ? (
          <span className="text-fail">{problem}</span>
        ) : error ? (
          <span className="text-fail">{error}</span>
        ) : preview ? (
          <CountLine preview={preview} loading={loading} databases={databases} />
        ) : (
          <Spinner className="size-3.5" label="Counting the questions" />
        )}
      </p>

      <div className="flex flex-col gap-2">
        <button type="button" aria-expanded={advanced} onClick={() => setAdvanced(!advanced)} className="inline-flex items-center gap-1 self-start text-[0.8rem] font-medium text-ink-2 hover:text-ink">
          <ChevronRight className={cx('size-3.5 transition-transform', advanced && 'rotate-90')} aria-hidden />
          Advanced
        </button>
        {advanced &&
          (operator ? (
            <ScriptEditor generated={preview?.script ?? null} edited={editedScript} onEdit={onEditScript} />
          ) : (
            <pre aria-label="run.sh" className="max-h-64 overflow-auto rounded-lg border border-line bg-surface-2 p-2.5 font-mono text-[0.72rem] leading-snug whitespace-pre text-ink-2">
              {preview?.script ?? '…'}
            </pre>
          ))}
      </div>
    </div>
  )
}
