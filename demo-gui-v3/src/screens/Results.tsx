import { Download } from 'lucide-react'
import { useMemo, type ReactNode } from 'react'
import { useLocation } from 'wouter'
import { DbTokens, Sentence } from '../components/ConfigSentence'
import { Card, EmptyState, Eyebrow, TypeChip } from '../components/ui'
import { TYPE_STYLE, cx } from '../components/styles'
import { useData } from '../data/context'
import { collectionDownloadUrl, collectionTable, councilNote, dbStats, recordedCouncil, downloadUrl, highlighted, noDownloadHint, share, subcategoryTarget, type CollectionRow, type DbStats } from '../data/dbStats'
import { agentById, dbLabel, shortModel, subLabelById } from '../data/selectors'
import { useJobs } from '../live/jobs'
import { useApp } from '../state/app'
import { useSelection } from '../state/useSelection'

const n = (x: number) => x.toLocaleString('en-US')
const pct = (x: number) => `${(100 * x).toFixed(1)}%`

function Tile({ label, value, note }: { label: string; value: string; note?: string }) {
  return (
    <Card className="flex flex-col gap-1 px-4 py-3">
      <Eyebrow>{label}</Eyebrow>
      <span className="font-mono text-[1.8rem] leading-none font-semibold tabular-nums">{value}</span>
      {note && <span className="text-[0.78rem] text-ink-3">{note}</span>}
    </Card>
  )
}

function Bar({ label, value, max, text, tone = 'bg-accent', muted }: { label: ReactNode; value: number; max: number; text: string; tone?: string; muted?: boolean }) {
  const width = max > 0 ? Math.max(0, Math.min(100, (100 * value) / max)) : 0
  return (
    <div className="grid grid-cols-[13rem_minmax(0,1fr)_auto] items-center gap-3 text-[0.85rem]">
      <span className="text-ink-2">{label}</span>
      <div className="h-2.5 overflow-hidden rounded-sm bg-surface-2">
        <div className={cx('h-full rounded-sm', muted ? 'bg-line-strong' : tone)} style={{ width: `${width}%` }} />
      </div>
      <span className="min-w-28 text-right font-mono text-[0.8rem] whitespace-nowrap tabular-nums">{text}</span>
    </div>
  )
}

const th = 'px-3 py-1.5 text-right font-medium first:pl-0 first:text-left'
const td = 'px-3 py-1.5 text-right font-mono tabular-nums first:pl-0 first:text-left first:font-sans'

function Stages({ s }: { s: DbStats }) {
  const max = Math.max(0, ...s.removedByStage.map((x) => x.removed))
  const top = highlighted(s.removedByStage.map((x) => x.removed))
  return (
    <Card className="p-4" data-shot="results-stages">
      <Eyebrow className="mb-3">Removed per validation stage</Eyebrow>
      <div className="flex flex-col gap-2">
        {s.removedByStage.map((x, i) => (
          <Bar key={x.stage} label={`${x.stage} · ${x.name}`} value={x.removed} max={max} muted={!top[i]} text={`${n(x.removed)} · ${pct(share(x.removed, s.candidates))}`} />
        ))}
      </div>
      {s.removedPreCheck > 0 && <p className="mt-2 text-[0.78rem] text-ink-3">{n(s.removedPreCheck)} more removed by the check before stage 1.</p>}
      <p className="mt-2 text-[0.78rem] text-ink-3">Share of the candidates written. The stage that removed the most is highlighted.</p>
    </Card>
  )
}

function Types({ s }: { s: DbStats }) {
  return (
    <Card className="p-4" data-shot="results-types">
      <Eyebrow className="mb-3">Kept per type</Eyebrow>
      <div className="flex flex-col gap-2">
        {s.byType.map((x) => (
          <Bar key={x.type} label={<TypeChip type={x.type} size="sm" />} value={share(x.kept, x.candidates)} max={1} tone={TYPE_STYLE[x.type].rail} text={`${n(x.kept)} of ${n(x.candidates)} · ${pct(share(x.kept, x.candidates))}`} />
        ))}
      </div>
      <p className="mt-2 text-[0.78rem] text-ink-3">Kept over candidates written. An ambiguous question counts once, whatever its interpretations.</p>
    </Card>
  )
}

export function Subcategories({ s, onOpen }: { s: DbStats; onOpen: (subcategory: string) => void }) {
  const d = useData()
  return (
    <Card className="p-4" data-shot="results-subcategories">
      <Eyebrow className="mb-3">Per subcategory</Eyebrow>
      <table className="w-full border-collapse text-[0.88rem]">
        <thead>
          <tr className="text-[0.78rem] text-ink-3">
            <th className={th}>Subcategory</th>
            <th className={th}>Written</th>
            <th className={th}>Kept</th>
            <th className={th}>Share</th>
          </tr>
        </thead>
        <tbody>
          {s.bySubcategory.map((x) => {
            const name = subLabelById(d, x.subcategory)
            return (
              <tr key={x.subcategory} className="border-t border-line">
                <td className={td}>
                  <button
                    disabled={x.candidates === 0}
                    onClick={() => onOpen(x.subcategory)}
                    title={x.candidates ? `Open ${name} in Generate & Validate` : 'No candidates of this subcategory'}
                    className={cx('inline-flex items-center gap-1.5 text-left', x.candidates ? 'hover:text-accent hover:underline' : 'cursor-not-allowed text-ink-3')}
                  >
                    <span className={cx('size-2 shrink-0 rounded-full', TYPE_STYLE[x.type].rail)} aria-hidden />
                    {name}
                  </button>
                </td>
                <td className={td}>{n(x.candidates)}</td>
                <td className={td}>{n(x.kept)}</td>
                <td className={td}>{x.candidates ? pct(share(x.kept, x.candidates)) : '—'}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
      <p className="mt-2 text-[0.78rem] text-ink-3">Click a subcategory to see its candidates in Generate &amp; Validate.</p>
    </Card>
  )
}

function Writers({ s }: { s: DbStats }) {
  return (
    <Card className="p-4" data-shot="results-writers">
      <Eyebrow className="mb-3">Per writer model</Eyebrow>
      <table className="w-full border-collapse text-[0.88rem]">
        <thead>
          <tr className="text-[0.78rem] text-ink-3">
            <th className={th}>Writer</th>
            <th className={th}>Written</th>
            <th className={th}>Kept</th>
            <th className={th}>Share</th>
          </tr>
        </thead>
        <tbody>
          {s.byWriter.map((x) => (
            <tr key={x.model ?? '—'} className="border-t border-line">
              <td className={td}>{x.model ? <span className="font-mono">{shortModel(x.model)}</span> : 'not recorded'}</td>
              <td className={td}>{n(x.candidates)}</td>
              <td className={td}>{n(x.kept)}</td>
              <td className={td}>{pct(share(x.kept, x.candidates))}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Card>
  )
}

function Dialogues({ s }: { s: DbStats }) {
  const d = useData()
  if (!s.dialogues)
    return (
      <Card className="p-4" data-shot="results-dialogues">
        <Eyebrow className="mb-2">Dialogues</Eyebrow>
        <p className="text-[0.9rem] text-ink-2">Dialogues with the systems were not run live for this database.</p>
      </Card>
    )
  const cells = s.dialogues
  const systems = [...new Set(cells.map((c) => c.system))]
  const modes = d.category_modes.filter((m) => cells.some((c) => c.mode === m.id))
  return (
    <Card className="p-4" data-shot="results-dialogues">
      <Eyebrow className="mb-3">Dialogues · EX / FB per system and category mode</Eyebrow>
      <table className="w-full border-collapse text-[0.88rem]">
        <thead>
          <tr className="text-[0.78rem] text-ink-3">
            <th className={th}>System</th>
            {modes.map((m) => (
              <th key={m.id} className={th}>
                {m.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {systems.map((system) => (
            <tr key={system} className="border-t border-line">
              <td className={td}>
                <span className="font-mono">{shortModel(agentById(d, system)?.name ?? system)}</span>
              </td>
              {modes.map((m) => {
                const c = cells.find((x) => x.system === system && x.mode === m.id)
                return (
                  <td key={m.id} className={td} title={c ? `${n(c.n)} dialogues` : undefined}>
                    {c ? `${c.ex !== null ? pct(c.ex) : '—'} / ${c.fb !== null ? pct(c.fb) : '—'}` : '—'}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-2 text-[0.78rem] text-ink-3">EX: correct SQL over the answerable and ambiguous interpretations · FB: explained refusals over the unanswerable questions. Only the recorded dialogues count.</p>
    </Card>
  )
}

/** The databases of an uploaded collection with 'all databases' chosen: as the Overview's table of BIRD, each row opens
 * the Results of that database. */
function CollectionDatabases({ rows, onOpen }: { rows: CollectionRow[]; onOpen: (db: string) => void }) {
  return (
    <Card className="p-4" data-shot="results-databases">
      <Eyebrow className="mb-3">Per database</Eyebrow>
      <table className="w-full border-collapse text-[0.88rem]" aria-label="Databases of the collection">
        <thead>
          <tr className="text-[0.78rem] text-ink-3">
            <th className={th}>Database</th>
            <th className={th}>Tables</th>
            <th className={th}>Written</th>
            <th className={th}>Accepted</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.id} className="border-t border-line">
              <td className={td}>
                <button onClick={() => onOpen(r.id)} className="font-mono text-accent hover:underline">
                  {r.label}
                </button>
              </td>
              <td className={td}>{r.tables ?? '—'}</td>
              <td className={td}>{n(r.written)}</td>
              <td className={td}>{n(r.accepted)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-2 text-[0.78rem] text-ink-3">One run of ABISS on every database of the collection. Click a database to see its numbers.</p>
    </Card>
  )
}

function DownloadButton({ db, empty, collectionUrl, collection }: { db: string; empty: boolean; collectionUrl: string | null; collection: string }) {
  const { available } = useJobs()
  const d = useData()
  // 'all databases' of an uploaded collection: the whole collection, in ABISS's dataset layout
  const whole = db === 'all' && collectionUrl !== null
  const url = empty ? null : whole ? collectionUrl : downloadUrl(db)
  const hint = db === 'all' && !whole ? 'Choose one database to download its benchmark' : empty ? noDownloadHint(0, collectionUrl !== null) : !available ? 'Downloads need the live gateway' : null
  const file = whole ? `${collection}_abiss_benchmark.zip` : `${db}_abiss_benchmark.zip`
  const base = 'inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-[0.88rem] font-medium transition-colors'
  return (
    <div className="flex flex-col items-end gap-1">
      {url && available ? (
        <a href={url} download={file} title={whole ? `Every database of ${d.collections?.find((c) => c.id === collection)?.name ?? collection}, as ABISS reads a dataset` : `The benchmark of ${dbLabel(d, db)}`} className={cx(base, 'border-accent bg-accent text-surface hover:opacity-90')}>
          <Download className="size-4" aria-hidden /> {whole ? 'Download the collection' : 'Download the benchmark'}
        </a>
      ) : (
        <button disabled className={cx(base, 'cursor-not-allowed border-line text-ink-3')}>
          <Download className="size-4" aria-hidden /> {whole ? 'Download the collection' : 'Download the benchmark'}
        </button>
      )}
      {hint && <span className="text-[0.78rem] text-ink-3">{hint}</span>}
    </div>
  )
}

/** The numbers of the database chosen in the sentence: what was written, what each stage removed, what entered the benchmark. */
export function Results() {
  const d = useData()
  const [, navigate] = useLocation()
  const store = useApp((s) => s.setSelection)
  const { sel, set } = useSelection('generate')
  const ctx = useMemo(() => ({ stages: d.validation_stages, subcategories: d.taxonomy.categories.flatMap((c) => c.subcategories.map((s) => ({ id: s.id, type: c.type }))) }), [d])
  // every row of the collection: the numbers do not depend on the other parts of the sentence
  const s = useMemo(() => dbStats((d.question_index ?? []).filter((r) => r.collection === sel.collection), sel.db, ctx), [d, sel.collection, sel.db, ctx])
  const note = councilNote(sel.collection, s.byWriter, d.collections?.find((c) => c.id === sel.collection)?.status === 'upload', recordedCouncil(d, sel.collection))
  const collectionUrl = collectionDownloadUrl(d, sel.collection)
  const perDb = useMemo(() => (collectionUrl !== null && sel.db === 'all' ? collectionTable(d, sel.collection) : null), [d, sel.collection, sel.db, collectionUrl])
  const open = (subcategory: string) => {
    store(subcategoryTarget(sel, subcategory))
    navigate('/generate')
  }

  return (
    <div className="flex flex-col gap-4 px-8 py-5">
      <Card className="flex flex-wrap items-center justify-between gap-3 px-5 py-3">
        <div>
          <Eyebrow>Results</Eyebrow>
          <Sentence>
            Results of <DbTokens sel={sel} screen="generate" set={set} />
          </Sentence>
          {note && <p className="mt-1 text-[0.82rem] text-ink-2">{note}</p>}
        </div>
        <DownloadButton db={sel.db} empty={s.candidates === 0} collectionUrl={collectionUrl} collection={sel.collection} />
      </Card>

      <div className="grid grid-cols-3 gap-4 max-[900px]:grid-cols-1" data-shot="results-tiles">
        <Tile label="Candidates written" value={n(s.candidates)} note="before validation · an ambiguous pair counts once" />
        <Tile label="Entered the benchmark" value={n(s.kept)} note="passed every stage" />
        <Tile label="Share kept" value={pct(s.keptShare)} note={s.candidates ? `${n(s.kept)} of ${n(s.candidates)}` : undefined} />
      </div>

      {perDb && <CollectionDatabases rows={perDb} onOpen={(db) => set('db', db)} />}

      {s.candidates === 0 ? (
        <EmptyState>No recorded questions for this database yet.</EmptyState>
      ) : (
        <>
          <div className="grid grid-cols-2 items-start gap-4 max-[1100px]:grid-cols-1">
            <Stages s={s} />
            <Types s={s} />
          </div>
          <div className="grid grid-cols-2 items-start gap-4 max-[1100px]:grid-cols-1">
            <Subcategories s={s} onOpen={open} />
            <div className="flex flex-col gap-4">
              <Writers s={s} />
              <Dialogues s={s} />
            </div>
          </div>
        </>
      )}
      {s.candidates === 0 && s.dialogues && <Dialogues s={s} />}
    </div>
  )
}
