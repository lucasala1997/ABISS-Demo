import { rowsFor, type Option, type Screen, type Selection } from '../data/questions'
import type { DemoData } from '../data/schema'
import { dbLabel } from '../data/selectors'
import { isBusy, jobLabel, jobNote, type Job } from './jobs'

/** A database in the data whose job is at work: greyed, unless its job benchmarks (its questions are in the data, its
 * dialogues follow) or validates with its candidates already in the data (partial imports). */
const held = (job: Job | undefined) => !!job && isBusy(job) && job.phase !== 'benchmarking' && job.partial_stage == null
/** The note of a database without questions for the screen: its run validates or benchmarks, or it has no dialogues. */
const emptyNote = (screen: Screen, job: Job | undefined) =>
  screen === 'generate'
    ? {}
    : { note: job?.phase === 'benchmarking' ? 'benchmarking' : job && isBusy(job) ? 'validating' : 'no dialogues' }
import { COLLECTION_SEP, UPLOADED, collectionDatabases, uploadedCollections, uploadedInData } from './uploaded'

export { UPLOADED, uploadedInData }

/* The "Uploaded" group of the database menu: the uploaded databases of the data, and those whose job has not finished;
 * the databases of an uploaded collection as "<collection> › <db>". */

const PREFIX = 'uploaded:'
/** The menu value of an uploaded database: distinct from the database ids of the selected collection. collection: that of
 * a database of an uploaded collection (its id <collection>.<db>). */
export const uploadedValue = (dbId: string, collection: string = UPLOADED) => PREFIX + (collection === UPLOADED ? dbId : `${collection}/${dbId}`)
/** The collection and the database a value of the group chooses; null for a value that is not one of the group. */
export function uploadedTarget(value: string): { collection: string; db: string } | null {
  if (!value.startsWith(PREFIX)) return null
  const rest = value.slice(PREFIX.length)
  const slash = rest.indexOf('/')
  return slash < 0 ? { collection: UPLOADED, db: rest } : { collection: rest.slice(0, slash), db: rest.slice(slash + 1) }
}
export const uploadedFromValue = (value: string) => uploadedTarget(value)?.db ?? null

/**
 * The entries of the group. A database in the data can be chosen where it has questions for the screen; one whose job runs
 * (or failed, or is ready but not imported yet) is shown greyed, with where its job is. When the selected collection is
 * Uploaded its databases are in the menu already: the group keeps only those not in the data.
 */
export function uploadedOptions(d: DemoData, sel: Selection, screen: Screen, byDb: Record<string, Job>): Option[] {
  const inData = new Set(uploadedInData(d))
  const collections = new Set(uploadedCollections(d).map((c) => c.id))
  const single = [...new Set([...inData, ...Object.keys(byDb).filter((k) => !byDb[k].databases?.length && !collections.has(k))])].sort()
  const singles = single.flatMap((id): Option[] => {
    const job = byDb[id]
    const value = uploadedValue(id)
    if (inData.has(id) && !held(job)) {
      if (sel.collection === UPLOADED) return []
      const count = rowsFor(d, { ...sel, collection: UPLOADED, db: id, subcategory: null, style: null, difficulty: null }, screen).length
      return [{ value, label: dbLabel(d, id), count, disabled: count === 0, ...(count === 0 ? emptyNote(screen, job) : {}) }]
    }
    if (!job) return []
    const busy = isBusy(job)
    return [{ value, label: jobLabel(job), count: 0, disabled: true, busy, note: job.phase === 'ready' ? 'not imported yet' : jobNote(job) }]
  })
  const names = [...new Set([...collections, ...Object.keys(byDb).filter((k) => byDb[k].databases?.length)])].sort()
  const members = names.flatMap((name): Option[] => {
    const job = byDb[name]
    // the collection as the visitor typed its name: from the data, else from its job
    const shown = d.collections?.find((c) => c.id === name)?.name || (job ? jobLabel(job) : name)
    if (collections.has(name) && !held(job)) {
      if (sel.collection === name) return []
      return collectionDatabases(d, name).map((id) => {
        const count = rowsFor(d, { ...sel, collection: name, db: id, subcategory: null, style: null, difficulty: null }, screen).length
        return { value: uploadedValue(id, name), label: `${shown} › ${dbLabel(d, id)}`, count, disabled: count === 0, ...(count === 0 ? emptyNote(screen, job) : {}) }
      })
    }
    if (!job) return []
    const note = job.phase === 'ready' ? 'not imported yet' : jobNote(job)
    return (job.databases ?? []).map((db) => ({ value: uploadedValue(`${name}${COLLECTION_SEP}${db}`, name), label: `${shown} › ${db}`, count: 0, disabled: true, busy: isBusy(job), note }))
  })
  return [...singles, ...members]
}
