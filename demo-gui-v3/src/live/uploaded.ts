import type { DemoData } from '../data/schema'

/** the collection id of the uploaded databases (gateway, server.UPLOADED) */
export const UPLOADED = 'Uploaded'
/** the separator of the id of a database of an uploaded collection, <collection>.<db> (gateway jobs.member_id) */
export const COLLECTION_SEP = '.'

/** The collections uploaded as a .zip of several databases (status upload, not Uploaded): each is a collection of its own. */
export const uploadedCollections = (d: DemoData) => (d.collections ?? []).filter((c) => c.status === 'upload' && c.id !== UPLOADED)

/** The databases of an uploaded collection in the data, by id (<collection>.<db>). */
export function collectionDatabases(d: DemoData, collection: string): string[] {
  const ids = new Set((d.question_index ?? []).filter((r) => r.collection === collection).map((r) => r.db_id))
  for (const db of d.databases ?? []) if (db.dataset === collection) ids.add(db.id)
  return [...ids].sort()
}

/** The names of the uploads that are in the data, as the gateway names its jobs: the databases of Uploaded and the
 * uploaded collections. */
export const uploadedNamesInData = (d: DemoData): string[] => [...uploadedInData(d), ...uploadedCollections(d).map((c) => c.id)]

/** The uploaded databases that are in the demo data (in the index, or in the databases with no question yet). */
export function uploadedInData(d: DemoData): string[] {
  const ids = new Set((d.question_index ?? []).filter((r) => r.collection === UPLOADED).map((r) => r.db_id))
  for (const db of d.databases ?? []) if (db.dataset === UPLOADED) ids.add(db.id)
  return [...ids]
}
