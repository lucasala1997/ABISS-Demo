/* Pure converters used by scripts/swap_example.ts and scripts/import_bird_schemas.ts. */

export interface AnnotationRecord {
  question: {
    db_id: string
    question: string
    evidence: string | string[] | null
    sql: string | string[] | null
    category: { name: string; subname: string | null; answerable: boolean; solvable: boolean }
    question_style: string
    question_difficulty: string
    hidden_knowledge?: string | null
  }
  dataset: { name: string }
  source_index: number
  quality_annotations: Record<string, boolean | string | null>
}

export interface Taxonomy {
  categories: { type: string; subcategories: { id: string; name: string }[] }[]
}

/** "Evidence 1: a\nEvidence 2: b" → ["a", "b"]; plain text → [text]; null → []. */
export function splitEvidence(ev: string | string[] | null): string[] {
  if (!ev) return []
  if (Array.isArray(ev)) return ev
  const parts = ev.split(/\n?\s*Evidence\s+\d+\s*:\s*/i).map((s) => s.trim()).filter(Boolean)
  return parts.length ? parts : [ev.trim()]
}

const sqlList = (sql: string | string[] | null): string[] =>
  (Array.isArray(sql) ? sql : sql ? [sql] : []).filter((s) => s && s.trim() !== 'None')

export function subcategoryOf(r: { question: Pick<AnnotationRecord['question'], 'category'> }, tax: Taxonomy): { id: string; type: string } {
  const want = r.question.category.subname ?? r.question.category.name
  for (const c of tax.categories) for (const s of c.subcategories) if (s.name === want) return { id: s.id, type: c.type }
  throw new Error(`no subcategory named "${want}" in the taxonomy`)
}

/** The NLQ object fields of demo_data from a question record (annotation file and run logs share this shape). */
export function nlqObject(q: AnnotationRecord['question'], tax: Taxonomy, dataset: string) {
  const sub = subcategoryOf({ question: q }, tax)
  const unanswerable = sub.type === 'unanswerable'
  return {
    subcategory: sub.id,
    type: sub.type,
    dataset,
    db_id: q.db_id,
    style: q.question_style,
    difficulty: q.question_difficulty,
    nlq: q.question,
    evidence: splitEvidence(q.evidence),
    // the feedback of unanswerable questions is stored as hidden_knowledge
    hidden_knowledge: unanswerable ? null : (q.hidden_knowledge ?? null),
    gt_sql: unanswerable ? [] : sqlList(q.sql),
    feedback: unanswerable ? (q.hidden_knowledge ?? null) : null,
  }
}

/** Annotation record → the example object of demo_data (id, status, used_in, alternatives are set by the caller). */
export function exampleFromRecord(r: AnnotationRecord, recordIndex: number, tax: Taxonomy, sourceFile: string, annotator: string) {
  return {
    ...nlqObject(r.question, tax, r.dataset.name),
    annotation: { source_file: sourceFile, record_index: recordIndex, source_index: r.source_index, annotator, verdict: r.quality_annotations },
    provenance: 'annotated' as const,
  }
}

/** True when every applicable quality flag is true (same rule as meta.examples_selection; realism not required for Improper). */
export function isCorrect(r: AnnotationRecord, subId: string): boolean {
  return Object.entries(r.quality_annotations).every(([k, v]) => {
    if (k === 'question_type' || k === 'disambiguation_changes_meaning') return true
    if (k === 'question_realistic' && subId === 'improper') return true
    return v === true || v === null
  })
}

export interface BirdTablesEntry {
  db_id: string
  table_names_original: string[]
  column_names_original: [number, string][]
  column_types: string[]
  primary_keys: (number | number[])[]
  foreign_keys: [number, number][]
}

/** BIRD/Spider tables.json entry → databases[].tables of demo_data. */
export function birdTables(e: BirdTablesEntry) {
  const pk = new Set(e.primary_keys.flat())
  return e.table_names_original.map((name, ti) => {
    const cols = e.column_names_original.map(([t, c], ci) => ({ t, c, ci })).filter((x) => x.t === ti)
    return {
      name,
      columns: cols.map(({ c, ci }) => ({ name: c, type: e.column_types[ci], pk: pk.has(ci) })),
      foreign_keys: e.foreign_keys
        .filter(([from]) => e.column_names_original[from][0] === ti)
        .map(([from, to]) => ({
          column: e.column_names_original[from][1],
          ref_table: e.table_names_original[e.column_names_original[to][0]],
          ref_column: e.column_names_original[to][1],
        })),
    }
  })
}
