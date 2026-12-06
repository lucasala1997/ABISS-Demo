import fs from 'node:fs'
import path from 'node:path'
import { describe, expect, it } from 'vitest'
import { collectionDownloadUrl, collectionTable, noDownloadHint, councilLabel, councilNote, dbStats, downloadUrl, highlighted, share, subcategoryTarget, type DbStats, type StatsContext } from './dbStats'
import { resolveSelection, rowsFor } from './questions'
import { parseDemoData, type QuestionIndexRow } from './schema'

const parsed = parseDemoData(JSON.parse(fs.readFileSync(path.resolve(__dirname, '../../data/abiss_demo_data.json'), 'utf8')))
if (!parsed.ok) throw new Error(parsed.issues.map((i) => `${i.path}: ${i.message}`).join('\n'))
const d = parsed.data
const ctx: StatsContext = { stages: d.validation_stages, subcategories: d.taxonomy.categories.flatMap((c) => c.subcategories.map((s) => ({ id: s.id, type: c.type }))) }
const index = d.question_index ?? []

/** every number in a value, deep */
const numbers = (x: unknown): number[] => (typeof x === 'number' ? [x] : x && typeof x === 'object' ? Object.values(x).flatMap(numbers) : [])

let n = 0
const row = (over: Partial<QuestionIndexRow>): QuestionIndexRow => ({
  id: `q${n++}`,
  collection: 'Uploaded',
  db_id: 'toy',
  subcategory: 'ans_without_evidence',
  type: 'answerable',
  style: 'formal',
  requested_difficulty: 'simple',
  generator_model: 'GPT-OSS-120B',
  nlq: 'x',
  outcome: 'rejected',
  rejected_at_stage: 6,
  meanings: 1,
  ...over,
})

describe('dbStats on the real data: financial', () => {
  const s = dbStats(index, 'financial', ctx)

  it('counts the candidates written and those that entered the benchmark (questions, not interpretations)', () => {
    expect(s.candidates).toBe(468)
    expect(s.kept).toBe(208)
    expect(s.keptShare).toBeCloseTo(208 / 468)
    expect(s.removedPreCheck).toBe(0)
  })

  it('gives what each stage 1–10 removed, zeros included, with the names of the demo JSON', () => {
    expect(s.removedByStage.map((x) => x.stage)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    expect(s.removedByStage.map((x) => x.removed)).toEqual([7, 86, 35, 58, 7, 43, 14, 6, 4, 0])
    for (const x of s.removedByStage) expect(x.name).toBe(d.validation_stages.find((v) => v.id === x.stage)!.name)
  })

  it('gives kept over candidates per type', () => {
    expect(s.byType).toEqual([
      { type: 'answerable', candidates: 72, kept: 30 },
      { type: 'ambiguous', candidates: 252, kept: 83 },
      { type: 'unanswerable', candidates: 144, kept: 95 },
    ])
  })

  it('has the 13 subcategories of the taxonomy, in its order, summing to the totals', () => {
    expect(s.bySubcategory.map((x) => x.subcategory)).toEqual(ctx.subcategories.map((x) => x.id))
    expect(s.bySubcategory).toHaveLength(13)
    expect(s.bySubcategory.reduce((a, x) => a + x.candidates, 0)).toBe(468)
    expect(s.bySubcategory.reduce((a, x) => a + x.kept, 0)).toBe(208)
  })

  it('has one row per writer model, summing to the totals', () => {
    expect(s.byWriter.map((x) => x.model).sort()).toEqual(['GPT-OSS-120B', 'NVIDIA-Nemotron-3-Super-120B-A12B-FP8', 'Qwen3.5-122B-A10B-FP8'])
    expect(s.byWriter.reduce((a, x) => a + x.candidates, 0)).toBe(468)
    expect(s.byWriter.reduce((a, x) => a + x.kept, 0)).toBe(208)
  })

  it('gives EX and FB per system × mode where dialogues exist', () => {
    expect(s.dialogues).not.toBeNull()
    for (const x of s.dialogues!) {
      expect(x.n).toBeGreaterThan(0)
      for (const v of [x.ex, x.fb].filter((v) => v !== null)) {
        expect(v).toBeGreaterThanOrEqual(0)
        expect(v).toBeLessThanOrEqual(1)
      }
    }
    const systems = new Set(s.dialogues!.map((x) => x.system))
    expect(systems.size).toBeGreaterThan(0)
  })

  it('counts a pre-check rejection apart from the stages, so that the parts add up', () => {
    const db = index.find((r) => r.rejected_at_stage === 0)!.db_id
    const t = dbStats(index, db, ctx)
    expect(t.removedPreCheck).toBeGreaterThan(0)
    expect(t.kept + t.removedPreCheck + t.removedByStage.reduce((a, x) => a + x.removed, 0)).toBe(t.candidates)
  })
})

describe('dbStats on edge cases', () => {
  it('a database with zero kept: keptShare 0, no NaN', () => {
    const s = dbStats([row({}), row({ type: 'unanswerable', rejected_at_stage: 7 })], 'toy', ctx)
    expect(s.candidates).toBe(2)
    expect(s.kept).toBe(0)
    expect(s.keptShare).toBe(0)
    expect(numbers(s).every(Number.isFinite)).toBe(true)
    expect(s.byType.find((x) => x.type === 'ambiguous')).toEqual({ type: 'ambiguous', candidates: 0, kept: 0 })
  })

  it('a database without rows (unknown, or a job still running): all zeros, no NaN, no dialogues', () => {
    const s = dbStats(index, 'no_such_db', ctx)
    expect(s.candidates).toBe(0)
    expect(s.keptShare).toBe(0)
    expect(s.removedByStage).toHaveLength(10)
    expect(s.removedByStage.every((x) => x.removed === 0)).toBe(true)
    expect(s.bySubcategory).toHaveLength(13)
    expect(s.byWriter).toEqual([])
    expect(s.dialogues).toBeNull()
    expect(numbers(s).every(Number.isFinite)).toBe(true)
  })

  it('dbId "all" counts every row given', () => {
    const rows = [row({ db_id: 'a', outcome: 'accepted', rejected_at_stage: undefined }), row({ db_id: 'b' })]
    expect(dbStats(rows, 'all', ctx)).toMatchObject({ candidates: 2, kept: 1, keptShare: 0.5 })
  })

  it('leaves out questions of an earlier run from the counts, but keeps their dialogues', () => {
    const legacy = row({ run: 'legacy', outcome: 'accepted', rejected_at_stage: undefined, benchmarked: [{ system: 's', results: { ground_truth: [true] } }] })
    const s = dbStats([legacy], 'toy', ctx)
    expect(s.candidates).toBe(0)
    expect(s.dialogues).toEqual([{ system: 's', mode: 'ground_truth', ex: 1, fb: null, n: 1 }])
  })

  it('a writer model that is not recorded gets its own row', () => {
    const s = dbStats([row({ generator_model: null })], 'toy', ctx)
    expect(s.byWriter).toEqual([{ model: null, candidates: 1, kept: 0 }])
  })

  it('dialogues: EX over answerable and ambiguous interpretations, FB over unanswerable, nulls skipped', () => {
    const rows = [
      row({ benchmarked: [{ system: 's', results: { ground_truth: [true], predicted: [null] } }] }),
      row({ type: 'ambiguous', meanings: 2, benchmarked: [{ system: 's', results: { ground_truth: [false, true] } }] }),
      row({ type: 'unanswerable', benchmarked: [{ system: 's', results: { ground_truth: [true] } }, { system: 't', results: { ground_truth: [false] } }] }),
    ]
    expect(dbStats(rows, 'toy', ctx).dialogues).toEqual([
      { system: 's', mode: 'ground_truth', ex: 2 / 3, fb: 1, n: 4 },
      { system: 't', mode: 'ground_truth', ex: null, fb: 0, n: 1 },
    ])
  })

  it('dialogues are null when every recorded value is null', () => {
    expect(dbStats([row({ benchmarked: [{ system: 's', results: { ground_truth: [null] } }] })], 'toy', ctx).dialogues).toBeNull()
  })
})

describe('helpers of the screen', () => {
  it('share: 0 for an empty denominator', () => {
    expect(share(0, 0)).toBe(0)
    expect(share(1, 4)).toBe(0.25)
  })

  it('highlighted: the largest values, ties together, nothing when all are zero', () => {
    expect(highlighted([7, 86, 35, 86, 0])).toEqual([false, true, false, true, false])
    expect(highlighted([0, 0, 0])).toEqual([false, false, false])
    expect(highlighted([])).toEqual([])
  })

  it('downloadUrl: relative to the page, the database id encoded; none for "all"', () => {
    expect(downloadUrl('financial')).toBe('api/export/financial.zip')
    expect(downloadUrl('a b')).toBe('api/export/a%20b.zip')
    expect(downloadUrl('all')).toBeNull()
  })
})

describe('subcategoryTarget: a row of the subcategory table opens Generate & Validate filtered', () => {
  it('keeps collection and database, sets the subcategory, and any writer', () => {
    expect(subcategoryTarget({ collection: 'BIRD', db: 'financial', generator: 'GPT-OSS-120B' }, 'lex_vague')).toEqual({ collection: 'BIRD', db: 'financial', subcategory: 'lex_vague', generator: 'any' })
  })

  it('resolves to candidates of that subcategory in that database, also after a writer was chosen elsewhere', () => {
    const sub = dbStats(index, 'financial', ctx).bySubcategory.find((x) => x.candidates > 0)!.subcategory
    const sel = resolveSelection(d, subcategoryTarget({ collection: 'BIRD', db: 'financial', generator: 'some-writer' }, sub), 'generate', true)
    expect(sel).toMatchObject({ collection: 'BIRD', db: 'financial', subcategory: sub, generator: 'any' })
    const rows = rowsFor(d, sel, 'generate')
    expect(rows.length).toBeGreaterThan(0)
    expect(rows.every((r) => r.db_id === 'financial' && r.subcategory === sub)).toBe(true)
  })
})

describe('councilNote (M5): a database made by a one-model council says so', () => {
  const writers = (...models: (string | null)[]) => models.map((model) => ({ model, candidates: 1, kept: 1 })) as DbStats['byWriter']
  it('an uploaded database with one writer model', () => {
    expect(councilNote('Uploaded', writers('gpt-oss-120b'))).toBe('Made by one model that also judged its questions')
  })
  it('three writers, or a database of the paper: nothing', () => {
    expect(councilNote('Uploaded', writers('a', 'b', 'c'))).toBeNull()
    expect(councilNote('BIRD', writers('a'))).toBeNull()
    expect(councilNote('Uploaded', writers())).toBeNull()
  })
})

describe('councilLabel: who sits in the council of the selected database', () => {
  const size = d.models.council.length
  it('keeps the paper council for BIRD', () => {
    expect(councilLabel(index, 'BIRD', 'financial', d.models.council)).toEqual({ label: `council · ${size} LLMs`, models: null })
    expect(size).toBe(3)
  })
  it('names the one model of an uploaded database made by one model', () => {
    for (const db of ['bikeshare_toy', 'bikeshare_live'])
      expect(councilLabel(index, 'Uploaded', db, d.models.council)).toEqual({ label: 'GPT-OSS-120B alone', models: ['GPT-OSS-120B'] })
  })
  it('all databases: one shared model is named, mixed councils say they vary', () => {
    expect(councilLabel(index, 'Uploaded', 'all', d.models.council).label).toBe('GPT-OSS-120B alone')
    const mixed = [row({ db_id: 'a', generator_model: 'M1' }), row({ db_id: 'b', generator_model: 'M2' })]
    expect(councilLabel(mixed, 'Uploaded', 'all', d.models.council)).toEqual({ label: 'council · varies by database', models: null })
  })
})

describe('the database table of a collection (Overview, and Results of an uploaded collection)', () => {
  const toys = {
    ...d,
    collections: [...(d.collections ?? []), { id: 'toys', name: 'toys', status: 'upload' as const, source: 's', n_databases: 2 }],
    databases: [...d.databases, { ...d.databases[0], id: 'toys.financial', dataset: 'toys', name: 'financial', tables: d.databases[0].tables.slice(0, 2) }, { ...d.databases[0], id: 'toys.empty', dataset: 'toys', name: 'empty', tables: [] }],
    question_index: [...index, row({ collection: 'toys', db_id: 'toys.financial', outcome: 'accepted' }), row({ collection: 'toys', db_id: 'toys.financial' })],
  }

  it('BIRD: its 11 databases, with tables, written and accepted, as the Overview shows them', () => {
    const t = collectionTable(d, 'BIRD')
    expect(t).toHaveLength(11)
    const fin = t.find((r) => r.id === 'financial')!
    const rows = index.filter((r) => r.collection === 'BIRD' && r.db_id === 'financial' && r.run !== 'legacy')
    expect(fin).toEqual({ id: 'financial', label: 'financial', tables: d.databases.find((x) => x.id === 'financial')!.tables.length, written: rows.length, accepted: rows.filter((r) => r.outcome === 'accepted').length })
  })

  it('an uploaded collection: its databases by their own name, one with no question too (0 written, 0 accepted)', () => {
    expect(collectionTable(toys, 'toys')).toEqual([
      { id: 'toys.empty', label: 'empty', tables: null, written: 0, accepted: 0 },
      { id: 'toys.financial', label: 'financial', tables: 2, written: 2, accepted: 1 },
    ])
  })

  it('the whole collection is downloadable only for an uploaded collection', () => {
    expect(collectionDownloadUrl(toys, 'toys')).toBe('api/export/toys.zip')
    expect(collectionDownloadUrl(toys, 'BIRD')).toBeNull()
    expect(collectionDownloadUrl(toys, 'Uploaded')).toBeNull()
  })
})

describe('the council of an uploaded collection', () => {
  const rows = [row({ collection: 'toys', db_id: 'toys.a', generator_model: 'GPT-OSS-120B' }), row({ collection: 'toys', db_id: 'toys.b', generator_model: 'GPT-OSS-120B' })]
  it('is named as that of Uploaded: one model that wrote and judged', () => {
    expect(councilLabel(rows, 'toys', 'toys.a', d.models.council, { upload: true })).toEqual({ label: 'GPT-OSS-120B alone', models: ['GPT-OSS-120B'] })
    expect(councilLabel(rows, 'toys', 'all', d.models.council, { upload: true }).label).toBe('GPT-OSS-120B alone')
    expect(councilNote('toys', [{ model: 'GPT-OSS-120B', candidates: 2, kept: 1 }], true)).toBe('Made by one model that also judged its questions')
    // a replayed collection keeps the paper's council
    expect(councilLabel(rows, 'toys', 'toys.a', d.models.council, { upload: false }).label).toBe('council · 3 LLMs')
  })
})

describe('the database table, fix round 1', () => {
  it('leaves out a database that has only rows of an earlier run (legacy)', () => {
    const withLegacy = { ...d, question_index: [...index, row({ collection: 'BIRD', db_id: 'only_legacy', run: 'legacy' })] }
    expect(collectionTable(withLegacy, 'BIRD').map((r) => r.id)).not.toContain('only_legacy')
    expect(collectionTable(withLegacy, 'BIRD')).toEqual(collectionTable(d, 'BIRD'))
  })

  it('says why a database of an uploaded collection with no candidate has no download', () => {
    expect(noDownloadHint(0, true)).toBe('No candidate was written for this database')
    expect(noDownloadHint(0, false)).toBe('Nothing to download yet')
    expect(noDownloadHint(3, true)).toBeNull()
  })
})
