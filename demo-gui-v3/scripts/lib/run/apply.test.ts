import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { describe, expect, it } from 'vitest'
import { parseDemoData, type QuestionIndexRow } from '../../../src/data/schema'
import { ROOT, readJson } from '../cli'
import { COLLECTION_SEP, applyDialogues, applyGeneration, setDefaults, setDisplayNames, writeDetailFiles } from './apply'
import { buildGeneration } from './generation'
import { loadRunPackage, type RunPackage } from './raw'

const COLLECTION = { id: 'BIRD', source: 'test cut' }
const fresh = () => readJson(path.join(ROOT, 'tests/fixtures/demo_april.json'))
const gen = (d = fresh()) => buildGeneration(loadRunPackage(path.join(ROOT, 'tests/fixtures/run_cut')), d, COLLECTION)
const issues = (d: unknown) => {
  const r = parseDemoData(d)
  return r.ok ? [] : r.issues
}

describe('applyGeneration', () => {
  it('gives a valid demo JSON with the index, the steps of the run and its databases', () => {
    const d = applyGeneration(fresh(), gen(), COLLECTION)
    expect(issues(d)).toEqual([])
    expect(d.question_index).toHaveLength(16)
    expect(d.validation_stages).toHaveLength(11)
    expect(d.validation_stages[6].name).toBe('Information sufficiency')
    expect(d.models.generators).toEqual(d.models.council)
    expect(d.databases.map((x: { id: string }) => x.id)).toEqual(expect.arrayContaining(['formula_1', 'financial', 'european_football_2']))
    expect(d.databases.find((x: { id: string }) => x.id === 'formula_1')).toMatchObject({ dataset: 'BIRD', tables: [], schema_status: 'tables not imported yet' })
  })

  it('lists the collection as a replay and the datasets with paper results only as such', () => {
    const d = applyGeneration(fresh(), gen(), COLLECTION)
    expect(d.collections!.map((c: { id: string; status: string }) => [c.id, c.status])).toEqual([['BIRD', 'replay'], ['spider', 'results_only']])
    expect(d.collections![0].n_databases).toBe(6)
  })

  it('gives the same JSON when the same run is imported twice', () => {
    const once = applyGeneration(fresh(), gen(), COLLECTION)
    const twice = applyGeneration(structuredClone(once), gen(structuredClone(once)), COLLECTION)
    expect(twice).toEqual(once)
  })

  it('keeps the rows of the other collections and of the earlier run, and their counts', () => {
    const before = fresh()
    before.collections = [{ id: 'Spider', name: 'Spider', status: 'replay', source: 's', n_databases: 1 }]
    before.question_index = [
      { id: 'legacy_x', collection: 'BIRD', db_id: 'california_schools', subcategory: 'scope', type: 'ambiguous', style: 'formal', requested_difficulty: 'simple', generator_model: null, nlq: 'q', outcome: 'accepted', meanings: 2, run: 'legacy' },
      { id: 'old_bird', collection: 'BIRD', db_id: 'california_schools', subcategory: 'scope', type: 'ambiguous', style: 'formal', requested_difficulty: 'simple', generator_model: null, nlq: 'q', outcome: 'accepted', meanings: 2 },
      { id: 'spider_1', collection: 'Spider', db_id: 'california_schools', subcategory: 'scope', type: 'ambiguous', style: 'formal', requested_difficulty: 'simple', generator_model: null, nlq: 'q', outcome: 'accepted', meanings: 2 },
    ]
    before.validation_stages.find((x: { id: number }) => x.id === 7).run_counts = { Spider: { checked_records: 1, removed_records: 0, partner_records: 0, left_records: 1, removed_questions: 0 } }
    const d = applyGeneration(before, gen(), COLLECTION)
    const ids = d.question_index!.map((r: { id: string }) => r.id)
    expect(ids).toContain('legacy_x')
    expect(ids).toContain('spider_1')
    expect(ids).not.toContain('old_bird')
    expect(Object.keys(d.validation_stages[7].run_counts!).sort()).toEqual(['BIRD', 'Spider'])
    expect(d.collections!.map((c: { id: string; status: string }) => [c.id, c.status])).toEqual([['Spider', 'replay'], ['BIRD', 'replay']])
  })
})

/* An uploaded database's run as the gateway stages it: the run of bikeshare_toy on the pod (gateway fixture), with
 * its initial checkpoint; `as` renames the database and the question ids, to play a second uploaded database. */
const BIKESHARE = path.join(ROOT, '../gateway/tests/fixtures/run_bikeshare')
function uploadPkg(as?: { db: string; key: string }): RunPackage {
  const read = (p: string) => {
    const text = fs.readFileSync(path.join(BIKESHARE, p), 'utf8')
    return JSON.parse(as ? text.replaceAll('bikeshare_toy', as.db).replace(/q_[0-9a-f]/g, `q_${as.key}`) : text)
  }
  return {
    dir: BIKESHARE,
    candidates: read('intermediate/bikeshare_toy/intermediate_initial.json').questions,
    kept: read('questions/questions.json'),
    tracking: read('questions/questions_council_tracking.json'),
  }
}
const UPLOAD = { id: 'Uploaded', source: 'Uploaded at the booth, 21 Nov 2026' }
const SPIDER_ROW: QuestionIndexRow = { id: 'spider_1', collection: 'Spider', db_id: 'california_schools', subcategory: 'scope', type: 'ambiguous', style: 'formal', requested_difficulty: 'simple', generator_model: null, nlq: 'q', outcome: 'accepted', meanings: 2 }
/** The demo before any upload: the BIRD run, a Spider row, and generators of their own. */
function replayDemo() {
  const d = applyGeneration(fresh(), gen(), COLLECTION)
  d.collections = [...d.collections!.filter((c: { status: string }) => c.status === 'replay'), { id: 'Spider', name: 'Spider', status: 'replay', source: 's', n_databases: 1 }]
  d.question_index = [...d.question_index!, SPIDER_ROW]
  d.models.generators = ['GPT-OSS-120B']
  return d
}
const upload = (d: ReturnType<typeof replayDemo>, as?: { db: string; key: string }) => applyGeneration(d, buildGeneration(uploadPkg(as), d, UPLOAD), UPLOAD)
const rowsOf = (d: { question_index?: QuestionIndexRow[] }, c: string) => d.question_index!.filter((r) => r.collection === c)

describe('applyGeneration for uploaded databases', () => {
  it('keeps both databases when two are uploaded one after the other; BIRD and Spider rows and generators stay', () => {
    const before = replayDemo()
    const once = upload(before)
    const twice = upload(once, { db: 'second_toy', key: 'f' })
    expect(issues(twice)).toEqual([])
    const uploaded = rowsOf(twice, 'Uploaded')
    expect(uploaded.filter((r) => r.db_id === 'bikeshare_toy')).toHaveLength(12)
    expect(uploaded.filter((r) => r.db_id === 'second_toy')).toHaveLength(12)
    expect(rowsOf(twice, 'BIRD')).toEqual(rowsOf(before, 'BIRD'))
    expect(rowsOf(twice, 'Spider')).toEqual(rowsOf(before, 'Spider'))
    // the writers of the uploads join those of the paper runs, which stay first
    expect(twice.models.generators).toEqual(['GPT-OSS-120B', 'Qwen3.5-122B-A10B-FP8', 'NVIDIA-Nemotron-3-Super-120B-A12B-FP8'])
    expect(twice.validation_stages).toEqual(before.validation_stages)
    expect(twice.databases.filter((x: { dataset: string }) => x.dataset === 'Uploaded').map((x: { id: string }) => x.id)).toEqual(['bikeshare_toy', 'second_toy'])
    expect(twice.collections!.map((c: { id: string; status: string; n_databases: number }) => [c.id, c.status, c.n_databases])).toEqual([
      ['BIRD', 'replay', 6], ['Spider', 'replay', 1], ['Uploaded', 'upload', 2],
    ])
  })

  it('gives the same JSON when the same upload is imported twice', () => {
    const once = upload(replayDemo())
    expect(upload(structuredClone(once))).toEqual(once)
  })

  it('keeps the uploaded collection when a replay collection is imported again', () => {
    const withUpload = upload(replayDemo())
    const again = applyGeneration(structuredClone(withUpload), gen(structuredClone(withUpload)), COLLECTION)
    expect(rowsOf(again, 'Uploaded')).toEqual(rowsOf(withUpload, 'Uploaded'))
    expect(again.collections!.find((c: { id: string }) => c.id === 'Uploaded')).toMatchObject({ status: 'upload', n_databases: 1 })
  })
})

/* A collection uploaded at the booth (a .zip of several databases): a collection of its own, of status upload; the gateway
 * names its databases <collection>.<db>, and the menu shows <collection> › <db>. */
const TOYS = { id: 'toys', source: 'Uploaded at the booth, 22 Nov 2026', upload: true }
const uploadAs = (d: ReturnType<typeof replayDemo>, c: typeof TOYS, db: string, key: string) =>
  applyGeneration(d, buildGeneration(uploadPkg({ db, key }), d, c), c)

describe('applyGeneration for an uploaded collection', () => {
  it('is a collection of status upload whose databases keep their own name, beside Uploaded, BIRD and Spider', () => {
    const before = upload(replayDemo())
    const d = uploadAs(before, TOYS, `toys${COLLECTION_SEP}financial`, 'e')
    expect(issues(d)).toEqual([])
    expect(d.collections!.map((c: { id: string; status: string; n_databases: number }) => [c.id, c.status, c.n_databases])).toEqual([
      ['BIRD', 'replay', 6], ['Spider', 'replay', 1], ['Uploaded', 'upload', 1], ['toys', 'upload', 1],
    ])
    expect(d.databases.find((x: { id: string }) => x.id === 'toys.financial')).toMatchObject({ dataset: 'toys', name: 'financial' })
    // BIRD's financial is another database: its entry stays as it was
    expect(d.databases.find((x: { id: string }) => x.id === 'financial')).toEqual(before.databases.find((x: { id: string }) => x.id === 'financial'))
    expect(rowsOf(d, 'Uploaded')).toEqual(rowsOf(before, 'Uploaded'))
    expect(rowsOf(d, 'BIRD')).toEqual(rowsOf(before, 'BIRD'))
    expect(d.validation_stages).toEqual(before.validation_stages)
  })

  it('keeps a database whose candidates were all rejected (0 accepted)', () => {
    const d0 = replayDemo()
    const g = buildGeneration(uploadPkg({ db: 'toys.empty', key: 'd' }), d0, TOYS)
    const rows = g.index.map((r) => ({ ...r, outcome: 'rejected' as const, rejected_at_stage: 6 }))
    const d = applyGeneration(d0, { ...g, index: rows }, TOYS)
    expect(d.databases.find((x: { id: string }) => x.id === 'toys.empty')).toMatchObject({ dataset: 'toys', name: 'empty' })
    expect(rowsOf(d, 'toys').filter((r) => r.outcome === 'accepted')).toHaveLength(0)
  })
})

describe('setDefaults', () => {
  it('sets the question each screen opens on, and stops on a question that is not in the index', () => {
    const d = applyGeneration(fresh(), gen(), COLLECTION)
    const id = d.question_index![0].id
    expect(setDefaults(d, { generate: id }).demo_defaults).toEqual({ generate: id })
    expect(() => setDefaults(d, { benchmark: 'nope' })).toThrow(/nope/)
  })
})

describe('writeDetailFiles', () => {
  it('replaces the files of the collection and leaves the other collections alone', () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'abiss-import-'))
    const g = gen()
    fs.mkdirSync(path.join(dir, 'questions/BIRD/stale'), { recursive: true })
    fs.writeFileSync(path.join(dir, 'questions/BIRD/stale/old.json'), '{}')
    fs.mkdirSync(path.join(dir, 'questions/Spider/x'), { recursive: true })
    fs.writeFileSync(path.join(dir, 'questions/Spider/x/keep.json'), '{}')
    const n = writeDetailFiles(dir, 'questions', 'BIRD', g.files)
    expect(n).toBe(g.files.size)
    expect(fs.existsSync(path.join(dir, 'questions/BIRD/stale'))).toBe(false)
    expect(fs.existsSync(path.join(dir, 'questions/Spider/x/keep.json'))).toBe(true)
    const [name, file] = [...g.files][0]
    expect(JSON.parse(fs.readFileSync(path.join(dir, 'questions/BIRD', name), 'utf8'))).toEqual(file)
    fs.rmSync(dir, { recursive: true })
  })

  it('replaces only the files of the given databases when it is told which', () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'abiss-import-'))
    const files = buildGeneration(uploadPkg(), replayDemo(), UPLOAD).files
    fs.mkdirSync(path.join(dir, 'questions/Uploaded/first_toy'), { recursive: true })
    fs.writeFileSync(path.join(dir, 'questions/Uploaded/first_toy/keep.json'), '{}')
    fs.mkdirSync(path.join(dir, 'questions/Uploaded/bikeshare_toy'), { recursive: true })
    fs.writeFileSync(path.join(dir, 'questions/Uploaded/bikeshare_toy/stale.json'), '{}')
    expect(writeDetailFiles(dir, 'questions', 'Uploaded', files, ['bikeshare_toy'])).toBe(files.size)
    expect(fs.existsSync(path.join(dir, 'questions/Uploaded/first_toy/keep.json'))).toBe(true)
    expect(fs.existsSync(path.join(dir, 'questions/Uploaded/bikeshare_toy/stale.json'))).toBe(false)
    expect(fs.readdirSync(path.join(dir, 'questions/Uploaded/bikeshare_toy')).length).toBe(files.size)
    fs.rmSync(dir, { recursive: true })
  })
})

describe('setDisplayNames', () => {
  it('names the collection and the one database as the visitor typed them; the ids stay', () => {
    const d = { ...fresh(), collections: [{ id: 'datahealth_dbs', name: 'datahealth_dbs', status: 'upload', source: 's', n_databases: 1 }] }
    d.databases = [...d.databases, { id: 'bikeshare', dataset: 'Uploaded', name: 'bikeshare', description: null, used_by: [], schema_status: '', tables: [], knowledge_base: [] }]
    const named = setDisplayNames(d, { collection: 'datahealth_dbs', collectionName: 'DataHealth_DBs' })
    expect(named.collections!.find((c: { id: string }) => c.id === 'datahealth_dbs')).toMatchObject({ id: 'datahealth_dbs', name: 'DataHealth_DBs' })
    const one = setDisplayNames(d, { collection: 'Uploaded', database: 'bikeshare', databaseName: 'BikeShare' })
    expect(one.databases.find((x: { id: string }) => x.id === 'bikeshare')).toMatchObject({ id: 'bikeshare', name: 'BikeShare' })
  })
})

describe('applyDialogues on an upload: only the databases of the benchmark change', () => {
  const rows: QuestionIndexRow[] = [
    { ...SPIDER_ROW, id: 'u1', collection: 'Uploaded', db_id: 'clinic', benchmarked: [{ system: 'old', results: {} }] },
    { ...SPIDER_ROW, id: 'u2', collection: 'Uploaded', db_id: 'bikeshare', benchmarked: [{ system: 'old', results: {} }] },
  ]
  const d = { models: { council: [], agents: [] }, question_index: rows } as unknown as Parameters<typeof applyDialogues>[0]
  const imp = { kind: 'benchmark' as const, files: new Map(), benchmarked: new Map([['u1', [{ system: 'new', results: {} }]]]), agents: [], legacyRows: [], skipped: [] }

  it('with databases, the other databases of the collection keep their dialogues', () => {
    const out = applyDialogues(d, imp, 'Uploaded', ['clinic'])
    expect(out.question_index!.find((r) => r.id === 'u1')!.benchmarked).toEqual([{ system: 'new', results: {} }])
    expect(out.question_index!.find((r) => r.id === 'u2')!.benchmarked).toEqual([{ system: 'old', results: {} }])
  })

  it('without databases, the whole collection is replaced (the benchmark of a dataset)', () => {
    const out = applyDialogues(d, imp, 'Uploaded')
    expect(out.question_index!.find((r) => r.id === 'u2')!.benchmarked).toBeUndefined()
  })
})
