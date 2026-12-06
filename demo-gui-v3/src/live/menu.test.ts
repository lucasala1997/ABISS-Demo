import { describe, expect, it } from 'vitest'
import { options, resolveSelection, rowsFor, type Selection } from '../data/questions'
import type { DemoData, QuestionIndexRow } from '../data/schema'
import type { Job } from './jobs'
import { UPLOADED, uploadedOptions, uploadedTarget, uploadedValue, uploadedFromValue } from './menu'

const row = (id: string, over: Partial<QuestionIndexRow> = {}): QuestionIndexRow => ({
  id,
  collection: 'BIRD',
  db_id: 'db_a',
  subcategory: 'scope',
  type: 'ambiguous',
  style: 'formal',
  requested_difficulty: 'simple',
  generator_model: 'M1',
  nlq: `question ${id}`,
  outcome: 'accepted',
  meanings: 1,
  ...over,
})

const job = (db_id: string, over: Partial<Job> = {}): Job => ({
  id: `job_${db_id}`,
  db_id,
  phase: 'queued',
  stage: null,
  message: '',
  created: 100,
  started: null,
  finished: null,
  settings: {},
  script: '',
  connection_ok: true,
  ...over,
})

const demo = (withUploaded: boolean) =>
  ({
    question_index: [
      row('a1'),
      row('a2', { db_id: 'db_b' }),
      ...(withUploaded ? [row('u1', { collection: UPLOADED, db_id: 'bikeshare' }), row('u2', { collection: UPLOADED, db_id: 'bikeshare', outcome: 'rejected', rejected_at_stage: 3 })] : []),
    ],
    databases: [],
    // Uploaded first: the order of the JSON must not make it the default collection
    collections: [
      ...(withUploaded ? [{ id: UPLOADED, name: 'Uploaded', status: 'upload', source: 's', n_databases: 1 }] : []),
      { id: 'BIRD', name: 'BIRD', status: 'replay', source: 's', n_databases: 2 },
    ],
    models: { council: ['M1'], generators: ['M1'], agents: [], demo_default_agent: 'x' },
    styles: ['formal'],
    difficulties: ['simple'],
    taxonomy: { types: [], categories: [{ id: 'c1', name: 'Structure Ambiguity', type: 'ambiguous', subcategories: [{ id: 'scope', name: 'Scope', definition: '' }] }] },
    category_modes: [],
    demo_defaults: {},
  }) as unknown as DemoData

const sel = (over: Partial<Selection> = {}): Selection => ({ collection: 'BIRD', db: 'all', subcategory: null, style: null, difficulty: null, generator: 'any', questionId: null, meaning: 0, system: null, mode: null, ...over })

describe('the "Uploaded" group of the database menu', () => {
  it('is empty without uploads and without jobs: the menu is that of v2', () => {
    expect(uploadedOptions(demo(false), sel(), 'generate', {})).toEqual([])
  })

  it('a database whose job runs is there before it is in the data: disabled, busy, with its stage', () => {
    const opts = uploadedOptions(demo(false), sel(), 'generate', { clinic: job('clinic', { phase: 'validating', stage: 4 }) })
    expect(opts).toEqual([expect.objectContaining({ value: uploadedValue('clinic'), label: 'clinic', disabled: true, busy: true, note: 'stage 4/10' })])
  })

  it('queued and failed say so; a failed one is not busy', () => {
    const opts = uploadedOptions(demo(false), sel(), 'generate', { a_db: job('a_db', { phase: 'queued' }), b_db: job('b_db', { phase: 'failed' }) })
    expect(opts.map((o) => [o.label, o.note, o.disabled, o.busy])).toEqual([
      ['a_db', 'queued', true, true],
      ['b_db', 'failed', true, false],
    ])
  })

  it('an imported database can be chosen, with its questions counted', () => {
    const opts = uploadedOptions(demo(true), sel(), 'generate', { bikeshare: job('bikeshare', { phase: 'ready' }) })
    expect(opts).toEqual([expect.objectContaining({ value: uploadedValue('bikeshare'), label: 'bikeshare', disabled: false, count: 2 })])
    expect(opts[0].busy).toBeFalsy()
  })

  it('a job that is ready but not in the data yet cannot be chosen', () => {
    const [o] = uploadedOptions(demo(false), sel(), 'generate', { bikeshare: job('bikeshare', { phase: 'ready' }) })
    expect(o).toMatchObject({ disabled: true, busy: false })
  })

  it('an imported database has no dialogues: not offered on the dialogue screens', () => {
    const [o] = uploadedOptions(demo(true), sel(), 'benchmark', {})
    expect(o).toMatchObject({ label: 'bikeshare', disabled: true, count: 0, note: 'no dialogues' })
  })

  it('while its benchmark runs, a database can be chosen on Generate and Validate, and is greyed "benchmarking" on the dialogue screens', () => {
    const benchmarking = { bikeshare: job('bikeshare', { phase: 'benchmarking', benchmark: true, generation_imported: true }) }
    const [g] = uploadedOptions(demo(true), sel(), 'generate', benchmarking)
    expect(g).toMatchObject({ label: 'bikeshare', disabled: false, count: 2 })
    expect(g.note).toBeUndefined()
    const [b] = uploadedOptions(demo(true), sel(), 'benchmark', benchmarking)
    expect(b).toMatchObject({ label: 'bikeshare', disabled: true, count: 0, note: 'benchmarking' })
  })

  it('while its run validates with candidates in the data, a database can be chosen on Generate and Validate only', () => {
    const validating = { bikeshare: job('bikeshare', { phase: 'validating', stage: 5, partial_stage: 4 }) }
    const [g] = uploadedOptions(demo(true), sel(), 'generate', validating)
    expect(g).toMatchObject({ label: 'bikeshare', disabled: false })
    const [b] = uploadedOptions(demo(true), sel(), 'benchmark', validating)
    expect(b).toMatchObject({ disabled: true, note: 'validating' })
    // without candidates in the data it stays greyed, with where its job is
    const [w] = uploadedOptions(demo(true), sel(), 'generate', { bikeshare: job('bikeshare', { phase: 'validating', stage: 5 }) })
    expect(w).toMatchObject({ disabled: true })
  })

  it('when the collection is Uploaded its databases are in the menu already: the group keeps only those still processing', () => {
    const opts = uploadedOptions(demo(true), sel({ collection: UPLOADED }), 'generate', { clinic: job('clinic', { phase: 'starting' }) })
    expect(opts.map((o) => o.label)).toEqual(['clinic'])
  })

  it('the values of the group cannot be mistaken for a database of the collection', () => {
    expect(uploadedFromValue(uploadedValue('bikeshare'))).toBe('bikeshare')
    expect(uploadedFromValue('bikeshare')).toBeNull()
  })
})

describe('an uploaded collection in the selection', () => {
  it('can be chosen like a replayed one', () => {
    const s = resolveSelection(demo(true), { collection: UPLOADED, db: 'bikeshare' }, 'generate', true)
    expect(s).toMatchObject({ collection: UPLOADED, db: 'bikeshare', questionId: 'u1' })
  })

  it('does not become the default collection', () => {
    expect(resolveSelection(demo(true), {}, 'generate', true).collection).toBe('BIRD')
  })
})

/* An uploaded collection (a .zip of several databases): a collection of its own; its databases are <collection>.<db> in
 * the data, named <db>, and shown as "<collection> › <db>" in the Uploaded group, like BIRD › financial. */
const withCollection = () => {
  const d = demo(true) as unknown as Record<string, unknown> & DemoData
  return {
    ...d,
    question_index: [
      ...(d.question_index ?? []),
      row('t1', { collection: 'toys', db_id: 'toys.financial' }),
      row('t2', { collection: 'toys', db_id: 'toys.financial', outcome: 'rejected', rejected_at_stage: 6 }),
      row('t3', { collection: 'toys', db_id: 'toys.clinic' }),
    ],
    databases: [
      { id: 'financial', dataset: 'BIRD', name: 'financial', tables: [] },
      { id: 'toys.financial', dataset: 'toys', name: 'financial', tables: [] },
      { id: 'toys.clinic', dataset: 'toys', name: 'clinic', tables: [] },
    ],
    collections: [...(d.collections ?? []), { id: 'toys', name: 'toys', status: 'upload', source: 's', n_databases: 2 }],
  } as unknown as DemoData
}

describe('an uploaded collection in the menu', () => {
  it('is in the collection menu, and its databases are in the database menu by their own name', () => {
    const d = withCollection()
    expect(options(d, sel(), 'collection', 'generate').map((o) => o.label)).toContain('toys')
    const dbs = options(d, sel({ collection: 'toys' }), 'db', 'generate')
    expect(dbs.map((o) => [o.value, o.label, o.count])).toEqual([
      ['all', 'all databases', 3],
      ['toys.clinic', 'clinic', 1],
      ['toys.financial', 'financial', 2],
    ])
  })

  it('its databases are in the Uploaded group as "<collection> › <db>", and choose that collection and database', () => {
    const opts = uploadedOptions(withCollection(), sel(), 'generate', {})
    expect(opts.map((o) => [o.label, o.count, o.disabled])).toEqual([
      ['bikeshare', 2, false],
      ['toys › clinic', 1, false],
      ['toys › financial', 2, false],
    ])
    expect(uploadedTarget(opts[2].value)).toEqual({ collection: 'toys', db: 'toys.financial' })
    expect(uploadedTarget(uploadedValue('bikeshare'))).toEqual({ collection: UPLOADED, db: 'bikeshare' })
  })

  it('when the collection is selected, the group leaves its databases to the menu', () => {
    const opts = uploadedOptions(withCollection(), sel({ collection: 'toys' }), 'generate', {})
    expect(opts.map((o) => o.label)).toEqual(['bikeshare'])
  })

  it('a collection whose job runs shows each of its databases greyed, with where the job is', () => {
    const j = job('games', { phase: 'validating', stage: 3, databases: ['chess', 'go'] })
    const opts = uploadedOptions(demo(false), sel(), 'generate', { games: j })
    expect(opts.map((o) => [o.label, o.disabled, o.busy, o.note])).toEqual([
      ['games › chess', true, true, 'stage 3/10'],
      ['games › go', true, true, 'stage 3/10'],
    ])
  })

  it('BIRD › financial and toys › financial are two databases', () => {
    const d = withCollection()
    expect(resolveSelection(d, { collection: 'toys', db: 'toys.financial' }, 'generate', true)).toMatchObject({ collection: 'toys', db: 'toys.financial', questionId: 't1' })
    expect(rowsFor(d, sel({ collection: 'BIRD', db: 'financial' }), 'generate')).toEqual([])
  })
})

describe('display names in the Uploaded group', () => {
  it('a collection shows its name from the data, or the label of its job while it runs; a single upload its label', () => {
    const d = withCollection()
    const named = { ...d, collections: d.collections!.map((c) => (c.id === 'toys' ? { ...c, name: 'Toys_Mixed' } : c)) } as DemoData
    expect(uploadedOptions(named, sel(), 'generate', {}).map((o) => o.label)).toEqual(['bikeshare', 'Toys_Mixed › clinic', 'Toys_Mixed › financial'])
    const running = uploadedOptions(demo(false), sel(), 'generate', {
      datahealth_dbs: job('datahealth_dbs', { label: 'DataHealth_DBs', databases: ['healthtech', 'manufacturing'], phase: 'generating' }),
      clinic: job('clinic', { label: 'Clinic', phase: 'queued' }),
    })
    expect(running.map((o) => o.label)).toEqual(['Clinic', 'DataHealth_DBs › healthtech', 'DataHealth_DBs › manufacturing'])
  })
})
