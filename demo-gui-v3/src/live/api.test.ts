import { describe, expect, it, vi } from 'vitest'
import {
  GATEWAY_DOWN,
  NOT_GATEWAY,
  UNEXPECTED,
  cleanName,
  deleteUpload,
  removeOnPageHide,
  fileProblem,
  getHealth,
  getSettings,
  groupCategories,
  nameFromFile,
  operatorMode,
  postJob,
  postScript,
  postUpload,
  settingsProblem,
  SINGLE_MODEL_PROBLEM,
  COUNCIL_SIZE_PROBLEM,
  EXTRA_COUNCIL_PROBLEM,
  liveMode,
  toggle,
  fullTaxonomyClick,
  isFullTaxonomy,
  setGroup,
  type GatewaySettings,
  type RunSettingsT,
} from './api'

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
const page = (status = 200) => new Response('<!doctype html><title>x</title>', { status, headers: { 'Content-Type': 'text/html' } })
const fetcherOf = (res: Response | Error) => vi.fn(async () => (res instanceof Error ? Promise.reject(res) : res)) as unknown as typeof fetch & ReturnType<typeof vi.fn>

const SETTINGS: GatewaySettings = {
  defaults: {
    models: ['gpt-oss-120b', 'Qwen3.5-122B-A10B-FP8', 'NVIDIA-Nemotron-3-Super-120B-A12B-FP8'],
    categories: ['AnswerableWithoutEvidence', 'StructureAmbiguityAttachment', 'LexicalVagueness', 'MissingSchemaRelationships'],
    styles: ['formal'],
    difficulties: ['simple'],
    n_samples: 1,
    seed: 42,
  },
  models: ['gpt-oss-120b', 'Qwen3.5-122B-A10B-FP8', 'NVIDIA-Nemotron-3-Super-120B-A12B-FP8'],
  categories: ['AnswerableWithoutEvidence', 'LexicalVagueness', 'ImproperQuestion', 'StructureAmbiguityAttachment', 'MissingSchemaRelationships'],
  styles: ['formal', 'colloquial', 'interrogative'],
  difficulties: ['simple', 'moderate', 'complex', 'highly_complex'],
  category_kinds: {
    AnswerableWithoutEvidence: 'answerable',
    LexicalVagueness: 'ambiguous',
    ImproperQuestion: 'unanswerable',
    StructureAmbiguityAttachment: 'ambiguous',
    MissingSchemaRelationships: 'unanswerable',
  },
  n_samples_range: [1, 3],
}

const UPLOAD = {
  upload_id: '0123456789ab',
  db_id: 'bikeshare_toy',
  source_format: 'csv',
  tables: [
    {
      name: 'trip',
      columns: [
        { name: 'id', type: 'INTEGER' },
        { name: 'station_id', type: 'INTEGER' },
      ],
      rows: 120,
      keys: [
        { column: 'id', kind: 'primary', references: null, inferred: true },
        { column: 'station_id', kind: 'foreign', references: { table: 'station', column: 'id' }, inferred: true },
      ],
    },
  ],
  warnings: ['Column "date" kept as text'],
}

describe('cleanName: the database name as the gateway cleans it (server.clean_name)', () => {
  // the expected names were printed by the gateway's clean_name
  it.each([
    ['Bike Share', 'bike_share'],
    ['Café  Données', 'cafe_donnees'],
    ['  ab  ', 'ab'],
    ['ÅNGSTRÖM_db', 'angstrom_db'],
    ['x'.repeat(41), 'x'.repeat(41)],
    ['a\tb', 'a_b'],
    ['ab cd', 'ab_cd'],
    ['İstanbul', 'istanbul'],
    ['ﬁle', 'file'],
  ])('%j → %j', (raw, name) => {
    expect(cleanName(raw)).toMatchObject({ ok: true, name })
  })

  it.each([
    ['DataHealth DBs', 'datahealth_dbs', 'DataHealth_DBs'],
    ['  Città Sanità ', 'citta_sanita', 'Citta_Sanita'],
    ['bikeshare_toy', 'bikeshare_toy', 'bikeshare_toy'],
  ])('keeps the case of %j as its label (server.clean_label): id %j, shown %j', (raw, name, label) => {
    expect(cleanName(raw)).toEqual({ ok: true, name, label })
  })

  it.each(['名前', '1abc', 'a', 'x'.repeat(42), 'a-b', '', '../etc'])('refuses %j with the gateway message', (raw) => {
    const r = cleanName(raw)
    expect(r.ok).toBe(false)
    if (!r.ok) expect(r.error).toMatch(/^Invalid database name: use 2 to 41 characters/)
  })
})

describe('nameFromFile: the name field prefilled from the file name', () => {
  it.each([
    ['bikeshare_toy_csv.zip', 'bikeshare_toy_csv'],
    ['Bike Share.sqlite', 'bike_share'],
    ['my-data.v2.xlsx', 'my_data_v2'],
    ['2024 sales.csv', 'db_2024_sales'],
    ['Données (copie).db', 'donnees_copie'],
    ['archive.tar.zip', 'archive_tar'],
  ])('%j → %j', (file, name) => {
    expect(nameFromFile(file)).toBe(name)
  })

  it('always gives a name the gateway accepts, or an empty field', () => {
    for (const f of ['a.csv', 'x'.repeat(80) + '.db', '名前.sqlite', '---.sql', '.zip', 'Ω.csv', '_x_.db', 'É.csv']) {
      const n = nameFromFile(f)
      if (n !== '') expect(cleanName(n)).toMatchObject({ ok: true, name: n })
    }
    expect(nameFromFile('x'.repeat(80) + '.db')).toHaveLength(41)
    expect(nameFromFile('名前.sqlite')).toBe('')
  })
})

describe('fileProblem', () => {
  it('accepts the six formats, in any case', () => {
    for (const f of ['a.sqlite', 'a.db', 'a.sql', 'a.csv', 'a.xlsx', 'A.ZIP']) expect(fileProblem({ name: f, size: 10 })).toBeNull()
  })

  it('refuses other formats and files over the cap of the gateway, in one line', () => {
    expect(fileProblem({ name: 'notes.txt', size: 10 })).toBe('Unsupported file type .txt: use .sqlite, .db, .sql, .csv, .xlsx or .zip')
    expect(fileProblem({ name: 'noext', size: 10 })).toMatch(/^Unsupported file type: use/)
    expect(fileProblem({ name: 'big.zip', size: 201 * 2 ** 20 })).toBe('The file is larger than 200 MB')
    // a gateway started with --max-upload-mb (a local run of big datasets) says its own limit in api/settings
    expect(fileProblem({ name: 'bird.zip', size: 1500 * 2 ** 20 }, 2000)).toBeNull()
    expect(fileProblem({ name: 'bird.zip', size: 2001 * 2 ** 20 }, 2000)).toBe('The file is larger than 2000 MB')
  })
})

describe('error mapping', () => {
  it('shows the one-line message of the gateway, whatever the status', async () => {
    for (const status of [400, 403, 404, 409, 413, 422, 503]) {
      const r = await postScript('u', SETTINGS.defaults, fetcherOf(json({ error: `msg ${status}` }, status)))
      expect(r).toEqual({ ok: false, status, error: `msg ${status}` })
    }
  })

  it('a network error: the gateway cannot be reached', async () => {
    expect(await getSettings(fetcherOf(new TypeError('Failed to fetch')))).toEqual({ ok: false, status: null, error: GATEWAY_DOWN })
  })

  it('a page instead of JSON (a static server, no gateway): no gateway here', async () => {
    expect(await getSettings(fetcherOf(page(200)))).toEqual({ ok: false, status: 200, error: NOT_GATEWAY })
    expect(await getSettings(fetcherOf(page(404)))).toEqual({ ok: false, status: 404, error: NOT_GATEWAY })
    expect(await getSettings(fetcherOf(page(405)))).toEqual({ ok: false, status: 405, error: NOT_GATEWAY })
  })

  it('a proxy error without a body: the gateway cannot be reached; a 413 without a body: too large', async () => {
    expect(await getSettings(fetcherOf(new Response('', { status: 502 })))).toEqual({ ok: false, status: 502, error: GATEWAY_DOWN })
    expect(await getSettings(fetcherOf(new Response('', { status: 500 })))).toEqual({ ok: false, status: 500, error: GATEWAY_DOWN })
    const r = await postUpload(new File(['x'], 'a.csv'), 'abc', fetcherOf(new Response('', { status: 413 })))
    expect(r).toEqual({ ok: false, status: 413, error: 'The file is larger than the gateway accepts' })
  })

  it('a JSON error without a message, or an answer of the wrong shape', async () => {
    expect(await getSettings(fetcherOf(json({ detail: 'x' }, 418)))).toEqual({ ok: false, status: 418, error: 'The gateway answered 418' })
    expect(await getSettings(fetcherOf(json({ models: 'nope' })))).toEqual({ ok: false, status: 200, error: UNEXPECTED })
  })
})

describe('the endpoints', () => {
  it('GET api/settings, relative to the page', async () => {
    const f = fetcherOf(json(SETTINGS))
    expect(await getSettings(f)).toEqual({ ok: true, data: SETTINGS })
    expect(f.mock.calls[0][0]).toBe('api/settings')
  })

  it('GET api/health', async () => {
    expect(await getHealth(fetcherOf(json({ pod: 'ok', operator: true })))).toEqual({ ok: true, data: { pod: 'ok', operator: true } })
  })

  it('POST api/uploads: a form with the file and the name; the report of the conversion', async () => {
    const f = fetcherOf(json(UPLOAD))
    const file = new File(['id,station_id\n1,2\n'], 'trip.csv')
    const r = await postUpload(file, 'bikeshare_toy', f)
    expect(r).toEqual({ ok: true, data: UPLOAD })
    const [url, init] = f.mock.calls[0] as [string, RequestInit]
    expect(url).toBe('api/uploads')
    expect(init.method).toBe('POST')
    const body = init.body as FormData
    expect(body.get('name')).toBe('bikeshare_toy')
    expect((body.get('file') as File).name).toBe('trip.csv')
    // the browser sets the multipart boundary
    expect(new Headers(init.headers).get('Content-Type')).toBeNull()
  })

  it('POST api/script: the settings without the seed; the script and the count', async () => {
    const f = fetcherOf(json({ script: '#!/bin/bash\n', candidates: 12, questions: 18 }))
    const r = await postScript('0123456789ab', SETTINGS.defaults, f)
    expect(r).toEqual({ ok: true, data: { script: '#!/bin/bash\n', candidates: 12, questions: 18 } })
    const [url, init] = f.mock.calls[0] as [string, RequestInit]
    expect(url).toBe('api/script')
    const sent = JSON.parse(init.body as string)
    expect(sent.upload_id).toBe('0123456789ab')
    expect(sent.settings).toEqual({ ...SETTINGS.defaults, seed: undefined })
    expect('seed' in sent.settings).toBe(false)
  })

  it('POST api/script without the questions count (an older gateway) is not understood', async () => {
    expect(await postScript('0123456789ab', SETTINGS.defaults, fetcherOf(json({ script: '#!/bin/bash\n', candidates: 18 })))).toEqual({ ok: false, status: 200, error: UNEXPECTED })
  })

  it('POST api/jobs sends the script only when one is given', async () => {
    const job = { id: 'j1', db_id: 'bikeshare_toy', phase: 'queued', stage: null, message: '', created: 1, started: null, finished: null, settings: {}, script: '', connection_ok: true }
    const f = fetcherOf(json(job))
    expect((await postJob('u1', SETTINGS.defaults, undefined, f)).ok).toBe(true)
    expect('script' in JSON.parse((f.mock.calls[0][1] as RequestInit).body as string)).toBe(false)
    const g = fetcherOf(json(job))
    await postJob('u1', SETTINGS.defaults, '#!/bin/bash\necho hi\n', g)
    expect(JSON.parse((g.mock.calls[0][1] as RequestInit).body as string).script).toBe('#!/bin/bash\necho hi\n')
  })

  it('POST api/jobs sends the smaller systems only when one is chosen (a gateway without --extra-system refuses them)', async () => {
    const job = { id: 'j1', db_id: 'bikeshare_toy', phase: 'queued', stage: null, message: '', created: 1, started: null, finished: null, settings: {}, script: '', connection_ok: true }
    const body = (f: ReturnType<typeof fetcherOf>) => JSON.parse((f.mock.calls[0][1] as RequestInit).body as string).settings
    const f = fetcherOf(json(job))
    await postJob('u1', { ...SETTINGS.defaults, extra_systems: [] }, undefined, f)
    expect('extra_systems' in body(f)).toBe(false)
    const g = fetcherOf(json(job))
    await postJob('u1', { ...SETTINGS.defaults, extra_systems: ['Qwen2.5-7B-Instruct'] }, undefined, g)
    expect(body(g).extra_systems).toEqual(['Qwen2.5-7B-Instruct'])
  })

  it('DELETE api/uploads/<db>, quietly: true when gone (404 included)', async () => {
    const f = fetcherOf(json({ deleted: 'bikeshare_toy' }))
    expect(await deleteUpload('bikeshare_toy', f)).toBe(true)
    expect(f.mock.calls[0][0]).toBe('api/uploads/bikeshare_toy')
    expect((f.mock.calls[0][1] as RequestInit).method).toBe('DELETE')
    expect(await deleteUpload('x', fetcherOf(json({ error: 'Unknown uploaded database' }, 404)))).toBe(true)
    expect(await deleteUpload('x', fetcherOf(json({ error: 'A job is queued' }, 409)))).toBe(false)
    expect(await deleteUpload('x', fetcherOf(new TypeError('down')))).toBe(false)
  })

  it('on pagehide (a reload, a closed tab) the pending upload is removed with a keepalive DELETE', () => {
    const target = new EventTarget()
    let pending: string | null = 'my db'
    const f = fetcherOf(json({ deleted: 'my db' }))
    const stop = removeOnPageHide(target, () => pending, f)
    target.dispatchEvent(new Event('pagehide'))
    expect(f).toHaveBeenCalledTimes(1)
    expect(f.mock.calls[0][0]).toBe('api/uploads/my%20db')
    expect(f.mock.calls[0][1]).toMatchObject({ method: 'DELETE', keepalive: true })
    pending = null // started: the job owns it
    target.dispatchEvent(new Event('pagehide'))
    expect(f).toHaveBeenCalledTimes(1)
    pending = 'other'
    stop()
    target.dispatchEvent(new Event('pagehide'))
    expect(f).toHaveBeenCalledTimes(1)
  })
})

describe('the run settings', () => {
  it('toggle keeps the order of the gateway', () => {
    expect(toggle(['c', 'a'], 'b', ['a', 'b', 'c'])).toEqual(['a', 'b', 'c'])
    expect(toggle(['a', 'b', 'c'], 'b', ['a', 'b', 'c'])).toEqual(['a', 'c'])
  })

  it('settingsProblem: a smaller system only with the council of three (jobs.EXTRA_COUNCIL_ERROR)', () => {
    const s: RunSettingsT = { ...SETTINGS.defaults, extra_systems: ['Qwen2.5-7B-Instruct'] }
    expect(settingsProblem(s)).toBeNull()
    expect(settingsProblem({ ...s, models: s.models.slice(0, 1) })).toBe(EXTRA_COUNCIL_PROBLEM)
  })

  it('settingsProblem says what is missing, as the gateway does', () => {
    const s: RunSettingsT = { ...SETTINGS.defaults }
    expect(settingsProblem(s)).toBeNull()
    expect(settingsProblem({ ...s, models: [] })).toBe('Choose at least one model')
    expect(settingsProblem({ ...s, categories: [] })).toBe('Choose at least one category')
    expect(settingsProblem({ ...s, styles: [] })).toBe('Choose at least one style')
    expect(settingsProblem({ ...s, difficulties: [] })).toBe('Choose at least one difficulty')
  })

  it('settingsProblem in the live mode (gateway --council-server): exactly one model', () => {
    const s: RunSettingsT = { ...SETTINGS.defaults }
    expect(settingsProblem(s, true)).toBe(SINGLE_MODEL_PROBLEM)
    expect(settingsProblem({ ...s, models: ['Qwen3.5-122B-A10B-FP8'] }, true)).toBeNull()
    expect(settingsProblem({ ...s, models: [] }, true)).toBe('Choose at least one model')
  })

  it('settingsProblem of the in-process council: one model or all three (I10)', () => {
    const s: RunSettingsT = { ...SETTINGS.defaults }
    const three = SETTINGS.models
    expect(settingsProblem({ ...s, models: three.slice(0, 1) }, false, three.length)).toBeNull()
    expect(settingsProblem({ ...s, models: three.slice(0, 2) }, false, three.length)).toBe(COUNCIL_SIZE_PROBLEM)
    expect(COUNCIL_SIZE_PROBLEM).toBe('One model or the full council of three')
    expect(settingsProblem({ ...s, models: three }, false, three.length)).toBeNull()
  })

  it('reads council_server from the settings, false for a gateway that does not send it', async () => {
    const live = await getSettings(fetcherOf(json({ ...SETTINGS, council_server: true, defaults: { ...SETTINGS.defaults, models: ['gpt-oss-120b'] } })))
    expect(live.ok && liveMode(live.data)).toBe(true)
    const old = await getSettings(fetcherOf(json(SETTINGS)))
    expect(old.ok && liveMode(old.data)).toBe(false)
  })

  it('groups the categories by type, answerable → ambiguous → unanswerable, in the order of the gateway', () => {
    expect(groupCategories(SETTINGS.categories, SETTINGS.category_kinds)).toEqual([
      { type: 'answerable', categories: ['AnswerableWithoutEvidence'] },
      { type: 'ambiguous', categories: ['LexicalVagueness', 'StructureAmbiguityAttachment'] },
      { type: 'unanswerable', categories: ['ImproperQuestion', 'MissingSchemaRelationships'] },
    ])
  })

  it('a category block toggles its own subcategories only, in the order of the gateway', () => {
    const all = SETTINGS.categories
    const ambiguous = ['LexicalVagueness', 'StructureAmbiguityAttachment']
    expect(setGroup(['MissingSchemaRelationships', 'AnswerableWithoutEvidence'], ambiguous, true, all)).toEqual([
      'AnswerableWithoutEvidence',
      'LexicalVagueness',
      'StructureAmbiguityAttachment',
      'MissingSchemaRelationships',
    ])
    expect(setGroup(all, ambiguous, false, all)).toEqual(['AnswerableWithoutEvidence', 'ImproperQuestion', 'MissingSchemaRelationships'])
  })

  it('the full taxonomy is every subcategory the gateway offers', () => {
    const all = SETTINGS.categories
    expect(isFullTaxonomy(all, all)).toBe(true)
    expect(isFullTaxonomy([...all].reverse(), all)).toBe(true)
    expect(isFullTaxonomy(SETTINGS.defaults.categories, all)).toBe(false)
    expect(isFullTaxonomy([], [])).toBe(false)
  })

  it('the full-taxonomy button selects all, and a second click gives back the selection of before', () => {
    const all = SETTINGS.categories
    const four = ['AnswerableWithoutEvidence', 'LexicalVagueness']
    const first = fullTaxonomyClick(four, all, null)
    expect(first).toEqual({ next: all, before: four })
    expect(fullTaxonomyClick(first.next, all, first.before)).toEqual({ next: four, before: null })
    // everything chosen by hand: nothing to give back, nothing changes
    expect(fullTaxonomyClick(all, all, null)).toEqual({ next: all, before: null })
  })

})

describe('operator mode', () => {
  it('needs ?operator=1, a gateway started with --operator and the right token (I5)', () => {
    expect(operatorMode('?operator=1', { pod: 'ok', operator: true, operator_ok: true })).toBe(true)
    expect(operatorMode('?dev=1&operator=1', { pod: 'unreachable', operator: true, operator_ok: true })).toBe(true)
    expect(operatorMode('?operator=1', { pod: 'ok', operator: true, operator_ok: false })).toBe(false)
    expect(operatorMode('?operator=1', { pod: 'ok', operator: true })).toBe(false)
    expect(operatorMode('?operator=1', { pod: 'ok', operator: false })).toBe(false)
    expect(operatorMode('?operator=1', null)).toBe(false)
    expect(operatorMode('', { pod: 'ok', operator: true, operator_ok: true })).toBe(false)
    expect(operatorMode('?operator=0', { pod: 'ok', operator: true, operator_ok: true })).toBe(false)
  })

  it('the requests of the dialog carry the token when there is one', async () => {
    const f = fetcherOf(json({ pod: 'ok', operator: true, operator_ok: true }))
    await getHealth(f, 'tok')
    expect((f.mock.calls[0][1] as RequestInit).headers).toMatchObject({ 'X-Operator-Token': 'tok' })
    const g = fetcherOf(json({ pod: 'ok', operator: true }))
    await getHealth(g, null)
    expect((g.mock.calls[0][1] as RequestInit).headers).not.toHaveProperty('X-Operator-Token')
  })
})
