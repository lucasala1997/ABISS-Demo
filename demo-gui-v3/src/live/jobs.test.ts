import { describe, expect, it, vi } from 'vitest'
import {
  ABSENT_MAX_MS,
  applyJobs,
  POLL_MS,
  chipText,
  createPoller,
  elapsed,
  formatElapsed,
  fetchJobs,
  isBusy,
  jobNote,
  latestByDb,
  nextDelay,
  parseJobs,
  readyTransitions,
  steps,
  retryJob,
  cancelJob,
  removeUpload,
  cardActions,
  jobLabel,
  openTarget,
  toastText,
  useJobsStore,
  type Job,
} from './jobs'

const job = (id: string, over: Partial<Job> = {}): Job => ({
  id,
  db_id: 'bikeshare',
  phase: 'queued',
  stage: null,
  message: 'Waiting in the queue',
  created: 100,
  started: null,
  finished: null,
  settings: {},
  script: '#!/bin/sh',
  connection_ok: true,
  ...over,
})

const json = (body: unknown, init: ResponseInit = {}) =>
  new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' }, ...init })

describe('parseJobs', () => {
  it('reads the jobs of the gateway, with the phases as it writes them (lowercase)', () => {
    const jobs = parseJobs([job('j1', { phase: 'validating', stage: 4 })])
    expect(jobs?.[0]).toMatchObject({ id: 'j1', phase: 'validating', stage: 4 })
  })

  it('is null for anything that is not a list of jobs', () => {
    expect(parseJobs({ error: 'Not found' })).toBeNull()
    expect(parseJobs([{ ...job('j1'), phase: 'QUEUED' }])).toBeNull()
    expect(parseJobs('<!doctype html>')).toBeNull()
  })
})

describe('latestByDb', () => {
  it('maps every database to its latest job', () => {
    const byDb = latestByDb([
      job('old', { db_id: 'bikeshare', created: 100, phase: 'failed' }),
      job('other', { db_id: 'clinic', created: 150 }),
      job('new', { db_id: 'bikeshare', created: 200, phase: 'validating', stage: 3 }),
    ])
    expect(Object.keys(byDb).sort()).toEqual(['bikeshare', 'clinic'])
    expect(byDb.bikeshare.id).toBe('new')
    expect(byDb.clinic.id).toBe('other')
  })

  it('is empty without jobs', () => {
    expect(latestByDb([])).toEqual({})
  })
})

describe('the note of a job in the database menu', () => {
  it('says the stage while validating, else the phase in a word', () => {
    expect(jobNote(job('j', { phase: 'queued' }))).toBe('queued')
    expect(jobNote(job('j', { phase: 'validating', stage: 4 }))).toBe('stage 4/10')
    expect(jobNote(job('j', { phase: 'validating', stage: null }))).toBe('validating')
    expect(jobNote(job('j', { phase: 'failed' }))).toBe('failed')
    expect(jobNote(job('j', { phase: 'generating' }))).toBe('writing')
    expect(jobNote(job('j', { phase: 'cancelled' }))).toBe('cancelled')
  })

  it('busy: from the queue to the import', () => {
    expect(['queued', 'sending', 'starting', 'generating', 'validating', 'importing'].every((p) => isBusy(job('j', { phase: p as Job['phase'] })))).toBe(true)
    expect(['ready', 'failed', 'cancelled'].some((p) => isBusy(job('j', { phase: p as Job['phase'] })))).toBe(false)
  })
})

describe('steps (the stepper of the progress panel)', () => {
  const states = (j: Job) => steps(j).map((s) => s.state)

  it('a queued job has only the conversion done', () => {
    expect(states(job('j'))).toEqual(['done', 'todo', 'todo', 'todo', 'todo', 'todo'])
  })

  it('a validating job is at validation, with its stage', () => {
    const s = steps(job('j', { phase: 'validating', stage: 6, started: 110 }))
    expect(s.map((x) => x.state)).toEqual(['done', 'done', 'done', 'active', 'todo', 'todo'])
    expect(s[3].label).toBe('Validation stage 6/10')
  })

  it('a ready job has every step done', () => {
    expect(states(job('j', { phase: 'ready', started: 110, finished: 900 }))).toEqual(['done', 'done', 'done', 'done', 'done', 'done'])
  })

  it('a failed job shows where it stopped', () => {
    expect(states(job('j', { phase: 'failed', stage: 2, started: 110, finished: 300 }))).toEqual(['done', 'done', 'done', 'failed', 'todo', 'todo'])
    expect(states(job('j', { phase: 'failed', started: null, finished: 300 }))).toEqual(['done', 'failed', 'todo', 'todo', 'todo', 'todo'])
    expect(states(job('j', { phase: 'failed', started: 110, finished: 300, message: 'Import failed: bad file' }))).toEqual(['done', 'done', 'done', 'done', 'failed', 'todo'])
    // the run folder left the pod before its import (fix wave 2): the import failed, not the validation
    expect(states(job('j', { phase: 'failed', started: 110, finished: 300, stage: 10, message: "The run's files are no longer on the pod" }))).toEqual(['done', 'done', 'done', 'done', 'failed', 'todo'])
  })
})

describe('fetchJobs: an absent gateway is null, never an error', () => {
  it('reads the jobs', async () => {
    const f = vi.fn(async () => json([job('j1')]))
    expect((await fetchJobs(f as unknown as typeof fetch))?.map((j) => j.id)).toEqual(['j1'])
    expect(f).toHaveBeenCalledWith('api/jobs', expect.objectContaining({ cache: 'no-store' }))
  })

  it('network error, HTTP error, an HTML page or a body that is not jobs: null', async () => {
    const cases: (() => Promise<Response>)[] = [
      async () => {
        throw new TypeError('Failed to fetch')
      },
      async () => new Response('not found', { status: 404 }),
      async () => new Response('bad gateway', { status: 502 }),
      async () => new Response('<!doctype html><html></html>', { status: 200, headers: { 'Content-Type': 'text/html' } }),
      async () => new Response('{not json', { status: 200, headers: { 'Content-Type': 'application/json' } }),
      async () => json({ error: 'nope' }),
    ]
    for (const c of cases) expect(await fetchJobs(c as unknown as typeof fetch)).toBeNull()
  })
})

describe('polling', () => {
  it('every 3 s while the gateway answers; backs off up to a minute when it does not', () => {
    expect(nextDelay(POLL_MS, true)).toBe(POLL_MS)
    expect(nextDelay(POLL_MS, false)).toBe(2 * POLL_MS)
    expect(nextDelay(ABSENT_MAX_MS, false)).toBe(ABSENT_MAX_MS)
    expect(nextDelay(ABSENT_MAX_MS, true)).toBe(POLL_MS)
  })

  it('without a gateway: no jobs, not available, and the waits grow', async () => {
    const delays: number[] = []
    const updates: { available: boolean; jobs: Job[] }[] = []
    const poller = createPoller({
      fetchJobs: async () => null,
      schedule: (_fn, ms) => {
        delays.push(ms)
        return 0
      },
      onUpdate: (available, jobs) => updates.push({ available, jobs }),
    })
    for (let i = 0; i < 6; i++) await poller.tick()
    expect(updates.every((u) => !u.available && u.jobs.length === 0)).toBe(true)
    expect(delays).toEqual([6000, 12000, 24000, 48000, 60000, 60000])
  })

  it('back to every 3 s as soon as the gateway answers', async () => {
    const delays: number[] = []
    let up = false
    const poller = createPoller({
      fetchJobs: async () => (up ? [job('j1')] : null),
      schedule: (_fn, ms) => {
        delays.push(ms)
        return 0
      },
      onUpdate: () => {},
    })
    await poller.tick()
    await poller.tick()
    up = true
    await poller.tick()
    expect(delays).toEqual([6000, 12000, 3000])
  })

  it('stop: no more ticks scheduled', async () => {
    const schedule = vi.fn(() => 0)
    const poller = createPoller({ fetchJobs: async () => [], schedule, cancel: () => {}, onUpdate: () => {} })
    poller.stop()
    await poller.tick()
    expect(schedule).not.toHaveBeenCalled()
  })
})

describe('readyTransitions', () => {
  it('the jobs seen not ready in this session that are now ready', () => {
    const seen = { a: 'importing', b: 'ready', c: 'validating' } as const
    const now = [job('a', { phase: 'ready' }), job('b', { phase: 'ready' }), job('c', { phase: 'validating' }), job('d', { phase: 'ready' })]
    expect(readyTransitions(seen, now).map((j) => j.id)).toEqual(['a'])
  })

  it('nothing on the first poll after a page load', () => {
    expect(readyTransitions({}, [job('a', { phase: 'ready' })])).toEqual([])
  })
})

describe('elapsed time and the chip', () => {
  it('from the start (or, in the queue, from the submit) to the end or now', () => {
    expect(elapsed(job('j', { created: 100 }), 142)).toBe(42)
    expect(elapsed(job('j', { phase: 'validating', created: 100, started: 160 }), 400)).toBe(240)
    expect(elapsed(job('j', { phase: 'ready', created: 100, started: 160, finished: 1360 }), 9999)).toBe(1200)
    expect(elapsed(job('j', { created: 100 }), 50)).toBe(0)
  })

  it('formats as m:ss, h:mm:ss past an hour', () => {
    expect(formatElapsed(0)).toBe('0:00')
    expect(formatElapsed(75.6)).toBe('1:15')
    expect(formatElapsed(3725)).toBe('1:02:05')
  })

  it('the chip counts the databases at work, else those that failed', () => {
    expect(chipText([])).toBeNull()
    expect(chipText([job('a', { phase: 'validating' })])).toBe('1 database processing')
    expect(chipText([job('a'), job('b', { db_id: 'x', phase: 'starting' }), job('c', { db_id: 'y', phase: 'failed' })])).toBe('2 databases processing')
    expect(chipText([job('c', { phase: 'failed' })])).toBe('1 failed')
    expect(chipText([job('c', { phase: 'ready' })])).toBe('1 uploaded')
  })
})

describe('applyJobs (a poll into the store)', () => {
  const reset = () => useJobsStore.setState({ available: false, jobs: [], seen: {}, pendingReady: [], toasts: [], lastReloadOk: null })
  /** a reload that reports whether it swapped the data in, and what the data holds after it */
  const deps = (inData: string[], results: boolean[]) => {
    const calls: string[] = []
    const data = new Set<string>()
    return {
      calls,
      data,
      reload: async () => {
        const ok = results.shift() ?? true
        calls.push(`reload ${ok ? 'ok' : 'failed'}, toasts ${useJobsStore.getState().toasts.length}`)
        if (ok) for (const id of inData) data.add(id)
        return ok
      },
      inData: () => [...data],
      now: () => 1000,
    }
  }

  it('a job that turns ready in this session: the demo JSON is reloaded, then the toast shows', async () => {
    reset()
    const d = deps(['clinic'], [true])
    d.data.add('bikeshare')
    await applyJobs(true, [job('a', { phase: 'ready' }), job('b', { db_id: 'clinic', phase: 'importing' })], d)
    expect(d.calls).toEqual([])
    expect(useJobsStore.getState()).toMatchObject({ available: true, toasts: [] })
    await applyJobs(true, [job('a', { phase: 'ready' }), job('b', { db_id: 'clinic', phase: 'ready' })], d)
    expect(d.calls).toEqual(['reload ok, toasts 0'])
    expect(useJobsStore.getState().toasts).toEqual([{ id: 'b:ready', kind: 'ready', db_id: 'clinic' }])
  })

  it('no toast when the reload failed; the next poll reloads again and then shows it', async () => {
    reset()
    const d = deps(['clinic'], [false, true])
    await applyJobs(true, [job('b', { db_id: 'clinic', phase: 'importing' })], d)
    await applyJobs(true, [job('b', { db_id: 'clinic', phase: 'ready' })], d)
    expect(useJobsStore.getState().toasts).toEqual([])
    await applyJobs(true, [job('b', { db_id: 'clinic', phase: 'ready' })], d)
    expect(d.calls).toEqual(['reload failed, toasts 0', 'reload ok, toasts 0'])
    expect(useJobsStore.getState().toasts).toEqual([{ id: 'b:ready', kind: 'ready', db_id: 'clinic' }])
  })

  it('a ready job whose database is not in the data reloads it even without a transition (page loaded before the import)', async () => {
    reset()
    const d = deps(['clinic'], [true])
    await applyJobs(true, [job('b', { db_id: 'clinic', phase: 'ready' })], d)
    expect(d.calls).toEqual(['reload ok, toasts 0'])
    expect(useJobsStore.getState().toasts).toEqual([])
    // in the data now: no more reloads
    await applyJobs(true, [job('b', { db_id: 'clinic', phase: 'ready' })], d)
    expect(d.calls).toHaveLength(1)
  })

  it('a database still missing after a good reload (import not done) is reloaded again at most every 15 s', async () => {
    reset()
    let t = 1000
    const d = { ...deps([], [true, true, true]), now: () => t }
    await applyJobs(true, [job('b', { db_id: 'clinic', phase: 'ready' })], d)
    t += 3000
    await applyJobs(true, [job('b', { db_id: 'clinic', phase: 'ready' })], d)
    expect(d.calls).toHaveLength(1)
    t += 15_000
    await applyJobs(true, [job('b', { db_id: 'clinic', phase: 'ready' })], d)
    expect(d.calls).toHaveLength(2)
  })

  it('the gateway gone: no jobs, not available, and what was seen is kept for when it comes back', async () => {
    reset()
    useJobsStore.setState({ available: true, jobs: [job('b', { phase: 'validating' })], seen: { b: 'validating' } })
    const d = deps([], [])
    await applyJobs(false, [], d)
    expect(useJobsStore.getState()).toMatchObject({ available: false, jobs: [], seen: { b: 'validating' } })
    expect(d.calls).toEqual([])
  })
})

describe('retryJob', () => {
  it('POST /api/jobs/<id>/retry, then polls at once', async () => {
    useJobsStore.setState({ actionError: 'old' })
    const f = vi.fn(async () => json(job('new'), { status: 201 }))
    const polled = vi.fn(async () => {})
    await retryJob(job('old id'), f as unknown as typeof fetch, polled)
    expect(f).toHaveBeenCalledWith('api/jobs/old%20id/retry', expect.objectContaining({ method: 'POST' }))
    expect(polled).toHaveBeenCalled()
    expect(useJobsStore.getState().actionError).toBeNull()
  })

  it('an error of the gateway is shown in one line', async () => {
    const f = async () => json({ error: 'This job ran an edited run.sh; retrying it is only possible in operator mode' }, { status: 403 })
    await retryJob(job('x'), f as unknown as typeof fetch, async () => {})
    expect(useJobsStore.getState().actionError).toMatch(/operator mode/)
    await retryJob(job('x'), (async () => {
      throw new TypeError('Failed to fetch')
    }) as unknown as typeof fetch, async () => {})
    expect(useJobsStore.getState().actionError).toBe('The gateway cannot be reached')
  })
})

describe('cancelJob (I4)', () => {
  it('POST /api/jobs/<id>/cancel with the operator token when there is one, then polls at once', async () => {
    useJobsStore.setState({ actionError: 'old' })
    const f = vi.fn(async () => json(job('a', { phase: 'cancelled' })))
    const polled = vi.fn(async () => {})
    await cancelJob(job('a b'), f as unknown as typeof fetch, polled, 'tok')
    expect(f).toHaveBeenCalledWith('api/jobs/a%20b/cancel', { method: 'POST', headers: { 'X-Operator-Token': 'tok' } })
    expect(polled).toHaveBeenCalled()
    expect(useJobsStore.getState().actionError).toBeNull()
  })

  it('a refusal is shown in one line', async () => {
    const f = async () => json({ error: 'Job x is importing and cannot be cancelled' }, { status: 409 })
    await cancelJob(job('x'), f as unknown as typeof fetch, async () => {}, null)
    expect(useJobsStore.getState().actionError).toBe('Job x is importing and cannot be cancelled')
  })
})

describe('removeUpload (I4)', () => {
  it('DELETE /api/uploads/<db>, then the data and the jobs are reloaded', async () => {
    useJobsStore.setState({ actionError: 'old' })
    const f = vi.fn(async () => json({ deleted: 'my db' }))
    const reload = vi.fn(async () => true)
    const poll = vi.fn(async () => {})
    await removeUpload('my db', { fetcher: f as unknown as typeof fetch, reload, poll, token: 'tok' })
    expect(f).toHaveBeenCalledWith('api/uploads/my%20db', { method: 'DELETE', headers: { 'X-Operator-Token': 'tok' } })
    expect(reload).toHaveBeenCalled()
    expect(poll).toHaveBeenCalled()
    expect(useJobsStore.getState().actionError).toBeNull()
  })

  it('404 is already gone; a refusal (a finished database, not the operator) is shown and nothing reloads', async () => {
    const reload = vi.fn(async () => true)
    const poll = vi.fn(async () => {})
    await removeUpload('x', { fetcher: (async () => json({ error: 'gone' }, { status: 404 })) as unknown as typeof fetch, reload, poll, token: null })
    expect(reload).toHaveBeenCalledTimes(1)
    const refuse = async () => json({ error: "'x' has a finished benchmark: only the operator can remove it" }, { status: 403 })
    await removeUpload('x', { fetcher: refuse as unknown as typeof fetch, reload, poll, token: null })
    expect(useJobsStore.getState().actionError).toMatch(/only the operator/)
    expect(reload).toHaveBeenCalledTimes(1)
    await removeUpload('x', {
      fetcher: (async () => {
        throw new TypeError('Failed to fetch')
      }) as unknown as typeof fetch,
      reload,
      poll,
      token: null,
    })
    expect(useJobsStore.getState().actionError).toBe('The gateway cannot be reached')
  })
})

describe('cardActions: the buttons of a card (I4)', () => {
  it('a running job can be cancelled; a stopped one retried or removed', () => {
    expect(cardActions(job('a', { phase: 'generating' }), false)).toEqual(['cancel'])
    expect(cardActions(job('a', { phase: 'importing' }), false)).toEqual(['cancel']) // an import stuck on the pod
    expect(cardActions(job('a', { phase: 'failed' }), false)).toEqual(['retry', 'remove'])
    expect(cardActions(job('a', { phase: 'cancelled' }), false)).toEqual(['retry', 'remove'])
  })

  it('a ready database is removed by the operator only', () => {
    expect(cardActions(job('a', { phase: 'ready' }), false)).toEqual(['open'])
    expect(cardActions(job('a', { phase: 'ready' }), true)).toEqual(['remove', 'open'])
  })
})

describe('a collection job (an upload of several databases, one job)', () => {
  const coll = (over: Partial<Job> = {}) => job('c', { db_id: 'toys', databases: ['bikeshare_toy', 'healthtech_toy'], ...over })

  it('the chip counts its databases', () => {
    expect(chipText([coll({ phase: 'validating' })])).toBe('2 databases processing')
    expect(chipText([coll({ phase: 'validating' }), job('a', { db_id: 'x', phase: 'queued' })])).toBe('3 databases processing')
    expect(chipText([coll({ phase: 'ready' })])).toBe('2 uploaded')
  })

  it('its toast says "<collection>: 2 databases ready", that of one database "<db> is ready"', () => {
    expect(toastText({ db_id: 'toys', databases: ['a', 'b'] })).toEqual({ name: 'toys', text: ': 2 databases ready' })
    expect(toastText({ db_id: 'clinic' })).toEqual({ name: 'clinic', text: ' is ready' })
  })

  it('Open goes to the collection (its first database), Open of one database to Uploaded › it', () => {
    expect(openTarget(coll({ phase: 'ready' }))).toEqual({ collection: 'toys' })
    expect(openTarget(job('b', { db_id: 'clinic', phase: 'ready' }))).toEqual({ collection: 'Uploaded', db: 'clinic' })
  })

  it('turns ready: the reload brings the collection in, and the toast carries its databases', async () => {
    useJobsStore.setState({ available: false, jobs: [], seen: {}, pendingReady: [], toasts: [], lastReloadOk: null })
    const data = new Set<string>()
    const deps = { reload: async () => (data.add('toys'), true), inData: () => [...data], now: () => 1000 }
    await applyJobs(true, [coll({ phase: 'importing' })], deps)
    await applyJobs(true, [coll({ phase: 'ready' })], deps)
    expect(useJobsStore.getState().toasts).toEqual([{ id: 'c:ready', kind: 'ready', db_id: 'toys', databases: ['bikeshare_toy', 'healthtech_toy'] }])
  })

  it('parses the databases of a job, and a job of a gateway before them', () => {
    expect(parseJobs([{ ...coll(), databases: ['a', 'b'] }])?.[0].databases).toEqual(['a', 'b'])
    expect(parseJobs([{ ...job('x'), databases: null }])?.[0].databases).toBeNull()
    const old: Record<string, unknown> = { ...coll() }
    delete old.databases
    expect(parseJobs([old])?.[0].databases).toBeUndefined()
  })
})

describe('display names: a job shows the name as the visitor typed it', () => {
  it('the toast, the card and Open use the label; an older job without one shows its id', () => {
    const c = job('c', { db_id: 'datahealth_dbs', label: 'DataHealth_DBs', databases: ['healthtech', 'manufacturing'], phase: 'ready' })
    expect(toastText({ db_id: 'datahealth_dbs', label: 'DataHealth_DBs', databases: ['a', 'b'] })).toEqual({ name: 'DataHealth_DBs', text: ': 2 databases ready' })
    expect(jobLabel(c)).toBe('DataHealth_DBs')
    expect(jobLabel(job('o', { db_id: 'old_db' }))).toBe('old_db')
    expect(jobLabel(job('n', { db_id: 'old_db', label: null }))).toBe('old_db')
    expect(openTarget(c)).toEqual({ collection: 'datahealth_dbs' })
  })

  it('the toast of a job that turns ready carries its label', async () => {
    useJobsStore.setState({ available: false, jobs: [], seen: {}, pendingReady: [], toasts: [], lastReloadOk: null })
    const data = new Set<string>()
    const deps = { reload: async () => (data.add('datahealth_dbs'), true), inData: () => [...data], now: () => 1000 }
    const c = (phase: Job['phase']) => job('c', { db_id: 'datahealth_dbs', label: 'DataHealth_DBs', databases: ['a1', 'b2'], phase })
    await applyJobs(true, [c('importing')], deps)
    await applyJobs(true, [c('ready')], deps)
    expect(useJobsStore.getState().toasts).toEqual([{ id: 'c:ready', kind: 'ready', db_id: 'datahealth_dbs', label: 'DataHealth_DBs', databases: ['a1', 'b2'] }])
  })
})

describe('the benchmark of a job (gateway v4)', () => {
  const reset = () => useJobsStore.setState({ jobs: [], seen: {}, pendingReady: [], toasts: [], lastReloadOk: null, available: false })
  const deps = () => {
    const data = new Set<string>()
    const calls: string[] = []
    return {
      calls,
      data,
      reload: async () => {
        calls.push('reload')
        data.add('clinic')
        return true
      },
      inData: () => [...data],
      now: () => 1000,
    }
  }

  it('benchmarking is busy and can be cancelled; its database opens meanwhile', () => {
    const j = job('b', { phase: 'benchmarking', benchmark: true, generation_imported: true })
    expect(isBusy(j)).toBe(true)
    expect(jobNote(j)).toBe('benchmarking')
    expect(cardActions(j, false)).toEqual(['cancel', 'open'])
  })

  it('a failed benchmark keeps its questions: retry, remove and open', () => {
    const j = job('b', { phase: 'failed', benchmark: true, generation_imported: true, message: 'Benchmark failed: boom' })
    expect(cardActions(j, false)).toEqual(['retry', 'remove', 'open'])
    expect(cardActions(job('c', { phase: 'failed', message: 'boom' }), false)).toEqual(['retry', 'remove'])
  })

  it('the stepper has the step Benchmark for a job that benchmarks, and not for one that does not', () => {
    const labels = (j: Job) => steps(j).map((s) => `${s.key}:${s.state}`)
    expect(labels(job('b', { phase: 'benchmarking', benchmark: true, generation_imported: true, started: 1 }))).toEqual([
      'Converted:done', 'Models ready:done', 'Candidates written:done', 'Validation:done', 'Import:done', 'Benchmark:active', 'Ready:todo',
    ])
    expect(labels(job('b', { phase: 'ready', benchmark: true, generation_imported: true, started: 1 }))).toContain('Benchmark:done')
    expect(labels(job('b', { phase: 'failed', benchmark: true, generation_imported: true, started: 1, message: 'Benchmark failed: x' }))).toContain('Benchmark:failed')
    expect(labels(job('b', { phase: 'failed', benchmark: true, started: 1, message: 'Dialogue import failed: x' }))).toContain('Benchmark:failed')
    // an older gateway, or a job without accepted questions: no step Benchmark
    expect(steps(job('b', { phase: 'ready', started: 1 })).map((s) => s.key)).not.toContain('Benchmark')
    expect(steps(job('b', { phase: 'validating', stage: 3, started: 1 })).map((s) => s.key)).not.toContain('Benchmark')
  })

  it('turning benchmarking reloads the data and toasts the questions; turning ready reloads again and replaces the toast', async () => {
    reset()
    const d = deps()
    await applyJobs(true, [job('b', { db_id: 'clinic', phase: 'importing', benchmark: true })], d)
    await applyJobs(true, [job('b', { db_id: 'clinic', phase: 'benchmarking', benchmark: true, generation_imported: true })], d)
    expect(d.calls).toEqual(['reload'])
    expect(useJobsStore.getState().toasts).toEqual([{ id: 'b:questions', kind: 'questions', db_id: 'clinic' }])
    expect(toastText(useJobsStore.getState().toasts[0])).toEqual({ name: 'clinic', text: ': questions ready, benchmark running' })
    await applyJobs(true, [job('b', { db_id: 'clinic', phase: 'benchmarking', benchmark: true, generation_imported: true })], d)
    expect(d.calls).toEqual(['reload'])
    await applyJobs(true, [job('b', { db_id: 'clinic', phase: 'ready', benchmark: true, generation_imported: true })], d)
    expect(d.calls).toEqual(['reload', 'reload'])
    expect(useJobsStore.getState().toasts).toEqual([{ id: 'b:ready', kind: 'ready', db_id: 'clinic' }])
  })

  it('a benchmarking job whose database is not in the data reloads it (page loaded before the import of its questions)', async () => {
    reset()
    const d = deps()
    await applyJobs(true, [job('b', { db_id: 'clinic', phase: 'benchmarking', generation_imported: true })], d)
    expect(d.calls).toEqual(['reload'])
  })

  it('readyTransitions: a change into benchmarking or into ready', () => {
    const seen = { a: 'importing', b: 'benchmarking', c: 'ready' } as const
    const jobs = [job('a', { phase: 'benchmarking' }), job('b', { phase: 'ready' }), job('c', { phase: 'ready' })]
    expect(readyTransitions(seen, jobs).map((j) => j.id)).toEqual(['a', 'b'])
  })

  it('parses the jobs of a v4 gateway', () => {
    expect(parseJobs([{ ...job('b', { phase: 'benchmarking' }), benchmark: true, generation_imported: true, bench_attempt: 1, bench_started: 5, bench_done: false }])).not.toBeNull()
  })
})

describe('the candidates of a run at work (partial imports, v4)', () => {
  const reset = () => useJobsStore.setState({ jobs: [], seen: {}, seenPartial: {}, pendingReady: [], toasts: [], lastReloadOk: null, available: false })
  const deps = () => {
    const data = new Set<string>()
    const calls: string[] = []
    return {
      calls,
      data,
      reload: async () => {
        calls.push('reload')
        data.add('clinic')
        return true
      },
      inData: () => [...data],
      now: () => 1000,
    }
  }

  it('each step of the run reloads the data; the first one toasts the candidates', async () => {
    reset()
    const d = deps()
    const at = (phase: Job['phase'], partial_stage: number | null) => job('b', { db_id: 'clinic', phase, partial_stage, benchmark: true })
    await applyJobs(true, [at('generating', null)], d)
    await applyJobs(true, [at('generating', -1)], d)
    expect(d.calls).toEqual(['reload'])
    expect(useJobsStore.getState().toasts).toEqual([{ id: 'b:candidates', kind: 'candidates', db_id: 'clinic' }])
    expect(toastText(useJobsStore.getState().toasts[0]).text).toBe(': first candidates written, validation running')
    await applyJobs(true, [at('validating', -1)], d)
    expect(d.calls).toEqual(['reload']) // no new step
    await applyJobs(true, [at('validating', 3)], d)
    expect(d.calls).toEqual(['reload', 'reload'])
    expect(useJobsStore.getState().toasts).toHaveLength(1) // one toast for the candidates
    await applyJobs(true, [{ ...at('benchmarking', 10), generation_imported: true }], d)
    expect(useJobsStore.getState().toasts).toEqual([{ id: 'b:questions', kind: 'questions', db_id: 'clinic' }])
  })

  it('while it validates with candidates in, the database opens and the job can be cancelled', () => {
    const j = job('b', { phase: 'validating', partial_stage: 4, stage: 5 })
    expect(cardActions(j, false)).toEqual(['cancel', 'open'])
    expect(cardActions(job('c', { phase: 'validating', stage: 5 }), false)).toEqual(['cancel'])
  })
})
