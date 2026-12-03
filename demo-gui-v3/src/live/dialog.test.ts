import { describe, expect, it, vi } from 'vitest'
import type { ApiResult } from './api'
import { countLine, schemaGroups, scriptEditor, scriptToSend, startGeneration } from './dialog'
import type { Job } from './jobs'

const job: Job = { id: 'j1', db_id: 'bikeshare_toy', phase: 'queued', stage: null, message: '', created: 1, started: null, finished: null, settings: {}, script: '', connection_ok: true }
const ok: ApiResult<Job> = { ok: true, data: job }
const refused: ApiResult<Job> = { ok: false, status: 400, error: 'The upload was removed' }

describe('the count line of the form', () => {
  it('predicts the candidates the Results tile counts, with the questions of both readings', () => {
    expect(countLine({ candidates: 12, questions: 18 })).toBe('≈ 12 candidates (18 questions: ambiguous ones have two readings)')
  })

  it('without ambiguous subcategories the two counts are one', () => {
    expect(countLine({ candidates: 6, questions: 6 })).toBe('≈ 6 candidates')
    expect(countLine({ candidates: 1, questions: 2 })).toBe('≈ 1 candidate (2 questions: ambiguous ones have two readings)')
  })
})

describe('the run.sh editor of operator mode', () => {
  it('is disabled until the generated script has arrived: no edit starts from an empty buffer', () => {
    expect(scriptEditor(null, null)).toEqual({ value: '', disabled: true })
    expect(scriptEditor(undefined, null)).toEqual({ value: '', disabled: true })
    expect(scriptEditor('#!/bin/bash\n', null)).toEqual({ value: '#!/bin/bash\n', disabled: false })
  })

  it('shows the edited script once there is one', () => {
    expect(scriptEditor('#!/bin/bash\n', '#!/bin/bash\necho hi\n')).toEqual({ value: '#!/bin/bash\necho hi\n', disabled: false })
    expect(scriptEditor(null, '#!/bin/bash\necho hi\n')).toEqual({ value: '#!/bin/bash\necho hi\n', disabled: false })
  })

  it('an edited script is sent only in operator mode', () => {
    expect(scriptToSend(true, 'echo hi')).toBe('echo hi')
    expect(scriptToSend(true, null)).toBeUndefined()
    expect(scriptToSend(false, 'echo hi')).toBeUndefined()
  })
})

describe('starting the generation', () => {
  const deps = (post: ApiResult<Job>, mounted: boolean) => ({
    post: vi.fn(async () => post),
    mounted: vi.fn(() => mounted),
    refresh: vi.fn(),
    discard: vi.fn(),
  })

  it('a start polls the jobs at once', async () => {
    const d = deps(ok, true)
    expect(await startGeneration(d)).toEqual(ok)
    expect(d.refresh).toHaveBeenCalledTimes(1)
    expect(d.discard).not.toHaveBeenCalled()
  })

  it('a start that succeeds after the dialog closed still polls the jobs, and keeps the upload', async () => {
    const d = deps(ok, false)
    await startGeneration(d)
    expect(d.refresh).toHaveBeenCalledTimes(1)
    expect(d.discard).not.toHaveBeenCalled()
  })

  it('a start that fails after the dialog closed removes the upload', async () => {
    const d = deps(refused, false)
    expect(await startGeneration(d)).toEqual(refused)
    expect(d.discard).toHaveBeenCalledTimes(1)
    expect(d.refresh).not.toHaveBeenCalled()
  })

  it('a start that fails in the open dialog keeps the upload for another try', async () => {
    const d = deps(refused, true)
    await startGeneration(d)
    expect(d.discard).not.toHaveBeenCalled()
    expect(d.refresh).not.toHaveBeenCalled()
  })
})

describe('the count line of a collection', () => {
  it('says over how many databases the candidates are (the gateway counts them all)', () => {
    expect(countLine({ candidates: 24, questions: 36 }, 2)).toBe('≈ 24 candidates (36 questions: ambiguous ones have two readings) over 2 databases')
    expect(countLine({ candidates: 12, questions: 18 }, 1)).toBe('≈ 12 candidates (18 questions: ambiguous ones have two readings)')
  })
})

describe('the schema of a collection', () => {
  it('is read per database', () => {
    const t = (name: string) => ({ name, columns: [], rows: 1, keys: [] })
    expect(schemaGroups({ upload_id: 'u', db_id: 'toys', source_format: 'collection', tables: [], warnings: [], collection: true, databases: [
      { db_id: 'alpha', source_format: 'sqlite', tables: [t('a'), t('b')], warnings: [] },
      { db_id: 'beta', source_format: 'csv', tables: [t('c')], warnings: ['w'] },
    ] })).toEqual([
      { name: 'alpha', format: 'sqlite', tables: [t('a'), t('b')], warnings: [] },
      { name: 'beta', format: 'csv', tables: [t('c')], warnings: ['w'] },
    ])
    expect(schemaGroups({ upload_id: 'u', db_id: 'one', source_format: 'csv', tables: [t('a')], warnings: [] })).toEqual([{ name: 'one', format: 'csv', tables: [t('a')], warnings: [] }])
  })
})
