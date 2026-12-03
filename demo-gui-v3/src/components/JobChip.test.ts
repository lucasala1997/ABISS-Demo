import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import type { Job } from '../live/jobs'
import { JobChipView } from './JobChip'

const job = (id: string, over: Partial<Job> = {}): Job => ({ id, db_id: id, phase: 'validating', stage: 3, message: '', created: 1, started: 2, finished: null, settings: {}, script: '', connection_ok: true, ...over })
const html = (jobs: Job[], available = true) => renderToStaticMarkup(createElement(JobChipView, { jobs, available, open: false, onToggle: () => {} }))

describe('JobChip', () => {
  it('nothing without a gateway, as in v2', () => {
    expect(html([job('a')], false)).toBe('')
  })

  it('nothing when the gateway has no job', () => {
    expect(html([])).toBe('')
  })

  it('the databases processing, with the spinner', () => {
    const out = html([job('a')])
    expect(out).toContain('1 database processing')
    expect(out).toContain('job-spinner')
  })

  it('only failed ones: the count of failures, no spinner', () => {
    const out = html([job('a', { phase: 'failed' })])
    expect(out).toContain('1 failed')
    expect(out).not.toContain('job-spinner')
  })
})
