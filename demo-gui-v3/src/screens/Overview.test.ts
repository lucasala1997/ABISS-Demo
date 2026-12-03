import fs from 'node:fs'
import path from 'node:path'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it, vi } from 'vitest'
import { DataContext } from '../data/context'
import { parseDemoData } from '../data/schema'

vi.mock('../live/jobs', () => ({ useJobs: () => ({ available: false }) }))
vi.mock('../data/detail', () => ({ useDialogues: () => ({ status: 'loading' }) }))

import { Overview } from './Overview'

const NOTE = 'The taxonomy combines categories from prior work with problems we expect next, such as conflicting business rules.'

describe('Overview', () => {
  it('does not show the taxonomy origin note under the taxonomy, even when the data carries one', () => {
    const parsed = parseDemoData(JSON.parse(fs.readFileSync(path.resolve(__dirname, '../../tests/fixtures/demo_april.json'), 'utf8')))
    if (!parsed.ok) throw new Error('fixture does not parse')
    const d = { ...parsed.data, overview: { ...parsed.data.overview, taxonomy_origin: { text: NOTE, source: 'Draft from the meeting of 9 Nov 2026, to be reviewed with Giovanni' } } }
    const html = renderToStaticMarkup(createElement(DataContext.Provider, { value: d }, createElement(Overview)))
    expect(html).toContain('Taxonomy of questions')
    expect(html).not.toContain('combines categories')
    expect(html).not.toContain('conflicting business rules')
  })
})
