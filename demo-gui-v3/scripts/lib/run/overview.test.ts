import path from 'node:path'
import { describe, expect, it } from 'vitest'
import { parseDemoData, type CategoryMode } from '../../../src/data/schema'
import { ROOT, readJson } from '../cli'
import { setModeSees, setOverview } from './apply'

const demo = () => readJson(path.join(ROOT, 'tests/fixtures/demo_april.json'))

describe('setOverview', () => {
  it('writes the accepted formats and the note on the taxonomy, each with its source', () => {
    const d = setOverview(demo(), { formats: ['.sqlite', '.db'], formatsSource: 'x', taxonomyOrigin: 't', taxonomySource: 'y' })
    expect(parseDemoData(d).ok).toBe(true)
    expect(d.overview).toEqual({ input_formats: { items: ['.sqlite', '.db'], source: 'x' }, taxonomy_origin: { text: 't', source: 'y' } })
  })

  it('changes only the part it is given', () => {
    const first = setOverview(demo(), { formats: ['.sqlite'], formatsSource: 'x' })
    const d = setOverview(first, { taxonomyOrigin: 't', taxonomySource: 'y' })
    expect(d.overview?.input_formats?.items).toEqual(['.sqlite'])
    expect(d.overview?.taxonomy_origin?.text).toBe('t')
  })

  it('refuses a text with a working name of the group', () => {
    expect(() => setOverview(demo(), { taxonomyOrigin: 'as in release B', taxonomySource: 'y' })).toThrow(/release B/)
    expect(() => setOverview(demo(), { formats: ['.sqlite'] })).toThrow(/source/)
  })
})

describe('setModeSees', () => {
  it('changes what one category mode says the system sees, and nothing else', () => {
    const before = demo()
    const d = setModeSees(before, 'predicted', 'its own guess of the subcategory')
    expect(parseDemoData(d).ok).toBe(true)
    const modes = (x: typeof d) => x.category_modes as CategoryMode[]
    expect(modes(d).find((m) => m.id === 'predicted')?.system_sees).toBe('its own guess of the subcategory')
    expect(modes(d).filter((m) => m.id !== 'predicted')).toEqual(modes(before).filter((m) => m.id !== 'predicted'))
  })

  it('refuses a mode the demo does not have, an empty text and a working name of the group', () => {
    expect(() => setModeSees(demo(), 'oracle', 'x')).toThrow(/oracle/)
    expect(() => setModeSees(demo(), 'predicted', ' ')).toThrow(/empty/)
    expect(() => setModeSees(demo(), 'predicted', 'the label of R5')).toThrow(/R5/)
  })
})
