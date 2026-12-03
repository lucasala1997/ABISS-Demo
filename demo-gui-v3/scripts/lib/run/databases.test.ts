import path from 'node:path'
import { describe, expect, it } from 'vitest'
import { ROOT } from '../cli'
import { descriptionText, descriptionsSha256, fileSha256, parseCsv, readDatabase } from './databases'

const TINY = path.join(ROOT, 'tests/fixtures/db_cut/tiny')

describe('readDatabase', () => {
  const tables = readDatabase(TINY, 'tiny')
  const t = tables.find((x) => x.name === 't')!

  it('reads every table with its CREATE TABLE statement, in the order of the database', () => {
    expect(tables.map((x) => x.name)).toEqual(['owner', 't'])
    expect(t.create_sql).toMatch(/^CREATE TABLE t/)
  })

  it('reads columns, types, primary and foreign keys', () => {
    expect(t.columns.map((c) => [c.name, c.type, c.pk])).toEqual([['id', 'INTEGER', true], ['name', 'TEXT', false], ['note', 'TEXT', false], ['owner_id', 'INTEGER', false]])
    expect(t.foreign_keys).toEqual([{ column: 'owner_id', ref_table: 'owner', ref_column: 'owner_id' }])
  })

  it('reads the first five rows, as the prompts show them', () => {
    expect(t.sample_rows?.columns).toEqual(['id', 'name', 'note', 'owner_id'])
    expect(t.sample_rows?.rows).toHaveLength(5)
    expect(t.sample_rows?.rows[0]).toEqual([1, 'a', null, 1])
  })

  it('describes a column only where the description file says more than its name', () => {
    const text = (name: string) => t.columns.find((c) => c.name === name)?.description
    expect(text('id')).toBe('identifier. A unique identifier of the row')
    expect(text('name')).toBeUndefined()
    expect(text('note')).toBe('Values: free text may be empty')
    expect(text('owner_id')).toBeUndefined()
  })
})

describe('descriptionText', () => {
  it('joins the expanded name, the description and the values', () => {
    expect(descriptionText('event_date', 'event date', 'The date the event took place', 'e.g. 2020-03-10')).toBe('The date the event took place. Values: e.g. 2020-03-10')
    expect(descriptionText('type', 'kind', 'The kind of event', '')).toBe('kind. The kind of event')
    expect(descriptionText('event_name', 'event name', 'Event Name', '')).toBeNull()
  })
})

describe('parseCsv', () => {
  it('reads quoted fields with commas, quotes and line breaks', () => {
    expect(parseCsv('a,b\n"x, y","say ""hi""\nthere"\n')).toEqual([['a', 'b'], ['x, y', 'say "hi"\nthere']])
  })
})

describe('hashes of the run', () => {
  it('hashes a database file and its description files, and gives null without descriptions', () => {
    expect(fileSha256(path.join(TINY, 'tiny.sqlite'))).toMatch(/^[0-9a-f]{64}$/)
    expect(descriptionsSha256(TINY)).toMatch(/^[0-9a-f]{64}$/)
    expect(descriptionsSha256(path.join(TINY, 'database_description'))).toBeNull()
  })
})
