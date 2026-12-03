import fs from 'node:fs'
import path from 'node:path'
import { describe, expect, it } from 'vitest'
import { birdTables, exampleFromRecord } from './convert'

// the inputs of the first version of the demo, outside this repo: ABISS_V1_INPUTS=<the folder that holds them>
const ROOT = process.env.ABISS_V1_INPUTS ?? path.resolve(__dirname, '../../..')
const demo = JSON.parse(fs.readFileSync(path.join(ROOT, 'demo_data/abiss_demo_data.json'), 'utf8'))
const ann = JSON.parse(fs.readFileSync(path.join(ROOT, 'acl-sigmod-v24_annotator_1.json'), 'utf8'))
const spider = JSON.parse(fs.readFileSync(path.join(ROOT, 'abiss_spider_april_and_spider/spider/tables.json'), 'utf8'))

describe('exampleFromRecord', () => {
  for (const ex of demo.examples.filter((e: { annotation?: unknown }) => e.annotation)) {
    it(`rebuilds ${ex.id} from record ${ex.annotation.record_index}`, () => {
      const built = exampleFromRecord(ann.records[ex.annotation.record_index], ex.annotation.record_index, demo.taxonomy, 'acl-sigmod-v24_annotator_1.json', ann.annotator)
      expect(built.subcategory).toBe(ex.subcategory)
      for (const k of ['type', 'db_id', 'style', 'difficulty', 'nlq', 'evidence', 'hidden_knowledge', 'gt_sql', 'feedback', 'dataset'])
        expect(built[k as keyof typeof built], k).toEqual(ex[k])
      expect(built.annotation).toEqual(ex.annotation)
    })
  }
})

describe('birdTables', () => {
  it('converts a Spider/BIRD tables.json entry into tables with PK and FK', () => {
    const t = birdTables(spider.find((x: { db_id: string }) => x.db_id === 'concert_singer'))
    const stadium = t.find((x) => x.name === 'stadium')!
    expect(stadium.columns.find((c) => c.name === 'Stadium_ID')).toMatchObject({ pk: true, type: 'number' })
    const concert = t.find((x) => x.name === 'concert')!
    expect(concert.foreign_keys).toContainEqual({ column: 'Stadium_ID', ref_table: 'stadium', ref_column: 'Stadium_ID' })
  })
})
