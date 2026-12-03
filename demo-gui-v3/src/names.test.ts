import fs from 'node:fs'
import path from 'node:path'
import { describe, expect, it } from 'vitest'
import { internalNames, serverPaths } from '../scripts/lib/run/names'

const src = __dirname
const data = path.resolve(__dirname, '../data')

const files = (dir: string, keep: (f: string) => boolean): string[] =>
  fs.readdirSync(dir, { withFileTypes: true }).flatMap((e) => {
    const p = path.join(dir, e.name)
    return e.isDirectory() ? files(p, keep) : keep(p) ? [p] : []
  })

/** The sections of the main JSON that come from the demo before v2: no screen reads them. */
const BEFORE_V2 = ['examples', 'scenario1_generation_traces', 'scenario2_branches', 'scenario3_mode_comparisons']

/** Every "source" and "schema_status" text of a JSON value, with the path where it is. */
function sourceTexts(value: unknown, at: string, out: [string, string][] = []): [string, string][] {
  if (Array.isArray(value)) value.forEach((v, i) => sourceTexts(v, `${at}[${i}]`, out))
  else if (value && typeof value === 'object')
    for (const [k, v] of Object.entries(value)) {
      if ((k === 'source' || k === 'schema_status') && typeof v === 'string') out.push([`${at}.${k}`, v])
      else sourceTexts(v, `${at}.${k}`, out)
    }
  return out
}

describe('the working names of the group', () => {
  const code = files(src, (f) => /\.tsx?$/.test(f) && !f.endsWith('.test.ts'))

  it('are in no source file of the GUI', () => {
    const found = code.flatMap((f) => internalNames(fs.readFileSync(f, 'utf8')).map((n) => `${path.relative(src, f)}: ${n}`))
    expect(found).toEqual([])
  })

  it('are in no source text that a screen can show', () => {
    const main = JSON.parse(fs.readFileSync(path.join(data, 'abiss_demo_data.json'), 'utf8'))
    for (const k of BEFORE_V2) delete main[k]
    const texts = sourceTexts(main, 'abiss_demo_data.json')
    for (const f of files(data, (p) => p.endsWith('.json') && p.includes(`${path.sep}dialogues${path.sep}`)))
      sourceTexts(JSON.parse(fs.readFileSync(f, 'utf8')), path.relative(data, f), texts)
    for (const f of files(data, (p) => p.endsWith('.json') && p.includes(`${path.sep}questions${path.sep}`))) {
      const head = JSON.parse(fs.readFileSync(f, 'utf8'))
      for (const k of ['source', 'schema_status']) if (typeof head[k] === 'string') texts.push([`${path.relative(data, f)}.${k}`, head[k]])
    }
    expect(texts.length).toBeGreaterThan(10)
    expect(texts.flatMap(([at, t]) => internalNames(t).map((n) => `${at}: ${n}`))).toEqual([])
  })

  it('the sections from before v2 are read by no screen', () => {
    const screens = code.filter((f) => f.endsWith('.tsx'))
    const found = screens.filter((f) => new RegExp(BEFORE_V2.map((k) => `\\b${k}\\b`).join('|')).test(fs.readFileSync(f, 'utf8')))
    expect(found.map((f) => path.relative(src, f))).toEqual([])
  })
})

describe('the paths of the server', () => {
  it('are in no file of the demo data', () => {
    const found = files(data, () => true).flatMap((f) => serverPaths(fs.readFileSync(f, 'utf8')).map((n) => `${path.relative(data, f)}: ${n}`))
    expect(found).toEqual([])
  })
})
