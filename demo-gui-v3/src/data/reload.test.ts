import { beforeEach, describe, expect, it } from 'vitest'
import { loadDemoInto, reloadDemoData, useDemoStore } from './context'
import { detailCache } from './detailCache'
import type { DemoData, ParseResult } from './schema'

const data = (dbs: string[]) => ({ databases: dbs.map((id) => ({ id })) }) as unknown as DemoData
const ok = (dbs: string[]): ParseResult => ({ ok: true, data: data(dbs) })
const bad: ParseResult = { ok: false, issues: [{ path: '(file)', message: 'HTTP 502' }] }
const dbIds = () => {
  const r = useDemoStore.getState().result
  return r?.ok ? r.data.databases.map((d) => d.id) : null
}

beforeEach(() => {
  useDemoStore.setState({ url: null, result: null })
  detailCache.clear()
})

describe('reloadDemoData', () => {
  it('fetches the JSON again from the same address and swaps it in: the uploaded database appears, the others stay', async () => {
    const asked: string[] = []
    await loadDemoInto('data/abiss_demo_data.json', async (u) => (asked.push(u), ok(['financial'])))
    expect(dbIds()).toEqual(['financial'])
    await reloadDemoData(async (u) => (asked.push(u), ok(['financial', 'bikeshare'])))
    expect(dbIds()).toEqual(['financial', 'bikeshare'])
    expect(asked).toEqual(['data/abiss_demo_data.json', 'data/abiss_demo_data.json'])
  })

  it('keeps the data on show when the new JSON cannot be read: no error screen in the middle of the demo', async () => {
    await loadDemoInto('data/abiss_demo_data.json', async () => ok(['financial']))
    await reloadDemoData(async () => bad)
    expect(dbIds()).toEqual(['financial'])
    await reloadDemoData(async () => {
      throw new Error('offline')
    })
    expect(dbIds()).toEqual(['financial'])
  })

  it('the first load shows its errors (as in v2)', async () => {
    await loadDemoInto('data/abiss_demo_data.json', async () => bad)
    expect(useDemoStore.getState().result).toEqual(bad)
  })

  it('forgets the detail files of the uploaded databases (a database removed and uploaded again has new files), keeps the others', async () => {
    await loadDemoInto('data/abiss_demo_data.json', async () => ok(['financial']))
    detailCache.set('data/questions/Uploaded/bikeshare/scope.json', Promise.resolve({ status: 'missing' }))
    detailCache.set('data/questions/BIRD/financial/scope.json', Promise.resolve({ status: 'missing' }))
    await reloadDemoData(async () => ok(['financial', 'bikeshare']))
    expect([...detailCache.keys()]).toEqual(['data/questions/BIRD/financial/scope.json'])
  })

  it('does nothing before the first load', async () => {
    await reloadDemoData(async () => ok(['x']))
    expect(useDemoStore.getState().result).toBeNull()
  })

  it('two reloads at once: the last one asked wins', async () => {
    await loadDemoInto('data/abiss_demo_data.json', async () => ok(['a']))
    let release: (r: ParseResult) => void = () => {}
    const slow = reloadDemoData(() => new Promise<ParseResult>((r) => (release = r)))
    await reloadDemoData(async () => ok(['a', 'new']))
    release(ok(['a', 'old']))
    await slow
    expect(dbIds()).toEqual(['a', 'new'])
  })
})
