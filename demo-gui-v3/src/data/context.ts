import { createContext, useContext } from 'react'
import { create } from 'zustand'
import { forgetDetails } from './detailCache'
import { loadDemoData } from './load'
import type { DemoData, ParseResult } from './schema'

export const DataContext = createContext<DemoData | null>(null)

export function useData(): DemoData {
  const d = useContext(DataContext)
  if (!d) throw new Error('useData outside DataContext')
  return d
}

/*
 * The demo JSON on show. App provides it to the screens through DataContext; reloadDemoData fetches it again (when a job
 * of the gateway has imported a new database) and swaps it in without a rebuild or a page reload.
 */

type Loader = (url: string) => Promise<ParseResult>

export const useDemoStore = create<{ url: string | null; result: ParseResult | null }>(() => ({ url: null, result: null }))

/** the number of the last load asked: an older answer that arrives later is dropped */
let asked = 0

/** The first load: its errors are shown (the data error screen), as in v2. */
export async function loadDemoInto(url: string, loader: Loader = loadDemoData): Promise<void> {
  const n = ++asked
  useDemoStore.setState({ url, result: null })
  const result = await loader(url)
  if (n === asked) useDemoStore.setState({ result })
}

/** the detail files of the uploaded databases: they change when a database is removed and uploaded again */
const UPLOADED_DETAIL = /^data\/(questions|dialogues)\/Uploaded\//

/**
 * Fetches the demo JSON again and swaps it in; true when it did. If it cannot be read the data on show stays: no error
 * screen mid-demo. A reload overtaken by a later one is dropped (false).
 */
export async function reloadDemoData(loader: Loader = loadDemoData): Promise<boolean> {
  const { url } = useDemoStore.getState()
  if (url === null) return false
  const n = ++asked
  let result: ParseResult
  try {
    result = await loader(url)
  } catch {
    return false
  }
  if (n !== asked || !result.ok) return false
  forgetDetails((u) => UPLOADED_DETAIL.test(u))
  useDemoStore.setState({ result })
  return true
}
