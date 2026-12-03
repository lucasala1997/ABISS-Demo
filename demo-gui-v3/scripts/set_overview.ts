/*
 * npm run set:overview -- [--formats ".sqlite,.db"] [--formats-source "<who confirmed them, when>"]
 *                         [--taxonomy-origin "<text>"] [--taxonomy-source "<where the text comes from>"]
 *                         [--mode-sees "<mode id>=<text>"] [--data <json>] [--write]
 * Writes into the demo JSON the texts of the demo that do not come from a run: the input formats the pipeline accepts and
 * the note on the origin of the taxonomy (Overview), and what a category mode says the system sees (Four Modes).
 * Dry run by default.
 */
import path from 'node:path'
import { parseDemoData } from '../src/data/schema'
import { DEFAULT_DATA, readJson, writeJson } from './lib/cli'
import { setModeSees, setOverview } from './lib/run/apply'

const argv = process.argv.slice(2)
const opt: Record<string, string | true> = {}
for (let i = 0; i < argv.length; i++) {
  const key = argv[i].replace(/^--/, '')
  if (key === 'write') opt[key] = true
  else opt[key] = argv[++i] ?? ''
}
const str = (k: string) => (typeof opt[k] === 'string' && opt[k] ? (opt[k] as string) : undefined)
const dataPath = path.resolve(str('data') ?? DEFAULT_DATA)
let data = setOverview(readJson(dataPath), {
  formats: str('formats')?.split(',').map((f) => f.trim()).filter(Boolean),
  formatsSource: str('formats-source'),
  taxonomyOrigin: str('taxonomy-origin'),
  taxonomySource: str('taxonomy-source'),
})
const modeSees = str('mode-sees')
if (modeSees) {
  const at = modeSees.indexOf('=')
  if (at < 1) throw new Error('--mode-sees takes "<mode id>=<text>"')
  data = setModeSees(data, modeSees.slice(0, at).trim(), modeSees.slice(at + 1))
}
const parsed = parseDemoData(data)
if (!parsed.ok) {
  console.error('the demo JSON would not validate:', parsed.issues.slice(0, 5))
  process.exit(1)
}
console.log(JSON.stringify({ overview: data.overview, category_modes: data.category_modes }, null, 2))
if (opt.write) {
  writeJson(dataPath, data)
  console.log(`written ${dataPath}`)
} else console.log('\n(dry run: add --write to save)')
