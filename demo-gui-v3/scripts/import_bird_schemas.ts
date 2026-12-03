/*
 * npm run import:schemas -- <path/to/BIRD/dev_tables.json> [--write] [--data path]
 * Fills databases[].tables (columns, types, PK/FK) of the demo JSON from BIRD's dev_tables.json.
 * Dry run by default; --write saves the JSON.
 */
import path from 'node:path'
import { DEFAULT_DATA, parseArgs, readJson, writeJson } from './lib/cli'
import { birdTables, type BirdTablesEntry } from './lib/convert'

const { pos, opt } = parseArgs(process.argv.slice(2))
if (!pos[0]) {
  console.error('usage: npm run import:schemas -- <path/to/dev_tables.json> [--write]')
  process.exit(2)
}
const tablesPath = path.resolve(pos[0])
const dataPath = typeof opt.data === 'string' ? path.resolve(opt.data) : DEFAULT_DATA
const entries: BirdTablesEntry[] = readJson(tablesPath)
const data = readJson(dataPath)
const today = new Date().toISOString().slice(0, 10)

let missing = 0
for (const db of data.databases) {
  const e = entries.find((x) => x.db_id === db.id)
  if (!e) {
    console.log(`- ${db.id}: not in ${path.basename(tablesPath)}`)
    missing++
    continue
  }
  db.tables = birdTables(e)
  db.schema_status = `imported from ${path.basename(tablesPath)} (${today})`
  const fks = db.tables.reduce((n: number, t: { foreign_keys: unknown[] }) => n + t.foreign_keys.length, 0)
  console.log(`✓ ${db.id}: ${db.tables.length} tables, ${fks} foreign keys`)
}
if (missing) console.warn(`! ${missing} database(s) not found`)
if (opt.write) {
  writeJson(dataPath, data)
  console.log(`written ${dataPath}`)
} else console.log('\n(dry run: add --write to save)')
