import { execFileSync } from 'node:child_process'
import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import type { Table } from '../../../src/data/schema'

/*
 * What the pipeline shows the models about a database, read the way the run code reads it: the CREATE TABLE statement of
 * every table, the column descriptions of the BIRD description files, and the first five rows. SQLite is read through the
 * sqlite3 command, read-only.
 */

const DESCRIPTION_FOLDER = 'database_description'
const SAMPLE_ROWS = 5

function query<T>(dbPath: string, sql: string): T[] {
  const out = execFileSync('sqlite3', ['-readonly', '-json', dbPath, sql], { encoding: 'utf8', maxBuffer: 256 * 1024 * 1024 })
  return out.trim() ? JSON.parse(out) : []
}

const ident = (name: string) => `"${name.replace(/"/g, '""')}"`

/** A CSV file in the standard dialect: quoted fields may hold commas, doubled quotes and line breaks. */
export function parseCsv(text: string): string[][] {
  const rows: string[][] = []
  let row: string[] = []
  let field = ''
  let quoted = false
  for (let i = 0; i < text.length; i++) {
    const c = text[i]
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') {
        field += '"'
        i++
      } else if (c === '"') quoted = false
      else field += c
    } else if (c === '"') quoted = true
    else if (c === ',') {
      row.push(field)
      field = ''
    } else if (c === '\n' || c === '\r') {
      if (c === '\r' && text[i + 1] === '\n') i++
      row.push(field)
      rows.push(row)
      row = []
      field = ''
    } else field += c
  }
  if (field !== '' || row.length) {
    row.push(field)
    rows.push(row)
  }
  return rows
}

/** UTF-8 with or without a byte-order mark, else Windows-1252: the encodings of the BIRD description files. */
function readText(file: string): string {
  const bytes = fs.readFileSync(file)
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes)
  } catch {
    return new TextDecoder('windows-1252').decode(bytes)
  }
}

const clean = (s: string | undefined) => (s ?? '').replace(/•/g, ' ').replace(/\s+/g, ' ').trim()
const letters = (s: string) => s.toLowerCase().replace(/[^a-z0-9]/g, '')

/** The text of one column: the expanded name and the description only where they say more than the name, then the values. */
export function descriptionText(column: string, name: string, description: string, values: string): string | null {
  const parts: string[] = []
  if (name && letters(name) !== letters(column)) parts.push(name)
  if (description && letters(description) !== letters(name) && letters(description) !== letters(column)) parts.push(description)
  let text = parts.join('. ')
  if (values) text = text ? `${text}. Values: ${values}` : `Values: ${values}`
  return text || null
}

/** table (lower case) → column (lower case) → description text */
function loadDescriptions(dbFolder: string): Map<string, Map<string, string>> {
  const out = new Map<string, Map<string, string>>()
  const dir = path.join(dbFolder, DESCRIPTION_FOLDER)
  if (!fs.existsSync(dir)) return out
  for (const file of fs.readdirSync(dir).filter((f) => f.endsWith('.csv')).sort()) {
    const [header, ...rows] = parseCsv(readText(path.join(dir, file)))
    if (!header) continue
    const at = (name: string) => header.findIndex((h) => h.trim() === name)
    const [iCol, iName, iDesc, iValues] = [at('original_column_name'), at('column_name'), at('column_description'), at('value_description')]
    if (iCol < 0) continue
    const columns = new Map<string, string>()
    for (const r of rows) {
      const column = clean(r[iCol])
      if (!column) continue
      const text = descriptionText(column, clean(r[iName]), clean(r[iDesc]), clean(r[iValues]))
      if (text) columns.set(column.toLowerCase(), text)
      else columns.delete(column.toLowerCase())
    }
    out.set(path.basename(file, '.csv').toLowerCase(), columns)
  }
  return out
}

/** The tables of <dbFolder>/<dbId>.sqlite, in the order of the database. */
export function readDatabase(dbFolder: string, dbId: string): Table[] {
  const dbPath = path.join(dbFolder, `${dbId}.sqlite`)
  if (!fs.existsSync(dbPath)) throw new Error(`${dbPath} is missing: the import expects <root>/<db_id>/<db_id>.sqlite`)
  const descriptions = loadDescriptions(dbFolder)
  return query<{ name: string; sql: string }>(dbPath, "SELECT name, sql FROM sqlite_master WHERE type='table'")
    .filter((t) => t.name !== 'sqlite_sequence')
    .map((t) => {
      const described = descriptions.get(t.name.toLowerCase())
      const info = query<{ name: string; type: string; pk: number }>(dbPath, `PRAGMA table_info(${ident(t.name)})`)
      const fks = query<{ from: string; table: string; to: string | null }>(dbPath, `PRAGMA foreign_key_list(${ident(t.name)})`)
      const rows = query<Record<string, string | number | null>>(dbPath, `SELECT * FROM ${ident(t.name)} LIMIT ${SAMPLE_ROWS}`)
      const names = info.map((c) => c.name)
      return {
        name: t.name,
        columns: info.map((c) => {
          const description = described?.get(c.name.toLowerCase())
          return { name: c.name, type: c.type, pk: c.pk > 0, ...(description ? { description } : {}) }
        }),
        foreign_keys: fks.map((f) => ({ column: f.from, ref_table: f.table, ref_column: f.to ?? f.from })),
        create_sql: t.sql,
        sample_rows: { columns: names, rows: rows.map((r) => names.map((n) => r[n] ?? null)) },
      }
    })
}

export const fileSha256 = (file: string) => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex')

/** The hash the run records for the description files of a database: name, zero byte, content, zero byte, in name order. */
export function descriptionsSha256(dbFolder: string): string | null {
  const dir = path.join(dbFolder, DESCRIPTION_FOLDER)
  const files = fs.existsSync(dir) ? fs.readdirSync(dir).filter((f) => f.endsWith('.csv')).sort() : []
  if (!files.length) return null
  const h = crypto.createHash('sha256')
  for (const f of files) {
    h.update(Buffer.from(f, 'utf8'))
    h.update(Buffer.from([0]))
    h.update(fs.readFileSync(path.join(dir, f)))
    h.update(Buffer.from([0]))
  }
  return h.digest('hex')
}
