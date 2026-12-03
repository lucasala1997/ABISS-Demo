import fs from 'node:fs'
import path from 'node:path'

export const ROOT = path.resolve(import.meta.dirname, '../..')
export const DEFAULT_DATA = path.resolve(ROOT, 'data/abiss_demo_data.json')
export const DEFAULT_ANNOTATIONS = path.resolve(ROOT, '../acl-sigmod-v24_annotator_1.json')

/** positional args + --flag / --key value options */
export function parseArgs(argv: string[]) {
  const pos: string[] = []
  const opt: Record<string, string | true> = {}
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]
    if (a.startsWith('--')) {
      const next = argv[i + 1]
      if (next && !next.startsWith('--') && ['--data', '--annotations', '--stage7', '--rejected', '--generation', '--accepted', '--benchmark'].includes(a)) opt[a.slice(2)] = argv[++i]
      else opt[a.slice(2)] = true
    } else pos.push(a)
  }
  return { pos, opt }
}

export const readJson = (p: string) => JSON.parse(fs.readFileSync(p, 'utf8'))

/**
 * Same layout as the hand-written file: 2-space indent, trailing newline, unicode kept as is. Written to a temporary file
 * that then replaces the file, so that a reader (the gateway serves the demo JSON) never sees half a file.
 */
export function writeJson(p: string, data: unknown) {
  const tmp = `${p}.${process.pid}.tmp`
  fs.writeFileSync(tmp, JSON.stringify(data, null, 2) + '\n', 'utf8')
  fs.renameSync(tmp, p)
}
