/* Names of the run files turned into the names of the demo, and the words the demo must not show. */

export interface TaxonomyLike {
  categories: { name: string; type: string; subcategories: { id: string; name: string }[] }[]
}

const STAGE_NAMES = [
  'placeholder_check',
  'duplicate_removal',
  'sql_executability',
  'category_conformance',
  'gt_satisfaction',
  'evidence_necessity',
  'information_sufficiency',
  'unsolvability_verification',
  'feedback_quality_check',
  'category_consistency',
  'style_conformance',
]

/** The number of a step of the run: the placeholder check is 0, the ten stages 1 to 10. */
export function stageNumber(stageName: string): number {
  const n = STAGE_NAMES.indexOf(stageName)
  if (n < 0) throw new Error(`unknown stage "${stageName}": the import knows ${STAGE_NAMES.join(', ')}`)
  return n
}

export const stageName = (n: number) => STAGE_NAMES[n]

const folder = (raw: string) => raw.slice(raw.lastIndexOf('/') + 1)
const key = (name: string) => folder(name).toLowerCase().replace(/^nvidia-/, '').replace(/-fp8$/, '')

/** The name of a model in the demo, from the path or the folder name the run wrote. */
export function modelName(raw: string, known: string[]): string {
  const found = known.find((k) => key(k) === key(raw))
  if (!found) throw new Error(`unknown model "${raw}": the demo knows ${known.join(', ')}`)
  return found
}

export function subcategoryId(c: { name: string; subname: string | null }, tax: TaxonomyLike): string {
  const want = c.subname ?? c.name
  for (const cat of tax.categories) for (const s of cat.subcategories) if (s.name === want) return s.id
  throw new Error(`no subcategory named "${want}" in the taxonomy of the demo`)
}

/** Stage 9 names a competitor by its label: "Name (Subname)", or "Name" for a category without subcategories. */
export function competitorId(label: string, tax: TaxonomyLike): string {
  const m = label.match(/^(.*?)\s*\(([^()]*)\)$/)
  return subcategoryId(m ? { name: m[1], subname: m[2] } : { name: label, subname: null }, tax)
}

/** Reasons written by the run name the models by their path on the server: the demo shows their names. */
export function stripModelPaths(text: string, known: string[]): string {
  return text.replace(/(?:\/[\w.+-]+)+/g, (p) => {
    try {
      return modelName(p, known)
    } catch {
      return p
    }
  })
}

const INTERNAL: [string, RegExp][] = [
  ['R5', /\bR5\b/],
  ['v2-r5', /v2-r5/i],
  ['release B/C', /\brelease [BC]\b/i],
  ['smoke', /smoke/i],
  ['/mnt/', /\/mnt\//],
]

/** The working names of the group found in a text written for the demo (not in the questions of the run). */
export const internalNames = (text: string): string[] => INTERNAL.filter(([, re]) => re.test(text)).map(([name]) => name)

/** The server paths, which no file of the demo may hold, wherever they are. */
export const serverPaths = (text: string): string[] => INTERNAL.filter(([name]) => name === '/mnt/').filter(([, re]) => re.test(text)).map(([name]) => name)
