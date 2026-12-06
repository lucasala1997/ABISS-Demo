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

/** The folder name of a model, from the path the run wrote. */
export const folder = (raw: string) => raw.slice(raw.lastIndexOf('/') + 1)
const key = (name: string) => folder(name).toLowerCase().replace(/^nvidia-/, '').replace(/-fp8$/, '')

/** The id of an agent the import adds, from its name. */
export const slug = (name: string) => name.toLowerCase().replace(/[^a-z0-9.]+/g, '-').replace(/^-|-$/g, '')

/** The name of a model in the demo, from the path or the folder name the run wrote. */
export function modelName(raw: string, known: string[]): string {
  const found = known.find((k) => key(k) === key(raw))
  if (!found) throw new Error(`unknown model "${raw}": the demo knows ${known.join(', ')}`)
  return found
}

/** A model of a run that the demo did not know: an agent outside the paper's council. */
export interface CouncilAgent {
  id: string
  name: string
  in_council: false
}

export interface RunModels {
  /** every model name the demo knows, those added included (grows as models are added) */
  known: string[]
  /** the models added, in the order met */
  added: CouncilAgent[]
  /** the name of a model in the demo; one it does not know is added (its folder name, an agent with in_council false) */
  name: (raw: string) => string
}

/**
 * The models of a run whose council may not be the paper's (the lighter council of the uploads at the booth): a model
 * the demo does not know becomes an agent named by its folder, outside the paper's council, instead of an error.
 * declared: the models the run lists (its settings), added first so that the new agents come in the order of the run.
 */
export function runModels(d: { models: { council: string[]; agents: { id: string; name: string }[] } }, declared: string[] = []): RunModels {
  const known = [...new Set([...d.models.council, ...d.models.agents.map((a) => a.name)])]
  const ids = new Set(d.models.agents.map((a) => a.id))
  const added: CouncilAgent[] = []
  const name = (raw: string): string => {
    const found = known.find((k) => key(k) === key(raw))
    if (found) return found
    const agent: CouncilAgent = { id: slug(folder(raw)), name: folder(raw), in_council: false }
    if (!agent.id) throw new Error(`unknown model "${raw}": it has no folder name to show`)
    if (ids.has(agent.id)) throw new Error(`model "${raw}": the demo has an agent with the id "${agent.id}" and another name`)
    ids.add(agent.id)
    known.push(agent.name)
    added.push(agent)
    return agent.name
  }
  for (const raw of declared) name(raw)
  return { known, added, name }
}

/** Two lists name the same models, in any order. */
export const sameModels = (a: string[], b: string[]) => a.length === b.length && a.every((m) => b.includes(m))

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
