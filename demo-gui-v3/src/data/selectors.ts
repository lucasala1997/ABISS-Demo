import type { DemoData, Subcategory, TypeIdT } from './schema'

export interface SubcatInfo {
  sub: Subcategory
  categoryId: string
  categoryName: string
  type: TypeIdT
  /** how many subcategories its category has */
  siblings: number
}

const cache = new WeakMap<DemoData, Map<string, SubcatInfo>>()

/** Every subcategory of the taxonomy by id, with its category and type. */
export const subcatIndex = (d: DemoData) => {
  let m = cache.get(d)
  if (!m) {
    m = new Map()
    for (const c of d.taxonomy.categories)
      for (const s of c.subcategories) m.set(s.id, { sub: s, categoryId: c.id, categoryName: c.name, type: c.type, siblings: c.subcategories.length })
    cache.set(d, m)
  }
  return m
}

/**
 * The name of a subcategory as the ABISS paper prints it (the taxonomy of the demo data carries those names), outside the run
 * settings picker: a category with two subcategories shows "Category · Subcategory" ("Structure Ambiguity · Scope Ambiguity"),
 * one with a single name shows that name.
 */
export function subLabel(info: Pick<SubcatInfo, 'sub' | 'categoryName' | 'siblings'>): string {
  return info.siblings > 1 ? `${info.categoryName} · ${info.sub.name}` : info.sub.name
}

/** Four Modes, the mode that predicts the category: what the system classified, with ✓, or ✗ and what it was. */
export function classifiedAs(d: DemoData, predicted: string, actual: string | null): string {
  const wrong = predicted !== actual
  return `${subLabelById(d, predicted)} ${wrong ? `✗ (it is ${actual ? subLabelById(d, actual) : 'another subcategory'})` : '✓'}`
}

/**
 * The classes of ABISS of one type block of the picker, grouped under their paper category in the order of the taxonomy:
 * label is the category when it has two subcategories and is not the block itself (the Answerable block), else null.
 */
export function pickerGroups(d: DemoData, keys: readonly string[], type: TypeIdT): { label: string | null; keys: string[] }[] {
  const idx = subcatIndex(d)
  const order = new Map(d.taxonomy.categories.flatMap((c, i) => c.subcategories.map((s, j) => [s.id, i * 100 + j] as const)))
  const info = (k: string) => idx.get(ABISS_KEY_TO_SUBCATEGORY[k.replace(/Category$/, '')] ?? '')
  const rank = (k: string) => order.get(info(k)?.sub.id ?? '') ?? 1e6
  const groups: { label: string | null; keys: string[]; at: number }[] = []
  for (const k of [...keys].sort((a, b) => rank(a) - rank(b))) {
    const i = info(k)
    const label = i && i.siblings > 1 && i.categoryName !== typeLabel(d, type) ? i.categoryName : null
    const g = label === null ? undefined : groups.find((x) => x.label === label)
    if (g) g.keys.push(k)
    else groups.push({ label, keys: [k], at: rank(k) })
  }
  return groups.map(({ label, keys }) => ({ label, keys }))
}

/** The label of a subcategory by id (the id itself when the taxonomy does not know it). */
export const subLabelById = (d: DemoData, id: string) => {
  const info = subcatIndex(d).get(id)
  return info ? subLabel(info) : id
}

/** The subcategory id of the data (taxonomy.json) behind each class of ABISS: the one table from the gateway keys to the paper names. */
export const ABISS_KEY_TO_SUBCATEGORY: Readonly<Record<string, string>> = {
  AnswerableWithEvidence: 'ans_with_evidence',
  AnswerableWithoutEvidence: 'ans_without_evidence',
  StructureAmbiguityScope: 'scope',
  StructureAmbiguityAttachment: 'attachment',
  SemanticMappingLexicalOverlap: 'lexical_overlap',
  SemanticMappingEntityAmbiguity: 'entity',
  LexicalVagueness: 'lexical_vagueness',
  MissingUserKnowledge: 'missing_user_knowledge',
  ConflictingKnowledge: 'conflicting_knowledge',
  MissingSchemaEntities: 'missing_entities_attributes',
  MissingSchemaRelationships: 'missing_relationships',
  MissingExternalKnowledge: 'missing_external_knowledge',
  ImproperQuestion: 'improper',
}

/**
 * The paper name of a class of ABISS ("StructureAmbiguityScope" → "Scope Ambiguity"). For the run-settings form only (inside its block the
 * name stands without its category; the other screens use subLabel); a key the table does not know (a class added to the gateway) is split into words.
 */
export function abissName(d: DemoData, key: string): string {
  const info = subcatIndex(d).get(ABISS_KEY_TO_SUBCATEGORY[key.replace(/Category$/, '')] ?? '')
  return info ? info.sub.name : key.replace(/([a-z])([A-Z])/g, '$1 $2')
}

export const typeLabel = (d: DemoData, t: TypeIdT) => d.taxonomy.types.find((x) => x.id === t)?.label ?? t

export const dbById = (d: DemoData, id: string) => d.databases.find((x) => x.id === id)

/** The name a database is shown by: its own name (a database of an uploaded collection has the id <collection>.<db> and
 * the name <db>, as BIRD › financial), else its id. */
export const dbLabel = (d: DemoData, id: string) => (d.databases ?? []).find((x) => x.id === id)?.name || id

export const agentById = (d: DemoData, id: string) => d.models.agents.find((a) => a.id === id)

export const shortModel = (name: string) =>
  name.replace(/-Instruct.*$|-IT$|-FP8$/i, '').replace(/^NVIDIA-/, '').replace(/^claude-haiku-(\d+)-(\d+)$/i, 'Claude Haiku $1.$2')
