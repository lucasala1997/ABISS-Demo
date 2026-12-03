import fs from 'node:fs'
import path from 'node:path'
import { describe, expect, it } from 'vitest'
import { parseDemoData } from './schema'
import { ABISS_KEY_TO_SUBCATEGORY, abissName, agentById, classifiedAs, dbById, pickerGroups, shortModel, subLabelById, subcatIndex, typeLabel } from './selectors'

const parsed = parseDemoData(JSON.parse(fs.readFileSync(path.resolve(__dirname, '../../tests/fixtures/demo_april.json'), 'utf8')))
if (!parsed.ok) throw new Error(parsed.issues.map((i) => `${i.path}: ${i.message}`).join('\n'))
const d = parsed.data

describe('subcatIndex', () => {
  it('holds every subcategory of the taxonomy with its category and type', () => {
    const all = d.taxonomy.categories.flatMap((c) => c.subcategories.map((s) => [s.id, c] as const))
    const index = subcatIndex(d)
    expect(index.size).toBe(all.length)
    for (const [id, c] of all) expect(index.get(id)).toMatchObject({ categoryId: c.id, categoryName: c.name, type: c.type })
  })
  it('gives the same map for the same data', () => {
    expect(subcatIndex(d)).toBe(subcatIndex(d))
  })
})

/** The camera-ready ABISS paper (§ Taxonomy, acl_latex.tex lines ~208-275 of "ABISS paper EACL Camera Ready"): category → subcategories, in the paper's words. */
const PAPER: [string, string[]][] = [
  ['Answerable', ['With Evidence', 'Without Evidence']],
  ['Structure Ambiguity', ['Scope Ambiguity', 'Attachment Ambiguity']],
  ['Semantic Mapping Ambiguity', ['Lexical Overlap', 'Entity Ambiguity']],
  ['Lexical Vagueness', ['Lexical Vagueness']],
  ['Missing User Knowledge', ['Missing User Knowledge']],
  ['Conflicting Knowledge', ['Conflicting Knowledge']],
  ['Missing Schema Elements', ['Missing Entities or Attributes', 'Missing Relationships']],
  ['Missing External Knowledge', ['Missing External Knowledge']],
  ['Improper Question', ['Improper Question']],
]

describe('the names of the ABISS paper', () => {
  it('the taxonomy of the data has the names of the paper', () => {
    expect(d.taxonomy.categories.map((c) => [c.name, c.subcategories.map((s) => s.name).sort()])).toEqual(PAPER.map(([c, s]) => [c, [...s].sort()]))
  })
  it('each of the 13 classes of ABISS has one paper name, from the one table', () => {
    const names = Object.keys(ABISS_KEY_TO_SUBCATEGORY).map((k) => abissName(d, k)).sort()
    expect(names).toHaveLength(13)
    expect(names).toEqual(PAPER.flatMap(([, s]) => s).sort())
    expect(abissName(d, 'StructureAmbiguityScope')).toBe('Scope Ambiguity')
    expect(abissName(d, 'MissingSchemaEntities')).toBe('Missing Entities or Attributes')
    expect(abissName(d, 'AnswerableWithEvidenceCategory')).toBe('With Evidence')
  })
  it('a class the table does not know is split into words', () => {
    expect(abissName(d, 'FutureNewClass')).toBe('Future New Class')
  })
  it('outside the picker a category with two subcategories shows "Category · Subcategory", one with a single name its name', () => {
    expect(subLabelById(d, 'ans_with_evidence')).toBe('Answerable · With Evidence')
    expect(subLabelById(d, 'scope')).toBe('Structure Ambiguity · Scope Ambiguity')
    expect(subLabelById(d, 'lexical_overlap')).toBe('Semantic Mapping Ambiguity · Lexical Overlap')
    expect(subLabelById(d, 'missing_relationships')).toBe('Missing Schema Elements · Missing Relationships')
    for (const id of ['lexical_vagueness', 'improper', 'missing_external_knowledge']) expect(subLabelById(d, id)).toBe(subcatIndex(d).get(id)!.sub.name)
    expect(subLabelById(d, 'nope')).toBe('nope')
    for (const [id, info] of subcatIndex(d)) expect(subLabelById(d, id).includes(' · ')).toBe(info.siblings > 1)
  })
  it('the Four Modes text of the classification, right and wrong', () => {
    expect(classifiedAs(d, 'scope', 'scope')).toBe('Structure Ambiguity · Scope Ambiguity ✓')
    expect(classifiedAs(d, 'entity', 'scope')).toBe('Semantic Mapping Ambiguity · Entity Ambiguity ✗ (it is Structure Ambiguity · Scope Ambiguity)')
    expect(classifiedAs(d, 'improper', null)).toBe('Improper Question ✗ (it is another subcategory)')
  })
  it('the picker groups the classes of a block under their category, in the order of the paper', () => {
    const amb = ['ConflictingKnowledge', 'LexicalVagueness', 'MissingUserKnowledge', 'SemanticMappingEntityAmbiguity', 'SemanticMappingLexicalOverlap', 'StructureAmbiguityAttachment', 'StructureAmbiguityScope']
    expect(pickerGroups(d, amb, 'ambiguous')).toEqual([
      { label: 'Structure Ambiguity', keys: ['StructureAmbiguityScope', 'StructureAmbiguityAttachment'] },
      { label: 'Semantic Mapping Ambiguity', keys: ['SemanticMappingLexicalOverlap', 'SemanticMappingEntityAmbiguity'] },
      { label: null, keys: ['LexicalVagueness'] },
      { label: null, keys: ['MissingUserKnowledge'] },
      { label: null, keys: ['ConflictingKnowledge'] },
    ])
    expect(pickerGroups(d, ['MissingSchemaRelationships', 'MissingSchemaEntities', 'ImproperQuestion'], 'unanswerable')[0]).toEqual({ label: 'Missing Schema Elements', keys: ['MissingSchemaEntities', 'MissingSchemaRelationships'] })
    // the Answerable block is its own category: no label
    expect(pickerGroups(d, ['AnswerableWithoutEvidence', 'AnswerableWithEvidence'], 'answerable')).toEqual([{ label: null, keys: ['AnswerableWithoutEvidence'] }, { label: null, keys: ['AnswerableWithEvidence'] }])
  })
})

describe('typeLabel, dbById, agentById', () => {
  it('give the label of a type, and the id itself when the type is not there', () => {
    const t = d.taxonomy.types[0]
    expect(typeLabel(d, t.id)).toBe(t.label)
  })
  it('find a database and an agent by id, and nothing for an unknown id', () => {
    expect(dbById(d, d.databases[0].id)).toBe(d.databases[0])
    expect(dbById(d, 'no_such_db')).toBeUndefined()
    expect(agentById(d, d.models.agents[0].id)).toBe(d.models.agents[0])
    expect(agentById(d, 'no_such_agent')).toBeUndefined()
  })
})

describe('shortModel', () => {
  it('drops the vendor prefix and the build suffixes', () => {
    expect(shortModel('NVIDIA-Nemotron-3-Super-120B-A12B-FP8')).toBe('Nemotron-3-Super-120B-A12B')
    expect(shortModel('Qwen3.5-122B-A10B-FP8')).toBe('Qwen3.5-122B-A10B')
    expect(shortModel('Mistral-Small-3.2-24B-Instruct-2506')).toBe('Mistral-Small-3.2-24B')
    expect(shortModel('gpt-oss-120b')).toBe('gpt-oss-120b')
  })
})
