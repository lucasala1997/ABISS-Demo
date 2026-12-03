import fs from 'node:fs'
import path from 'node:path'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it, vi } from 'vitest'
import { DataContext } from '../data/context'
import { parseDemoData } from '../data/schema'
import { countLine } from '../live/dialog'
import { fullTaxonomyClick, postScript, setGroup, type GatewaySettings, type RunSettingsT } from '../live/api'
import { SubcategoryPicker } from './RunSettingsForm'

/* The subcategories of the run settings: one block per category, the full-taxonomy button, the count line. The tests run
 * in node (jsdom needs node >= 20.19): the markup is rendered to a string, the clicks are the pure helpers of api.ts that
 * the picker calls; npm run e2e:live clicks the real button. */

// the 13 classes and kinds of gateway/abiss_gateway/jobs.py (CATEGORIES, KINDS), in its order
const KINDS = {
  AnswerableWithoutEvidence: 'answerable',
  AnswerableWithEvidence: 'answerable',
  ConflictingKnowledge: 'ambiguous',
  ImproperQuestion: 'unanswerable',
  LexicalVagueness: 'ambiguous',
  MissingExternalKnowledge: 'unanswerable',
  MissingSchemaEntities: 'unanswerable',
  MissingSchemaRelationships: 'unanswerable',
  MissingUserKnowledge: 'ambiguous',
  SemanticMappingEntityAmbiguity: 'ambiguous',
  SemanticMappingLexicalOverlap: 'ambiguous',
  StructureAmbiguityAttachment: 'ambiguous',
  StructureAmbiguityScope: 'ambiguous',
} as const
const ALL = Object.keys(KINDS)
const FOUR = ['AnswerableWithoutEvidence', 'LexicalVagueness', 'MissingSchemaRelationships', 'StructureAmbiguityAttachment']

// the taxonomy of the data: the names of the ABISS paper
const parsed = parseDemoData(JSON.parse(fs.readFileSync(path.resolve(__dirname, '../../tests/fixtures/demo_april.json'), 'utf8')))
if (!parsed.ok) throw new Error(parsed.issues.map((i) => `${i.path}: ${i.message}`).join('\n'))
const DATA = parsed.data

const picker = (value: string[], categories: string[] = ALL) =>
  renderToStaticMarkup(
    createElement(
      DataContext.Provider,
      { value: DATA },
      createElement(SubcategoryPicker, { categories, kinds: KINDS as GatewaySettings['category_kinds'], value, onChange: () => {} }),
    ),
  )

/** The markup of a category block, up to the next block */
function block(out: string, label: string): string {
  const at = out.indexOf(`aria-label="${label} subcategories"`)
  expect(at).toBeGreaterThan(-1)
  const cut = out.slice(at + 10).search(/<div[^>]*aria-label="[^"]* subcategories"/)
  return out.slice(at, cut === -1 ? undefined : at + 10 + cut)
}
const chipLabels = (html: string) => [...html.matchAll(/<input type="checkbox"[^>]*\/>([^<]+)<\/label>/g)].map((m) => m[1])
const fullButton = (out: string) => /<button[^>]*aria-pressed="(true|false)"[^>]*>(.*?)<\/button>/.exec(out)

describe('the subcategory picker', () => {
  it('shows one block per category, each with its own subcategories and the count chosen', () => {
    const out = picker(FOUR)
    expect(out.match(/aria-label="[^"]* subcategories"/g)).toHaveLength(3 + 3)  // three blocks, three all/none buttons
    expect(chipLabels(block(out, 'Answerable'))).toEqual(['Without Evidence', 'With Evidence'])
    expect(chipLabels(block(out, 'Ambiguous'))).toEqual([
      'Scope Ambiguity',
      'Attachment Ambiguity',
      'Lexical Overlap',
      'Entity Ambiguity',
      'Lexical Vagueness',
      'Missing User Knowledge',
      'Conflicting Knowledge',
    ])
    expect(chipLabels(block(out, 'Unanswerable'))).toEqual(['Missing Entities or Attributes', 'Missing Relationships', 'Missing External Knowledge', 'Improper Question'])
    expect(block(out, 'Answerable')).toContain('1 of 2')
    expect(block(out, 'Ambiguous')).toContain('2 of 7')
    expect(block(out, 'Unanswerable')).toContain('1 of 4')
  })

  it('the two subcategories of a category sit together under its name; single-name categories stay plain', () => {
    const amb = block(picker(FOUR), 'Ambiguous')
    expect(amb).toContain('aria-label="Structure Ambiguity"')
    expect(amb).toContain('>Structure Ambiguity:</span>')
    expect(amb).toContain('>Semantic Mapping Ambiguity:</span>')
    expect(amb).not.toContain('>Lexical Vagueness:</span>')
    expect(block(picker(FOUR), 'Unanswerable')).toContain('>Missing Schema Elements:</span>')
    expect(block(picker(FOUR), 'Answerable')).not.toContain('Answerable:</span>')
  })

  it('a block header selects its subcategories, or clears them when they are all chosen', () => {
    expect(block(picker(FOUR), 'Unanswerable')).toContain('aria-label="Select all Unanswerable subcategories"')
    const unanswerable = ALL.filter((c) => KINDS[c as keyof typeof KINDS] === 'unanswerable')
    const next = setGroup(FOUR, unanswerable, true, ALL)
    expect(block(picker(next), 'Unanswerable')).toContain('4 of 4')
    expect(block(picker(next), 'Unanswerable')).toContain('aria-label="Clear the Unanswerable subcategories"')
    expect(block(picker(next), 'Ambiguous')).toContain('aria-label="Select all Ambiguous subcategories"')
  })

  it('names the full taxonomy as the ABISS default, with N from the taxonomy the gateway offers', () => {
    const out = picker(FOUR)
    expect(fullButton(out)?.[2].replace(/<[^>]+>/g, '')).toBe('Full taxonomy · ABISS default')
    expect(out).toContain('ABISS generates all 13 subcategories by default; pick fewer for a quicker run')
    const five = ALL.slice(0, 5)
    expect(picker(five.slice(0, 1), five)).toContain('ABISS generates all 5 subcategories by default')
  })

  it('the button selects all N subcategories and then shows as active; a second click gives back the four', () => {
    expect(fullButton(picker(FOUR))?.[1]).toBe('false')
    const { next, before } = fullTaxonomyClick(FOUR, ALL, null)
    expect(next).toEqual(ALL)
    const out = picker(next)
    expect(fullButton(out)?.[1]).toBe('true')
    expect(block(out, 'Answerable')).toContain('2 of 2')
    expect(block(out, 'Ambiguous')).toContain('7 of 7')
    expect(block(out, 'Unanswerable')).toContain('4 of 4')
    expect(fullTaxonomyClick(next, ALL, before).next).toEqual(FOUR)
  })

  it('is active when every subcategory was chosen by hand, whatever the order', () => {
    expect(fullButton(picker([...ALL].reverse()))?.[1]).toBe('true')
  })
})

describe('the estimate of the full taxonomy', () => {
  it('the form asks the gateway with all N subcategories, and the count line reads its answer', async () => {
    const settings: RunSettingsT = { models: ['gpt-oss-120b'], categories: FOUR, styles: ['formal'], difficulties: ['simple'], n_samples: 1 }
    const full = { ...settings, categories: fullTaxonomyClick(settings.categories, ALL, null).next }
    const fetcher = vi.fn(async () => new Response(JSON.stringify({ script: '#!/bin/bash\n', candidates: 13, questions: 20 }), { headers: { 'Content-Type': 'application/json' } }))
    const r = await postScript('u1', full, fetcher as unknown as typeof fetch)
    const sent = JSON.parse(String((fetcher.mock.calls[0] as unknown as [string, RequestInit])[1].body)) as { settings: RunSettingsT }
    expect(sent.settings.categories).toEqual(ALL)
    expect(r.ok && countLine(r.data)).toBe('≈ 13 candidates (20 questions: ambiguous ones have two readings)')
  })
})
