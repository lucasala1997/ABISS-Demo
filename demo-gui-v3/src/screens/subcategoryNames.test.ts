import fs from 'node:fs'
import path from 'node:path'
import * as Tooltip from '@radix-ui/react-tooltip'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { Phase1Card } from '../components/Phase1Card'
import { StageDetail } from '../components/StageDetail'
import { PairwiseVotes } from '../components/StageVotes'
import { DataContext } from '../data/context'
import type { QuestionDetail } from '../data/detailSchema'
import { parseDemoData, type DemoData, type ValidationStage } from '../data/schema'
import { Subcategories } from './Results'

/* Every screen that prints a subcategory prints the name of the ABISS paper (taxonomy of the camera-ready), with its
 * category when the name alone would not say what it is. Rendered to a string, as the other component tests. */

const fixtures = path.resolve(__dirname, '../../tests/fixtures')
const parsed = parseDemoData(JSON.parse(fs.readFileSync(path.join(fixtures, 'demo_april.json'), 'utf8')))
if (!parsed.ok) throw new Error(parsed.issues.map((i) => `${i.path}: ${i.message}`).join('\n'))
const d: DemoData = parsed.data
const { questions, stages }: { questions: QuestionDetail[]; stages: ValidationStage[] } = JSON.parse(fs.readFileSync(path.join(fixtures, 'details_cut.json'), 'utf8'))

const html = (el: ReturnType<typeof createElement>) => renderToStaticMarkup(createElement(DataContext.Provider, { value: d }, createElement(Tooltip.Provider, null, el))).replace(/<!-- -->/g, '')

describe('subcategory names on the screens', () => {
  it('Results: the per-subcategory table', () => {
    const zero = { candidates: 0, kept: 0 }
    const out = html(
      createElement(Subcategories, {
        s: { bySubcategory: [{ subcategory: 'ans_with_evidence', type: 'answerable', ...zero }, { subcategory: 'scope', type: 'ambiguous', ...zero }] } as never,
        onOpen: () => {},
      }),
    )
    expect(out).toContain('Answerable · With Evidence')
    expect(out).toContain('Structure Ambiguity · Scope Ambiguity')
  })

  it('stage votes: the compared subcategory', () => {
    const vote = { model: 'm', vote: 'pass' as const, est_latency_ms: null, rationale: null, against: 'missing_relationships' }
    const out = html(createElement(PairwiseVotes, { votes: [vote], stage: stages[0] }))
    expect(out).toContain('vs <span class="font-semibold text-ink">Missing Schema Elements · Missing Relationships</span>')
  })

  it('stage detail: the subcategories a stage applies to', () => {
    const stage = { ...stages[0], applies_to: ['answerable'], applies_to_subcategories: ['ans_with_evidence', 'entity'] } as ValidationStage
    const q = { type: 'answerable', validation: [{ stage: stage.id, outcome: 'skipped', checks: [] }] } as unknown as QuestionDetail
    expect(html(createElement(StageDetail, { q, stage, collection: 'x' }))).toContain('Applies to Answerable · With Evidence, Semantic Mapping Ambiguity · Entity Ambiguity questions only.')
  })

  it('the question card: the subcategory of the question', () => {
    const q = { ...questions[0], subcategory: 'ans_without_evidence', type: 'answerable' } as QuestionDetail
    expect(html(createElement(Phase1Card, { q, status: () => 'done' as never, thinking: false, compact: true }))).toContain('Answerable · Without Evidence')
  })
})
