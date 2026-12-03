import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { describe, expect, it } from 'vitest'
import { CountLine, ModelChoice, ScriptEditor } from './RunSettingsForm'
import { EditedScriptMarker } from './UploadDialog'

const editor = (generated: string | null, edited: string | null) =>
  renderToStaticMarkup(createElement(ScriptEditor, { generated, edited, onEdit: () => {} }))

describe('the run.sh editor of operator mode', () => {
  it('is disabled and says so while the generated script has not arrived', () => {
    const out = editor(null, null)
    expect(out).toMatch(/<textarea[^>]*\sdisabled=""/)
    expect(out).toContain('Loading run.sh')
  })

  it('holds the generated script, editable, once it is there', () => {
    const out = editor('#!/bin/bash\necho generated\n', null)
    expect(out).not.toMatch(/<textarea[^>]*\sdisabled=""/)
    expect(out).toContain('echo generated')
    expect(out).not.toContain('Undo edits')
  })

  it('holds the edited script, with its undo', () => {
    const out = editor('#!/bin/bash\n', '#!/bin/bash\necho edited\n')
    expect(out).toContain('echo edited')
    expect(out).toContain('Undo edits')
  })
})

describe('the count line', () => {
  it('candidates first, as the Results tile counts them', () => {
    expect(renderToStaticMarkup(createElement(CountLine, { preview: { script: '', candidates: 12, questions: 18 }, loading: false }))).toContain(
      '≈ 12 candidates (18 questions: ambiguous ones have two readings)',
    )
  })
})

describe('the marker next to Start', () => {
  it('shows when an edited run.sh will be sent, and only then', () => {
    expect(renderToStaticMarkup(createElement(EditedScriptMarker, { script: '#!/bin/bash\necho edited\n' }))).toContain('edited run.sh')
    expect(renderToStaticMarkup(createElement(EditedScriptMarker, { script: undefined }))).toBe('')
  })
})

describe('the models', () => {
  const models = ['gpt-oss-120b', 'Qwen3.5-122B-A10B-FP8', 'NVIDIA-Nemotron-3-Super-120B-A12B-FP8']
  const choice = (single: boolean, value: string[]) => renderToStaticMarkup(createElement(ModelChoice, { models, value, single, onChange: () => {} }))

  it('are checkboxes for the in-process council', () => {
    const out = choice(false, models)
    expect(out.match(/type="checkbox"/g)).toHaveLength(3)
    expect(out).not.toContain('Live mode')
  })

  it('are a single choice in the live mode, which says that one model writes and judges', () => {
    const out = choice(true, ['gpt-oss-120b'])
    expect(out).toContain('role="radiogroup"')
    expect(out.match(/role="radio"/g)).toHaveLength(3)
    expect(out.match(/aria-checked="true"/g)).toHaveLength(1)
    expect(out).not.toContain('type="checkbox"')
    expect(out).toContain('Live mode: one model writes and judges (the paper’s council has three)')
  })
})
