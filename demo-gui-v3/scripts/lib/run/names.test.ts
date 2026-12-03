import path from 'node:path'
import { describe, expect, it } from 'vitest'
import { ROOT, readJson } from '../cli'
import { competitorId, internalNames, modelName, stageNumber, stripModelPaths, subcategoryId } from './names'

const d = readJson(path.join(ROOT, 'tests/fixtures/demo_april.json'))
const council: string[] = d.models.council

describe('modelName', () => {
  it('maps the path of a model on the server to its name in the demo', () => {
    expect(modelName('/mnt/x/models/gpt-oss-120b', council)).toBe('GPT-OSS-120B')
    expect(modelName('/mnt/x/models/NVIDIA-Nemotron-3-Super-120B-A12B-FP8', council)).toBe('NVIDIA-Nemotron-3-Super-120B-A12B-FP8')
    expect(modelName('nemotron-3-super-120b-a12b', council)).toBe('NVIDIA-Nemotron-3-Super-120B-A12B-FP8')
  })

  it('stops on a model the demo does not know', () => {
    expect(() => modelName('/x/Unknown-1B', council)).toThrow(/Unknown-1B/)
  })
})

describe('subcategoryId and competitorId', () => {
  it('finds a subcategory by the category object of a record', () => {
    expect(subcategoryId({ name: 'Structure Ambiguity', subname: 'Scope Ambiguity' }, d.taxonomy)).toBe('scope')
    expect(subcategoryId({ name: 'Improper Question', subname: null }, d.taxonomy)).toBe('improper')
  })

  it('finds a subcategory by the label of a stage 9 competitor', () => {
    expect(competitorId('Structure Ambiguity (Scope Ambiguity)', d.taxonomy)).toBe('scope')
    expect(competitorId('Improper Question', d.taxonomy)).toBe('improper')
  })
})

describe('stageNumber', () => {
  it('numbers the steps of the final run, the placeholder check being 0', () => {
    expect(stageNumber('placeholder_check')).toBe(0)
    expect(stageNumber('information_sufficiency')).toBe(6)
    expect(stageNumber('style_conformance')).toBe(10)
  })

  it('stops on a stage it does not know', () => {
    expect(() => stageNumber('new_stage')).toThrow(/new_stage/)
  })
})

describe('texts written by the import', () => {
  it('replaces the path of a model with its name', () => {
    const out = stripModelPaths('no model reached it: /mnt/gio/models/gpt-oss-120b: another result; /mnt/gio/models/Qwen3.5-122B-A10B-FP8: another result', council)
    expect(out).toBe('no model reached it: GPT-OSS-120B: another result; Qwen3.5-122B-A10B-FP8: another result')
  })

  it('finds the internal names', () => {
    expect(internalNames('final run R5 on /mnt/a')).toHaveLength(2)
    expect(internalNames('ABISS final generation run on BIRD dev, 9 Nov 2026')).toEqual([])
  })
})
