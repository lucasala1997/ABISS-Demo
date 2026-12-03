import fs from 'node:fs'
import path from 'node:path'
import { describe, expect, it } from 'vitest'
import type { DialoguesFile } from './detailSchema'
import { findQuestion, findRun, meaningChoices, replyChoice, resumeIndex, runOutcome } from './dialogues'
import type { UserTurn } from './schema'

const { legacy, bench, real }: { legacy: DialoguesFile[]; bench: DialoguesFile[]; real: DialoguesFile[] } = JSON.parse(fs.readFileSync(path.resolve(__dirname, '../../tests/fixtures/dialogues_cut.json'), 'utf8'))
const SYS = 'mistral-small-3.2-24b'
const old = findQuestion(legacy, 'legacy_ex_scope')!
const AMBIGUOUS = 'cdbeb2ad6a731c1e'
// two questions cut out of the real benchmark, with one tested system
const GPT = 'gpt-oss-120b'
const REAL_AMBIGUOUS = 'c4cb8f02aac6867e'
const REAL_UNANSWERABLE = '1953d1ad363115b3'
const userTurn = (files: DialoguesFile[], id: string, system: string, mode: string, meaning: number) => findRun(files, id, system, mode, meaning)!.turns.find((t): t is UserTurn => t.role === 'simulated_user')!

describe('findRun', () => {
  it('finds the dialogue of a question with a system, in a mode, for an interpretation', () => {
    expect(findRun(legacy, 'legacy_ex_scope', SYS, 'ground_truth', 1)?.correct).toBe(false)
    expect(findRun(legacy, 'legacy_ex_scope', SYS, 'predicted', 1)).toBeUndefined()
    expect(findRun(legacy, 'nope', SYS, 'ground_truth', 0)).toBeUndefined()
  })
})

describe('meaningChoices', () => {
  it('offers the interpretations that have a dialogue, with their names where the run gives them', () => {
    expect(meaningChoices(old, SYS, 'ground_truth').map((c) => [c.label, c.available])).toEqual([['All segments combined', true], ['Each segment separately', true]])
    expect(meaningChoices(findQuestion(bench, AMBIGUOUS)!, 'qwen2.5-7b', 'ground_truth').map((c) => c.label)).toEqual(['Interpretation 1', 'Interpretation 2'])
  })

  it('turns off an interpretation without a dialogue, and says why', () => {
    const second = meaningChoices(old, SYS, 'predicted')[1]
    expect(second).toMatchObject({ available: false, reason: 'No recorded dialogue for this interpretation' })
  })

  it('gives the hidden knowledge of each interpretation', () => {
    expect(meaningChoices(old, SYS, 'ground_truth')[0].hiddenKnowledge).toMatch(/collectively/)
  })
})

describe('resumeIndex', () => {
  it('is the first turn where two dialogues differ: the chat restarts from there', () => {
    expect(resumeIndex(findRun(legacy, 'legacy_ex_scope', SYS, 'ground_truth', 0)!, findRun(legacy, 'legacy_ex_scope', SYS, 'ground_truth', 1)!)).toBe(1)
    const same = findRun(legacy, 'legacy_ex_scope', SYS, 'predicted', 0)!
    expect(resumeIndex(same, same)).toBe(same.turns.length)
  })
})

describe('replyChoice', () => {
  it('reads the contest of the earlier run: wins of each candidate over the comparisons', () => {
    const c = replyChoice(userTurn(legacy, 'legacy_ex_scope', SYS, 'ground_truth', 0))
    expect(c).toMatchObject({ kind: 'contest', comparisons: 9, judges: 3, pairs: 3 })
    if (c.kind === 'contest') expect(c.rows.map((r) => [r.wins, r.winner])).toEqual([[5, true], [3, false], [1, false]])
  })

  it('reads the drawn order of the final run: who leaked, whose reply was used, who was not asked', () => {
    const c = replyChoice(userTurn(bench, AMBIGUOUS, 'qwen2.5-7b', 'ground_truth', 0))
    expect(c.kind).toBe('order')
    if (c.kind === 'order') expect(c.rows.map((r) => r.state)).toEqual(['leaked', 'used', 'not_asked'])
  })

  it('tells a fixed refusal, a reply written by hand and a refusal after the vote apart', () => {
    expect(replyChoice(userTurn(bench, 'd316d04f3a7b5d7b', 'qwen2.5-7b', 'ground_truth', 0)).kind).toBe('fixed_refusal')
    expect(replyChoice(userTurn(legacy, 'legacy_ex_scope', SYS, 'ground_truth', 1)).kind).toBe('by_hand')
    expect(replyChoice(userTurn(bench, AMBIGUOUS, 'qwen2.5-7b', 'ground_truth', 1)).kind).toBe('none')
  })

  it('tells a Technical vote that pointed to no usable part of the SQL apart from a vote of Irrelevant', () => {
    expect(replyChoice(userTurn(real, REAL_AMBIGUOUS, GPT, 'ground_truth', 0)).kind).toBe('no_reference')
    expect(replyChoice(userTurn(real, REAL_AMBIGUOUS, GPT, 'taxonomy_only', 0)).kind).toBe('none')
  })
})

describe('runOutcome', () => {
  it('scores a question with SQL by its result and an unanswerable one by its feedback', () => {
    expect(runOutcome(findRun(legacy, 'legacy_ex_scope', SYS, 'ground_truth', 0)!, 'ambiguous')).toEqual({ tone: 'ok', text: 'correct' })
    expect(runOutcome(findRun(legacy, 'legacy_ex_scope', SYS, 'predicted', 0)!, 'ambiguous')).toEqual({ tone: 'ko', text: 'incorrect' })
    expect(runOutcome(findRun(bench, 'd316d04f3a7b5d7b', 'qwen2.5-7b', 'ground_truth', 0)!, 'unanswerable')).toEqual({ tone: 'ok', text: 'explained' })
    expect(runOutcome(findRun(bench, 'd316d04f3a7b5d7b', 'qwen2.5-7b', 'taxonomy_only', 0)!, 'unanswerable')).toEqual({ tone: 'ko', text: 'not explained' })
  })
})

describe('runOutcome, where the run says why', () => {
  const wrong = findRun(real, REAL_AMBIGUOUS, GPT, 'ground_truth', 0)!

  it('gives the reason of EX for an answer that is not correct, and none for a correct one', () => {
    expect(runOutcome(wrong, 'ambiguous')).toEqual({ tone: 'ko', text: 'incorrect', reason: 'The SQL runs, but its result differs from the reference.' })
    expect(runOutcome(findRun(real, REAL_AMBIGUOUS, GPT, 'predicted', 1)!, 'ambiguous')).toEqual({ tone: 'ok', text: 'correct' })
    expect(runOutcome({ ...wrong, ex_status: 'error' }, 'ambiguous').reason).toBe('The SQL fails to run.')
    expect(runOutcome({ ...wrong, ex_status: 'timeout' }, 'ambiguous').reason).toBe('The SQL ran out of time.')
    expect(runOutcome({ ...wrong, ex_status: 'no_result' }, 'ambiguous').reason).toBe('The result could not be compared with the reference.')
  })

  it('says when the system ended with the wrong kind of answer, or with none', () => {
    expect(runOutcome(findRun(real, REAL_UNANSWERABLE, GPT, 'taxonomy_free', 0)!, 'unanswerable')).toEqual({ tone: 'ko', text: 'not explained', reason: 'The system answered with SQL, not with an explanation.' })
    expect(runOutcome(findRun(bench, AMBIGUOUS, 'qwen2.5-7b', 'taxonomy_free', 0)!, 'ambiguous').reason).toBe('The system gave no valid answer.')
    const feedback = findRun(real, REAL_UNANSWERABLE, GPT, 'ground_truth', 0)!
    expect(runOutcome({ ...feedback, correct: false, explained: null }, 'ambiguous').reason).toBe('The system answered that the question cannot be answered, and gave no SQL.')
  })

  it('says when the SQL answers the other interpretation, for Benchmarking and Four Modes alike', () => {
    expect(runOutcome({ ...wrong, matches_other_meaning: true }, 'ambiguous').otherMeaning).toBe('This SQL answers the other interpretation.')
    expect(runOutcome({ ...wrong, matches_other_meaning: false }, 'ambiguous')).not.toHaveProperty('otherMeaning')
    expect(runOutcome({ ...wrong, matches_other_meaning: null }, 'ambiguous')).not.toHaveProperty('otherMeaning')
  })
})
