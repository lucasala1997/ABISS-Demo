import crypto from 'node:crypto'
import path from 'node:path'
import { describe, expect, it } from 'vitest'
import { councilLabel, councilMenu, councilNote, councilOf, recordedCouncil } from '../../../src/data/dbStats'
import type { QuestionsFile } from '../../../src/data/detailSchema'
import { parseDemoData, type DemoData, type UserTurn } from '../../../src/data/schema'
import { ROOT, readJson } from '../cli'
import { applyDialogues, applyGeneration, type CollectionInput } from './apply'
import { buildBenchmark, readResults, type DialogueImport } from './benchmark'
import { buildGeneration, type DemoJson, type GenerationImport } from './generation'
import { loadRunPackage, type RunPackage } from './raw'

/*
 * A run with another council than the paper's: the lighter council of the uploads at the booth. The fixture is the cut of
 * the real run (run_cut, bench_cut) with the three models renamed in memory, path and folder name alike, and its question
 * ids moved (q_<x>… → q_f…) so that it can sit beside the paper's BIRD run in one demo.
 */
const RENAME: [RegExp, string][] = [
  [/NVIDIA-Nemotron-3-Super-120B-A12B-FP8/g, 'gemma-4-26B-A4B-it'],
  [/Qwen3\.5-122B-A10B-FP8/g, 'Qwen3.6-35B-A3B-FP8'],
  [/gpt-oss-120b/gi, 'gpt-oss-20b'],
]
const LIGHT = ['gpt-oss-20b', 'Qwen3.6-35B-A3B-FP8', 'gemma-4-26B-A4B-it']
const PAPER_NAMES = /gpt-oss-120b|Qwen3\.5|Nemotron/i
const light = <T>(x: T): T => JSON.parse(RENAME.reduce((text, [re, to]) => text.replace(re, to), JSON.stringify(x)).replace(/\bq_[0-9a-f](?=[0-9a-f]{15}(?:_\d+)?\b)/g, 'q_f'))

const CUT = path.join(ROOT, 'tests/fixtures/run_cut')
const RESULTS = path.join(ROOT, 'tests/fixtures/bench_cut/results')
const fresh = (): DemoJson => readJson(path.join(ROOT, 'tests/fixtures/demo_april.json'))
const lightPkg = (): RunPackage => light(loadRunPackage(CUT))
const BIRD: CollectionInput = { id: 'BIRD', source: 'test cut' }
const BOOTH: CollectionInput = { id: 'booth', source: 'Uploaded at the booth', upload: true }

/** generation then benchmark, as import_run does for an upload (the benchmark changes only the databases of its dialogues) */
function importRun(d: DemoJson, pkg: RunPackage, results: ReturnType<typeof readResults>, c: CollectionInput) {
  const g = buildGeneration(pkg, d, c)
  const withGen = applyGeneration(d, g, c)
  const b = buildBenchmark(results, withGen, c)
  const dbs = c.upload ? [...new Set([...b.files.values()].map((f) => f.db_id))].sort() : undefined
  return { g, b, d: applyDialogues(withGen, b, c.id, dbs) }
}
const parsed = (d: DemoJson): DemoData => {
  const r = parseDemoData(d)
  if (!r.ok) throw new Error(r.issues.map((i) => `${i.path}: ${i.message}`).join('\n'))
  return r.data
}
const votesOf = (files: Map<string, QuestionsFile>) =>
  [...files.values()].flatMap((f) => f.questions.flatMap((q) => q.validation.flatMap((s) => s.checks.flatMap((c) => c.votes))))
const userTurns = (b: DialogueImport) =>
  [...b.files.values()].flatMap((f) => f.dialogues.flatMap((q) => q.runs.flatMap((r) => r.turns.filter((t): t is UserTurn => t.role === 'simulated_user'))))

describe('a run with the lighter council of the booth, imported as an uploaded collection', () => {
  const before = fresh()
  const { g, b, d } = importRun(fresh(), lightPkg(), light(readResults(RESULTS)), BOOTH)

  it('imports without an error, into a valid demo JSON', () => {
    expect(g.index).toHaveLength(16)
    expect(parsed(d).collections?.find((c) => c.id === 'booth')).toMatchObject({ status: 'upload', council: LIGHT })
  })

  it('adds its three models as agents outside the paper council, after the agents the demo had', () => {
    expect(g.council).toEqual(LIGHT)
    expect(g.agents).toEqual([
      { id: 'gpt-oss-20b', name: 'gpt-oss-20b', in_council: false },
      { id: 'qwen3.6-35b-a3b-fp8', name: 'Qwen3.6-35B-A3B-FP8', in_council: false },
      { id: 'gemma-4-26b-a4b-it', name: 'gemma-4-26B-A4B-it', in_council: false },
    ])
    expect(d.models.agents.slice(0, before.models.agents.length)).toEqual(before.models.agents)
    expect(d.models.agents.slice(before.models.agents.length)).toEqual(g.agents)
    expect(d.models.council).toEqual(before.models.council)
    expect(d.models.generators).toEqual(LIGHT)
  })

  it('names its writers and voters by the light models, and no server path or model of the paper is left', () => {
    // the cut holds questions of two of the three writers
    for (const r of g.index) expect(LIGHT).toContain(r.generator_model)
    const votes = votesOf(g.files)
    expect(votes.length).toBeGreaterThan(50)
    expect(new Set(votes.map((v) => v.model))).toEqual(new Set(LIGHT))
    expect(votes.some((v) => v.wrote_question)).toBe(true)
    for (const v of votes) for (const j of v.judgments ?? []) expect(LIGHT).toContain(j.model)
    const text = JSON.stringify([...g.files.values()])
    expect(text).not.toMatch(/\/mnt\/|\/srv\//)
    expect(text).not.toMatch(PAPER_NAMES)
  })

  it('names the members of the simulated user by the light models in its dialogues', () => {
    expect(b.files.size).toBe(2)
    expect(b.skipped).toEqual([])
    const turns = userTurns(b).filter((t) => t.votes.length)
    expect(turns.length).toBeGreaterThan(0)
    for (const t of turns) {
      expect(t.votes.map((v) => v.model).sort()).toEqual([...LIGHT].sort())
      for (const m of [...(t.choice?.order ?? []), ...(t.choice?.answers.map((a) => a.model) ?? [])]) expect(LIGHT).toContain(m)
    }
    expect(JSON.stringify([...b.files.values()])).not.toMatch(PAPER_NAMES)
    // the system under test stays a system: the council's agents are not added again
    expect(b.agents.map((a) => a.id)).toEqual([])
  })

  it('adds nothing when the same run is imported again', () => {
    const again = importRun(structuredClone(d), lightPkg(), light(readResults(RESULTS)), BOOTH)
    expect(again.g.agents).toEqual([])
    expect(again.d).toEqual(d)
  })

  it('a benchmark whose council the demo does not know yet adds its members as agents too', () => {
    const withGen = applyGeneration(fresh(), g, BOOTH)
    const noAgents = { ...withGen, models: { ...withGen.models, agents: before.models.agents } }
    const only = buildBenchmark(light(readResults(RESULTS)), noAgents, BOOTH)
    expect(only.agents.map((a) => [a.name, a.in_council])).toEqual(LIGHT.map((m) => [m, false]))
  })

  it('shows the light council in the GUI: label, members of the menu, the size in the Overview, no one-model note', () => {
    const data = parsed(d)
    const one = 'california_schools'
    expect(councilOf(data, 'booth')).toEqual(LIGHT)
    expect(councilLabel(data.question_index ?? [], 'booth', one, data.models.council, { upload: true, council: recordedCouncil(data, 'booth') })).toEqual({ label: 'council · 3 LLMs', models: LIGHT })
    const menu = councilMenu(data, { collection: 'booth', db: one })
    expect(menu.label).toBe('council · 3 LLMs')
    expect(menu.members).toEqual(LIGHT)
    expect(menu.options.filter((o) => o.note === 'in this run').map((o) => o.value)).toEqual(LIGHT)
    for (const m of data.models.council) expect(menu.options.find((o) => o.value === m)?.note).toBe('not in this run')
    expect(councilMenu(data, { collection: 'booth', db: 'all' }).members).toEqual(LIGHT)
    // a run at work whose other writers have not finished: one writer so far, still the council of three
    const firstWriter = [{ model: 'gpt-oss-20b', candidates: 4, kept: 1 }]
    expect(councilNote('booth', firstWriter, true, recordedCouncil(data, 'booth'))).toBeNull()
    expect(councilLabel([{ ...data.question_index![0], collection: 'booth', generator_model: 'gpt-oss-20b' }], 'booth', data.question_index![0].db_id, data.models.council, { upload: true, council: LIGHT }).models).toEqual(LIGHT)
  })
})

describe('the paper council beside the light one', () => {
  const both = importRun(importRun(fresh(), loadRunPackage(CUT), readResults(RESULTS), BIRD).d, lightPkg(), light(readResults(RESULTS)), BOOTH).d
  const data = parsed(both)

  it('keeps the paper council for BIRD and the light one for the upload', () => {
    expect(data.collections?.find((c) => c.id === 'BIRD')).not.toHaveProperty('council')
    expect(councilOf(data, 'BIRD')).toEqual(data.models.council)
    expect(councilMenu(data, { collection: 'BIRD', db: 'financial' })).toMatchObject({ label: 'council · 3 LLMs', members: data.models.council })
    expect(councilMenu(data, { collection: 'booth', db: 'financial' })).toMatchObject({ label: 'council · 3 LLMs', members: LIGHT })
    // the agents of the paper council stay its members; the light ones never are
    expect(data.models.agents.filter((a) => a.in_council).map((a) => a.name)).toEqual(data.models.council)
    expect(data.models.agents.filter((a) => LIGHT.includes(a.name)).every((a) => a.in_council === false)).toBe(true)
  })

  it('an Uploaded database written by models of another run is named by its own writers', () => {
    const rows = (data.question_index ?? []).filter((r) => r.collection === 'booth').map((r) => ({ ...r, collection: 'Uploaded' }))
    // an older upload of the paper's council: its three models wrote the questions of old.db
    const old = 'old.db'
    const paperRows = data.models.council.map((m, i) => ({ ...data.question_index![i], collection: 'Uploaded', db_id: old, generator_model: m }))
    // the last upload recorded the light council; an older database of the paper's council keeps the paper label
    expect(councilLabel([...rows, ...paperRows], 'Uploaded', old, data.models.council, { council: LIGHT })).toEqual({ label: 'council · 3 LLMs', models: null })
    expect(councilLabel([...rows, ...paperRows], 'Uploaded', 'all', data.models.council, { council: LIGHT }).label).toBe('council · varies by database')
    // without a recorded council (a later upload of one model replaced it), the light writers still name the light council
    const lightRows = LIGHT.map((m, i) => ({ ...rows[i], db_id: 'new.db', generator_model: m }))
    expect(councilLabel(lightRows, 'Uploaded', 'new.db', data.models.council, { council: ['GPT-OSS-120B'] })).toEqual({ label: 'council · 3 LLMs', models: LIGHT })
  })

  it('rejects a recorded council of a model the demo does not know', () => {
    const bad = structuredClone(both)
    bad.collections!.find((c) => c.id === 'booth')!.council = ['nobody']
    const r = parseDemoData(bad)
    expect(r.ok ? [] : r.issues.map((i) => i.path)).toEqual([`collections[${bad.collections!.findIndex((c) => c.id === 'booth')}].council[0]`])
  })
})

/* The import of a run of the paper's council gives what it gave before the lighter council: the hash of the demo JSON and
 * of the detail files the import wrote then (generation and benchmark of run_cut and bench_cut, as BIRD and as an upload).
 * A change of the import or of these fixtures that is meant to change the output changes them: print sha(x) for each
 * collection here, check the diff of the output with the change, and paste the new hashes. */
const BEFORE: Record<string, string> = {
  BIRD: '121ad22910b5732d2dbe4347fbf16090b7d17d53fb8db55bce4084b30da9e7e5',
  booth: '8a11207ba65872d03d57e3e451bf670ec22ed574d379280f871e007abe5493c2',
}
const sha = (x: { g: GenerationImport; b: DialogueImport; d: DemoJson }) => crypto.createHash('sha256').update(JSON.stringify([x.d, [...x.g.files], [...x.b.files]])).digest('hex')

describe('a run of the paper council', () => {
  for (const c of [BIRD, { ...BOOTH, source: 'test cut' }])
    it(`imports as before the lighter council (${c.id})`, () => {
      const before = fresh()
      const x = importRun(fresh(), loadRunPackage(CUT), readResults(RESULTS), c)
      expect(x.g.agents).toEqual([])
      expect(x.g.council).toEqual(before.models.council)
      expect(x.d.models.agents).toEqual(before.models.agents)
      expect(x.d.collections?.find((e) => e.id === c.id)).not.toHaveProperty('council')
      expect(sha(x)).toBe(BEFORE[c.id])
    })
})
