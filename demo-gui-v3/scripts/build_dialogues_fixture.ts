/*
 * npm run fixture:dialogues
 * Rebuilds tests/fixtures/dialogues_cut.json, the dialogues the tests of the screens read, from the other fixtures:
 * "legacy" from the JSON of April, "bench" from the hand-built result file, "real" from the cut of the real benchmark.
 * To run when the import of the dialogues changes: the tests of the import compare this file with what they build.
 */
import path from 'node:path'
import { ROOT, readJson, writeJson } from './lib/cli'
import { applyGeneration } from './lib/run/apply'
import { buildBenchmark, readResults } from './lib/run/benchmark'
import { buildGeneration } from './lib/run/generation'
import { legacyDialogues } from './lib/run/legacy'
import { loadRunPackage } from './lib/run/raw'

const fixture = (name: string) => path.join(ROOT, 'tests/fixtures', name)
const april = () => readJson(fixture('demo_april.json'))
const bench = (runCut: string, results: string, id: string) => {
  const collection = { id, source: 'test cut' }
  const d = april()
  const demo = applyGeneration(d, buildGeneration(loadRunPackage(fixture(runCut)), d, collection), collection)
  return [...buildBenchmark(readResults(fixture(results)), demo, collection).files.values()]
}

writeJson(fixture('dialogues_cut.json'), {
  legacy: [...legacyDialogues(april()).files.values()],
  bench: bench('run_cut', 'bench_cut/results', 'BIRD'),
  real: bench('run_cut_spider', 'bench_real/results', 'Spider'),
})
console.log(`written ${fixture('dialogues_cut.json')}`)
