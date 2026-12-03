import type { DialogueRun, DialoguesFile } from '../../../src/data/detailSchema'
import type { ModeComparison, QuestionIndexRow, ScenarioBranches, SelectedExample, Turn } from '../../../src/data/schema'
import type { DialogueImport } from './benchmark'
import type { DemoJson } from './generation'

/*
 * The dialogues recorded before the final run (scenario3_mode_comparisons and scenario2_branches of the demo JSON),
 * in the shape of the dialogue files. They are shown until the benchmark of the final run is imported.
 */

const SOURCE = 'ABISS benchmark run of April 2026'

/** The run measured whole batches: the times of single turns were estimates, and the demo no longer shows them. */
const noTimes = (turns: Turn[]): Turn[] =>
  turns.map((t) => {
    const rest: Record<string, unknown> = { ...t }
    delete rest.est_latency_ms
    delete rest.latency_measured
    return rest as Turn
  })

export function legacyDialogues(d: DemoJson): DialogueImport {
  const comparisons = (d.scenario3_mode_comparisons ?? []) as ModeComparison[]
  const branches = d.scenario2_branches as ScenarioBranches | undefined
  const examples = (d.examples ?? []) as SelectedExample[]
  const files = new Map<string, DialoguesFile>()
  const legacyRows: QuestionIndexRow[] = []

  for (const cmp of comparisons) {
    const ex = examples.find((e) => e.id === cmp.example_id)
    if (!ex || !ex.nlq) continue
    const id = `legacy_${ex.id}`
    const branch = branches && branches.example_id === ex.id && branches.agent_model === cmp.agent_model ? branches : undefined
    const first = branch?.branches.find((b) => b.id === 'collective')
    const second = branch?.branches.find((b) => b.id === 'distributive' && b.turns.length > 0 && b.user_reply !== null)

    const runs: DialogueRun[] = Object.entries(cmp.modes)
      .filter(([, run]) => run.turns.length > 0)
      .map(([mode, run]) => ({ system: cmp.agent_model, mode, meaning: 0, turns: noTimes(run.turns), predicted_subcategory: mode === 'predicted' ? cmp.predicted_subcategory : null, correct: run.correct, explained: null, provenance: cmp.provenance }))
    if (branch && second)
      runs.push({
        system: cmp.agent_model,
        mode: branch.mode,
        meaning: 1,
        turns: noTimes([branch.opening_turn, { role: 'simulated_user', relevancy: 'relevant', votes: [], text: second.user_reply!, by_hand: true }, ...second.turns]),
        predicted_subcategory: null,
        correct: second.correct,
        explained: null,
        origin_note: second.origin_note ?? null,
        outcome_note: second.outcome_note ?? null,
        reference_sql: second.reference_sql ?? null,
        provenance: second.provenance ?? 'logged',
      })
    if (!runs.length) continue

    const meanings = [
      { hidden_knowledge: ex.hidden_knowledge, gt_sql: ex.gt_sql[0] ?? null, feedback: ex.feedback, ...(first ? { label: first.label } : {}) },
      ...(second ? [{ hidden_knowledge: null, gt_sql: second.reference_sql ?? null, feedback: null, label: second.label }] : []),
    ]
    const name = `${ex.db_id}/${ex.subcategory}.json`
    let file = files.get(name)
    if (!file) files.set(name, (file = { collection: ex.dataset, db_id: ex.db_id, subcategory: ex.subcategory, source: SOURCE, dialogues: [] }))
    file.dialogues.push({ question_id: id, question: { nlq: ex.nlq, type: ex.type, evidence: ex.evidence, meanings }, runs })

    const results: Record<string, (boolean | null)[]> = {}
    for (const r of runs) (results[r.mode] ??= meanings.map(() => null))[r.meaning] = r.correct
    legacyRows.push({
      id,
      collection: ex.dataset,
      db_id: ex.db_id,
      subcategory: ex.subcategory,
      type: ex.type,
      style: ex.style,
      requested_difficulty: ex.difficulty,
      generator_model: null,
      nlq: ex.nlq,
      outcome: 'accepted',
      meanings: meanings.length,
      run: 'legacy',
      benchmarked: [{ system: cmp.agent_model, results }],
    })
  }
  return { kind: 'legacy', files, benchmarked: new Map(), agents: [], legacyRows, skipped: [] }
}
