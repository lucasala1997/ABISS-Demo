import { stageNumber } from './names'
import type { RunRecord, Tracking } from './raw'

export interface Removal {
  /** 0 = placeholder check, 1 to 10 = the stages */
  stage: number
  /** removed by the pair rule: the stage removed the other interpretation of the question */
  partner: boolean
}

const PARTNER = 'group_partner_removed'

/**
 * Where each removed record left the run. A council stage removed the questions whose votes decide against them;
 * a stage without votes removed the questions named by its events. The pair rule then removed the other interpretation.
 */
export function recordRemovals(t: Tracking): Map<string, Removal> {
  const out = new Map<string, Removal>()
  const put = (id: string | null, r: Removal) => {
    if (id !== null && !out.has(id)) out.set(id, r)
  }
  for (const s of [...t.stages].sort((a, b) => stageNumber(a.stage_name) - stageNumber(b.stage_name))) {
    const stage = stageNumber(s.stage_name)
    if (s.question_votes.length) {
      for (const q of s.question_votes) if (!q.aggregate_result) put(q.question_id, { stage, partner: false })
    } else {
      for (const e of s.events) if (e.event !== PARTNER) put(e.question_id, { stage, partner: false })
    }
    for (const e of s.events) if (e.event === PARTNER) put(e.question_id, { stage, partner: true })
  }
  return out
}

/** The questions no stage removed must be exactly those of the question file of the run. */
export function assertSameKept(candidates: RunRecord[], removals: Map<string, Removal>, kept: RunRecord[]): void {
  const alive = new Set(candidates.filter((q) => !removals.has(q.question_id)).map((q) => q.question_id))
  const final = new Set(kept.map((q) => q.question_id))
  const onlyImport = [...alive].filter((id) => !final.has(id))
  const onlyRun = [...final].filter((id) => !alive.has(id))
  if (!onlyImport.length && !onlyRun.length) return
  const list = (ids: string[]) => `${ids.slice(0, 10).join(', ')}${ids.length > 10 ? `, and ${ids.length - 10} more` : ''}`
  throw new Error(
    [
      'the questions the import keeps are not those of the question file of the run',
      onlyImport.length ? `kept by the import only (${onlyImport.length}): ${list(onlyImport)}` : '',
      onlyRun.length ? `kept by the run only (${onlyRun.length}): ${list(onlyRun)}` : '',
    ]
      .filter(Boolean)
      .join('\n'),
  )
}
