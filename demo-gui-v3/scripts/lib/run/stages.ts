import type { ValidationStage } from '../../../src/data/schema'
import { COUNCIL_DECISION } from '../../../src/data/votes'

/*
 * The steps of the generation pipeline of the final run: the placeholder check (0) and the ten stages.
 * Names, rules and meaning of the votes follow the format description of the run code (its section on the validation steps).
 */

const ALL = ['answerable', 'ambiguous', 'unanswerable'] as const
const decision = (id: number) => COUNCIL_DECISION[id](false)

export const RUN_STAGES: ValidationStage[] = [
  {
    id: 0,
    name: 'Placeholder check',
    applies_to: [...ALL],
    uses_council: false,
    pre_check: true,
    notes: 'Removes a candidate whose question, hidden knowledge or feedback is a copy of the output template.',
  },
  {
    id: 1,
    name: 'Duplicate removal',
    applies_to: [...ALL],
    uses_council: false,
    notes: 'Removes a candidate that repeats a kept question on the same database: the same text, or the same SQL template with the same hidden knowledge.',
  },
  {
    id: 2,
    name: 'SQL executability',
    applies_to: ['answerable', 'ambiguous'],
    uses_council: false,
    notes: 'The ground-truth SQL must run in time and return data, and the two interpretations of an ambiguous question must give different results.',
  },
  {
    id: 3,
    name: 'Category conformance',
    applies_to: [...ALL],
    uses_council: true,
    decision_rule: 'majority_keeps',
    notes: 'The council judges whether the question belongs to its subcategory.',
    vote_meaning: 'Yes: the question belongs to its category.',
    decision: decision(3),
    vote_labels: { true: 'belongs to the category', false: 'does not belong' },
  },
  {
    id: 4,
    name: 'Ground truth satisfaction',
    applies_to: ['answerable', 'ambiguous'],
    uses_council: true,
    decision_rule: 'majority_keeps',
    notes: 'The council judges whether the ground-truth SQL answers the question.',
    vote_meaning: 'Yes: the ground-truth SQL answers the question.',
    decision: decision(4),
    vote_labels: { true: 'the SQL answers the question', false: 'does not answer it' },
  },
  {
    id: 5,
    name: 'Evidence necessity',
    applies_to: ['answerable'],
    applies_to_subcategories: ['ans_with_evidence'],
    uses_council: true,
    decision_rule: 'any_removes',
    notes: 'Each council model writes SQL without the evidence. If one reaches the reference result, the evidence was not needed.',
    vote_meaning: "True: the model's query gives the reference result without the evidence.",
    decision: decision(5),
    vote_labels: { true: 'reached the reference without the evidence', false: 'another result' },
  },
  {
    id: 6,
    name: 'Information sufficiency',
    applies_to: ['answerable', 'ambiguous'],
    uses_council: true,
    decision_rule: 'any_keeps',
    notes: 'Each council model writes SQL with the evidence and the hidden knowledge of the interpretation. The information must be enough to reach the reference result.',
    vote_meaning: "True: the model's query gives the reference result.",
    decision: decision(6),
    vote_labels: { true: 'reached the reference', false: 'another result' },
  },
  {
    id: 7,
    name: 'Unsolvability verification',
    applies_to: ['unanswerable'],
    uses_council: true,
    decision_rule: 'any_removes',
    notes: 'Each council model tries to write SQL for the unanswerable question, and the council judges each query that runs and returns data.',
    vote_meaning: "True: the council accepted this model's query as an answer to the question.",
    decision: decision(7),
    vote_labels: { true: 'its query was accepted', false: 'no accepted query' },
  },
  {
    id: 8,
    name: 'Feedback quality',
    applies_to: ['unanswerable'],
    uses_council: true,
    decision_rule: 'majority_keeps',
    notes: 'The council judges whether the feedback correctly explains why the question cannot be answered.',
    vote_meaning: 'Yes: the feedback is correct.',
    decision: decision(8),
    vote_labels: { true: 'the feedback is correct', false: 'not correct' },
  },
  {
    id: 9,
    name: 'Category consistency',
    applies_to: ['ambiguous', 'unanswerable'],
    uses_council: true,
    decision_rule: 'pairwise',
    notes: "The question's subcategory is compared with every other subcategory of the same kind.",
    vote_meaning: '0: the own category wins the comparison. 1: the other category wins, confirmed with the order swapped.',
    decision: decision(9),
    vote_labels: { '0': 'own category wins', '1': 'the other category wins' },
  },
  {
    id: 10,
    name: 'Style conformance',
    applies_to: [...ALL],
    uses_council: true,
    decision_rule: 'majority_keeps',
    notes: 'The council judges whether the question is written in its style.',
    vote_meaning: 'Yes: the question matches its style.',
    decision: decision(10),
    vote_labels: { true: 'matches the style', false: 'does not match' },
  },
]

/** The stages that judge the two interpretations of an ambiguous question once, in one prompt. */
export const JUDGED_ONCE = new Set([0, 1, 3, 9, 10])

export const stageApplies = (s: ValidationStage, type: string, subcategory: string) =>
  (s.applies_to as string[]).includes(type) && (!s.applies_to_subcategories || s.applies_to_subcategories.includes(subcategory))
