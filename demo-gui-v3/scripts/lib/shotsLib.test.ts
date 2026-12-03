import { describe, expect, it } from 'vitest'
import { PAPER_SHOTS, belowMinimum, entriesToClear, ptOf } from './shotsLib'

describe('ptOf', () => {
  it('converts CSS pixels to points in the PDF, given the width of the shot and of the figure', () => {
    expect(ptOf(14, 500, 252)).toBeCloseTo(7.056)
    expect(ptOf(14, 1000, 516)).toBeCloseTo(7.224)
  })
})

describe('PAPER_SHOTS', () => {
  it('asks for the two figures of the v2 paper, one column and one page wide, with their smallest text size', () => {
    expect(PAPER_SHOTS.map((s) => [s.name, s.widthCss, s.widthPt, s.minPt])).toEqual([
      ['stage6-information-sufficiency', 600, 252, 5.8],
      ['four-modes-interpretation1', 1200, 516, 6],
    ])
  })
  it('sets the flat text size so that it prints at the minimum of the shot', () => {
    for (const s of PAPER_SHOTS) expect(ptOf(s.textPx, s.widthCss, s.widthPt)).toBeGreaterThanOrEqual(s.minPt)
  })
})

describe('belowMinimum', () => {
  it('lists the texts smaller than the minimum, smallest first', () => {
    const sizes = [{ text: 'a', pt: 7.1 }, { text: 'b', pt: 5.7 }, { text: 'c', pt: 6.2 }, { text: 'd', pt: 7 }]
    expect(belowMinimum(sizes, 7).map((s) => s.text)).toEqual(['b', 'c'])
  })
})

describe('entriesToClear', () => {
  it('clears the screenshots of npm run shots and keeps shots/paper', () => {
    expect(entriesToClear(['01-overview.png', 'crops', 'paper', '10-data-error.png'])).toEqual(['01-overview.png', 'crops', '10-data-error.png'])
  })
})
