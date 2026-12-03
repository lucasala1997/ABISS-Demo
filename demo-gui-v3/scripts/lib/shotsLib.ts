/* Pure helpers of scripts/shots.ts. */

/* The figures of paper-icde/main-v2.tex (GUI v2). The PNGs of the first GUI (funnel-rejected-strip-stage7,
 * four-mode-columns, live-you-are-the-agent) stay in shots/paper for main.tex: this script does not redo them. */
export interface PaperShot {
  name: 'stage6-information-sufficiency' | 'four-modes-interpretation1'
  /** width of the shot in CSS pixels */
  widthCss: number
  /** width of the figure in the PDF */
  widthPt: number
  /** smallest text size accepted in the PDF. Below 7 pt (the old rule) because the clean paper must stay in 4 pages:
   * decision.md D66, with the precedent of D50 (figures printed at 4.7-5.8 pt). */
  minPt: number
  /** every text of the shot is set to this size in CSS pixels (headings included), so that none is larger than needed */
  textPx: number
}

export const PAPER_SHOTS: PaperShot[] = [
  { name: 'stage6-information-sufficiency', widthCss: 600, widthPt: 252, minPt: 5.8, textPx: 14 },
  { name: 'four-modes-interpretation1', widthCss: 1200, widthPt: 516, minPt: 6, textPx: 14 },
]

/** The size in the PDF of a text of `px` CSS pixels, in a shot of `widthCss` printed `widthPt` wide. */
export const ptOf = (px: number, widthCss: number, widthPt: number) => (px * widthPt) / widthCss

export interface TextSize {
  text: string
  pt: number
}

export const belowMinimum = (sizes: TextSize[], min: number) => sizes.filter((s) => s.pt < min).sort((a, b) => a.pt - b.pt)

/** npm run shots replaces its own screenshots; shots/paper belongs to npm run shots:paper. */
export const entriesToClear = (entries: string[]) => entries.filter((e) => e !== 'paper')
