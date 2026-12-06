/*
 * TO REDO FOR THE DEMO V2: the walk of `npm run shots` below is the one of the first version (see demo-gui-v1/).
 * Until it is rewritten on the new screens, it does not produce usable screenshots. `npm run shots:paper` is
 * rewritten for the v2 GUI (figures of paper-icde/main-v2.tex).
 *
 * npm run shots — builds a copy of the app, serves it with `vite preview`, and saves screenshots of every
 * screen at 1440×900 @2x into shots/ (full screens) and shots/crops/ (single components).
 * Also checks that What-if is invisible without flags.
 * npm run shots:paper — saves only the components for the figures of the paper into shots/paper/, at the width
 * of the figure, every text at one size, and fails if a text comes out below the minimum of the figure (shotsLib.ts).
 * Neither command touches the screenshots of the other, nor dist/.
 */
import { spawn } from 'node:child_process'
import fs from 'node:fs'
import path from 'node:path'
import { chromium, type Page } from 'playwright'
import { DATA_FILE } from '../plugins/demo-data'
import { PAPER_SHOTS, belowMinimum, entriesToClear, ptOf, type PaperShot, type TextSize } from './lib/shotsLib'

const ROOT = path.resolve(import.meta.dirname, '..')
const OUT = path.join(ROOT, 'shots')
const CROPS = path.join(OUT, 'crops')
const PAPER = path.join(OUT, 'paper')
const BUILD = 'node_modules/.shots-build'
const PORT = 4317
const BASE = `http://localhost:${PORT}/`
const data = JSON.parse(fs.readFileSync(DATA_FILE, 'utf8'))

const run = (cmd: string, args: string[]) =>
  new Promise<void>((res, rej) => {
    const p = spawn(cmd, args, { cwd: ROOT, stdio: 'inherit' })
    p.on('exit', (c) => (c === 0 ? res() : rej(new Error(`${cmd} ${args.join(' ')} exited ${c}`))))
  })

async function waitFor(url: string, ms = 20_000) {
  const t0 = Date.now()
  while (Date.now() - t0 < ms) {
    try {
      if ((await fetch(url)).ok) return
    } catch {
      // not up yet
    }
    await new Promise((r) => setTimeout(r, 250))
  }
  throw new Error(`preview server not reachable at ${url}`)
}

/** The screenshots show what the app shows: decided by the same flag as the build (.env.local, decision of Luca, 5 nov). */

const launch = () => chromium.launch().catch(() => chromium.launch({ channel: 'chrome' }))

/** Builds into its own folder and serves it for the time of `f`. */
async function withServer(f: () => Promise<void>) {
  await run('npx', ['vite', 'build', '--outDir', BUILD, '--logLevel', 'warn'])
  const server = spawn('npx', ['vite', 'preview', '--outDir', BUILD, '--port', String(PORT), '--strictPort'], { cwd: ROOT, stdio: 'ignore' })
  try {
    await waitFor(BASE)
    await f()
  } finally {
    server.kill()
  }
}

/* ---------- npm run shots:paper ---------- */

const settle = async (page: Page, q: string) => {
  await page.goto('about:blank')
  await page.goto(BASE + q)
  await page.waitForLoadState('networkidle')
  await page.evaluate(() => document.fonts.ready)
  await page.waitForTimeout(400)
}

/** Takes components out of the page, alone and in this order, at the width of the figure. The page is reloaded before the next shot. */
const isolate = (page: Page, sels: string[], width: number, padding: number, gap: number) =>
  page.evaluate(
    `(() => {
      const box = document.createElement('div')
      box.dataset.paperShot = 'true'
      box.style.cssText = 'width:${width}px;padding:${padding}px;box-sizing:border-box;background:var(--bg);display:flex;flex-direction:column;gap:${gap}px'
      for (const sel of ${JSON.stringify(sels)}) {
        const el = document.querySelector('[data-shot="' + sel + '"]')
        if (!el) throw new Error('[data-shot=' + sel + '] not found')
        box.append(el)
      }
      document.body.replaceChildren(box)
    })()`,
  )

/** Every visible text of the shot with its size in the PDF; an SVG text is scaled by its viewBox. */
const measure = (page: Page, shot: PaperShot) =>
  page.evaluate(
    `(() => {
      const root = document.querySelector('[data-paper-shot]')
      const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT)
      const out = []
      while (walker.nextNode()) {
        const t = walker.currentNode.textContent.trim()
        const el = walker.currentNode.parentElement
        if (!t || !el.getClientRects().length) continue
        const svg = el.closest('svg')
        const scale = svg ? svg.getScreenCTM().a : 1
        out.push({ text: t.slice(0, 40), px: parseFloat(getComputedStyle(el).fontSize) * scale })
      }
      return out
    })()`,
  ).then((list) => (list as { text: string; px: number }[]).map((x): TextSize => ({ text: x.text, pt: Math.round(ptOf(x.px, shot.widthCss, shot.widthPt) * 100) / 100 })))

/** Only for the figures: one text size, and less air inside the cards, the SQL blocks and the turns of the dialogues. */
const FIGURE_CSS = (px: number) => `
  [data-paper-shot] *:not(svg):not(svg *) { font-size: ${px}px !important; line-height: 1.25 !important }
  [data-paper-shot] .sql, [data-paper-shot] .sql * { line-height: 1.2 !important }
  [data-paper-shot] .sql { padding: 4px 6px !important }
  [data-paper-shot] li { padding: 6px 8px !important; gap: 4px !important }
  [data-paper-shot] [data-shot=stage-line] button > span:nth-child(2) { display: none }
  [data-paper-shot] [data-shot=stage-line] button { gap: 2px }
  [data-paper-shot] [data-shot=stage-detail] { padding: 8px; gap: 6px }
  [data-paper-shot] [data-shot=modes-columns] { padding: 0 !important; gap: 6px !important }
  [data-paper-shot] [data-shot=modes-columns] [class*='font-mono'][class*='font-normal'] { display: none }
  [data-paper-shot] [data-shot=modes-columns] section { padding: 8px; gap: 6px }
  [data-paper-shot] [data-shot=modes-columns] section > div > div > div,
  [data-paper-shot] [data-shot=modes-columns] section > div > div > button { padding: 6px !important; gap: 4px !important }
`

async function paperMain() {
  fs.mkdirSync(PAPER, { recursive: true })
  const problems: string[] = []
  const report: Record<string, unknown> = {}
  await withServer(async () => {
    const browser = await launch()
    const ctx = await browser.newContext({ viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 2, reducedMotion: 'reduce' })
    const page = await ctx.newPage()
    page.on('pageerror', (e) => problems.push(`page error: ${e.message}`))

    const capture = async (shot: PaperShot, sels: string[], callouts: Record<string, string> = {}) => {
      await isolate(page, sels, shot.widthCss, 8, 8)
      await page.addStyleTag({ content: FIGURE_CSS(shot.textPx) })
      await page.waitForTimeout(300)
      const file = path.join(PAPER, `${shot.name}.png`)
      const box = page.locator('[data-paper-shot]')
      await box.screenshot({ path: file })
      const size = (await box.boundingBox())!
      const sizes = await measure(page, shot)
      const small = belowMinimum(sizes, shot.minPt)
      const smallest = Math.min(...sizes.map((x) => x.pt))
      // where the numbered callouts of the figure go: left edge, right edge and vertical middle of each element, as
      // fractions of the image from its bottom-left corner (the coordinates of the TikZ scope of the figure)
      const at: Record<string, [number, number, number]> = {}
      for (const [n, sel] of Object.entries(callouts)) {
        const r = await page.locator(sel).first().boundingBox()
        if (!r) {
          problems.push(`${shot.name}: callout ${n} (${sel}) not found`)
          continue
        }
        const f = (v: number) => Math.round(v * 1000) / 1000
        at[n] = [f((r.x - size.x) / size.width), f((r.x + r.width - size.x) / size.width), f(1 - (r.y + r.height / 2 - size.y) / size.height)]
      }
      report[shot.name] = { css_px: [shot.widthCss, Math.round(size.height)], png_px: [shot.widthCss * 2, Math.round(size.height * 2)], figure_pt: shot.widthPt, height_pt: Math.round(ptOf(size.height, shot.widthCss, shot.widthPt)), smallest_text_pt: smallest, ...(Object.keys(at).length ? { callouts: at } : {}) }
      console.log(`${shot.name}: ${shot.widthCss}×${Math.round(size.height)} css px, smallest text ${smallest} pt`)
      for (const x of small) problems.push(`${shot.name}: "${x.text}" is ${x.pt} pt, below ${shot.minPt} pt`)
    }
    const shotNamed = (name: PaperShot['name']) => PAPER_SHOTS.find((x) => x.name === name)!

    // Both figures follow the question of the paper and of the video, which is the default selection of the demo
    // (demo_defaults): the credit cards on BIRD › financial. Outside Presentation every screen opens at the end of its replay.
    const nlqOf = (id: string | undefined) => (data.question_index ?? []).find((r: { id: string }) => r.id === id)?.nlq as string | undefined
    const expectQuestion = async (screen: 'generate' | 'modes') => {
      const nlq = nlqOf(data.demo_defaults?.[screen])
      if (!nlq) throw new Error(`demo_defaults.${screen} is not a question of question_index`)
      if (!(await page.locator('main').innerText()).includes(nlq.slice(0, 60))) problems.push(`${screen}: the default question is not on screen`)
    }

    // Fig. stage 6: the line of the stages (numbers and results; the names are hidden by FIGURE_CSS, they do not fit
    // one column) and the votes of stage 6 on the first interpretation
    await settle(page, '?paper=1#/generate')
    await expectQuestion('generate')
    await page.getByRole('button', { name: /^Stage 6:/ }).click()
    await page.waitForTimeout(300)
    await page.evaluate(`(() => {
      const d = document.querySelector('[data-shot="stage-detail"]')
      // the counts of the whole run and the second interpretation: the figure shows one interpretation
      for (const p of d.querySelectorAll(':scope > p')) if (/^In this run/.test(p.textContent)) p.remove()
      for (const c of d.querySelectorAll(':scope > div')) if (/^Interpretation 2/i.test(c.textContent.trim())) c.remove()
      // what the caption says (the rule of the stage) and the row counts, so that the text can be larger in one column
      for (const s of d.querySelectorAll('span')) if (/^Each council model writes SQL/.test(s.textContent)) s.remove()
      for (const s of d.querySelectorAll('li span')) if (/^runs on the database:/.test(s.textContent)) s.parentElement.remove()
    })()`)
    await capture(shotNamed('stage6-information-sufficiency'), ['stage-line', 'stage-detail'])

    // Fig. four modes: the question bar and the four columns of Nemotron, first interpretation, at the end
    await settle(page, '?paper=1#/modes')
    await expectQuestion('modes')
    // the figure keeps "This SQL answers the other interpretation." and drops the generic line before it;
    // the name of the system, repeated in every turn, is hidden by FIGURE_CSS (it is in the caption)
    await page.evaluate(`(() => {
      for (const p of document.querySelectorAll('[data-shot="modes-columns"] [role=status] p')) if (/^The SQL runs, but/.test(p.textContent)) p.remove()
    })()`)
    if (!(await page.getByRole('radio', { name: 'Interpretation 1' }).isChecked())) problems.push('modes: Interpretation 1 is not selected')
    await capture(shotNamed('four-modes-interpretation1'), ['modes-question', 'modes-columns'], {
      '1': 'section[aria-label="Ground Truth"] >> text=Clarification',
      '2': 'section[aria-label="Ground Truth"] >> text=Relevant',
      '3': 'section[aria-label="Ground Truth"] [role="status"]',
      '4': 'section[aria-label="Predicted"] >> text=/The system classified it as/',
      '5': 'section[aria-label="Predicted"] >> text=This SQL answers the other interpretation.',
    })

    await browser.close()
  })
  // the entries of the figures of the first GUI stay, for main.tex
  const sizesFile = path.join(PAPER, 'sizes.json')
  const before = fs.existsSync(sizesFile) ? JSON.parse(fs.readFileSync(sizesFile, 'utf8')) : {}
  fs.writeFileSync(sizesFile, JSON.stringify({ ...before, ...report }, null, 2) + '\n')
  console.log(`\nSaved ${PAPER_SHOTS.length} figures in ${PAPER}`)
  if (problems.length) {
    console.error('\nProblems:\n' + problems.map((p) => '  - ' + p).join('\n'))
    process.exitCode = 1
  }
}

/* ---------- npm run shots ---------- */

async function main() {
  fs.mkdirSync(OUT, { recursive: true })
  for (const e of entriesToClear(fs.readdirSync(OUT))) fs.rmSync(path.join(OUT, e), { recursive: true, force: true })
  fs.mkdirSync(CROPS, { recursive: true })

  const saved: string[] = []
  const problems: string[] = []
  await withServer(async () => {
    // Playwright's bundled Chromium if installed (npx playwright install chromium), else the local Google Chrome
    const browser = await launch()
    const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 }, deviceScaleFactor: 2, reducedMotion: 'reduce' })
    const page = await ctx.newPage()
    page.on('pageerror', (e) => problems.push(`page error: ${e.message}`))

    const open = async (q: string) => {
      // goto on the same URL with a hash would not reload the page
      await page.goto('about:blank')
      await page.goto(BASE + q)
      await page.waitForLoadState('networkidle')
      await page.evaluate(() => document.fonts.ready)
      await page.waitForTimeout(400)
    }
    const shot = async (name: string, full = false) => {
      const file = path.join(OUT, `${name}.png`)
      await page.screenshot({ path: file, fullPage: full })
      saved.push(file)
    }
    const crop = async (sel: string, name: string) => {
      const el = page.locator(`[data-shot="${sel}"]`).first()
      if (!(await el.count())) return problems.push(`crop ${name}: [data-shot=${sel}] not found`)
      const file = path.join(CROPS, `${name}.png`)
      await el.screenshot({ path: file })
      saved.push(file)
    }

    // Overview
    await open('?speed=instant#/')
    await shot('01-overview')
    await shot('01-overview-full', true)
    await crop('protocol', 'protocol-diagram')
    await crop('taxonomy', 'taxonomy-map')
    await crop('schema', 'schema-panel')

    // 1 · Generate & Validate: end of replay, then mid-replay (thinking) in presentation mode
    await open('?speed=instant#/generate')
    await shot('02-generate-validate')
    await shot('02-generate-validate-full', true)
    await crop('funnel', 'validation-funnel')
    await crop('nlq-object', 'nlq-object')
    const rejected = page.getByRole('button', { name: /rejected at stage/i }).first()
    if (await rejected.count()) {
      await rejected.click()
      await page.waitForTimeout(300)
      await shot('02-generate-validate-rejected-full', true)
      await crop('funnel', 'validation-funnel-rejected')
    }
    await open('?present=1#/generate')
    const genSteps = (data.scenario1_generation_traces[0]?.generation?.length ?? 0) as number
    for (let i = 0; i < genSteps + 5; i++) await page.keyboard.press('ArrowRight')
    await page.waitForTimeout(300)
    await shot('02-generate-validate-replaying-present')

    // 2 · Live: visitor plays the agent and asks for the SQL → Irrelevant
    const liveEx = data.examples.find((e: { id: string }) => e.id === data.scenario3_mode_comparisons[0]?.example_id) ?? data.examples[0]
    await open('#/live')
    await page.getByRole('button', { name: liveEx.nlq.slice(0, 40) }).first().click()
    await page.getByRole('button', { name: 'Ask for the SQL' }).click()
    await page.getByRole('button', { name: 'Send' }).click()
    await page.waitForTimeout(1500)
    await shot('03-live-agent-waiting')
    await page.locator('[data-shot="live-agent"] [data-bubble="user"]').first().waitFor({ timeout: 40_000 })
    await page.waitForTimeout(400)
    await shot('03-live-agent-irrelevant')
    await crop('live-agent', 'live-you-are-the-agent')

    await open('#/live')
    await page.getByRole('tab', { name: 'Ask the agent' }).click()
    await page.locator('[data-shot="live-ask"]').waitFor()
    await page.getByRole('main').getByRole('listitem').getByRole('button').first().click()
    await page.getByRole('button', { name: 'Ask', exact: true }).click()
    await page.locator('[data-shot="live-ask"] [data-bubble="agent"]').first().waitFor({ timeout: 40_000 })
    await page.waitForTimeout(400)
    await shot('03-live-ask-the-agent')

    // the question with recorded branches: the choice, then the distributive reading
    const branchNlq = data.examples.find((e: { id: string }) => e.id === data.scenario2_branches?.example_id)?.nlq
    if (branchNlq) {
      await open('#/live')
      await page.getByRole('tab', { name: 'Ask the agent' }).click()
      await page.getByLabel('Your question').fill(branchNlq)
      await page.getByRole('button', { name: 'Ask', exact: true }).click()
      const distributive = page.getByRole('button', { name: 'Each segment separately' })
      await distributive.waitFor({ timeout: 40_000 })
      await page.waitForTimeout(400)
      await shot('03-live-ask-branch-choice')
      await distributive.click()
      await page.getByRole('button', { name: 'New question' }).waitFor({ timeout: 40_000 })
      await page.waitForTimeout(400)
      await shot('03-live-ask-branch-distributive', true)
    }

    await open('?dev=1#/live')
    await page.getByLabel('Live errors').selectOption('always')
    await page.getByRole('button', { name: liveEx.nlq.slice(0, 40) }).first().click()
    await page.getByLabel('Your turn').fill('Which customers do you mean?')
    await page.getByRole('button', { name: 'Send' }).click()
    await page.getByRole('button', { name: 'Switch to replay' }).waitFor({ timeout: 15_000 })
    await shot('03-live-error-switch-to-replay')

    // 3 · Four modes
    await open('?speed=instant#/modes')
    await shot('04-four-modes')
    await shot('04-four-modes-full', true)
    await crop('modes-columns', 'four-mode-columns')
    await crop('metrics', 'metrics-panel')

    // 4 · What-if (only with the flag)
    await open('?whatif=1#/whatif')
    await shot('05-whatif-base')
    const variants = page.getByRole('radiogroup', { name: 'Variant' }).getByRole('radio')
    if ((await variants.count()) > 1) await variants.nth(1).click()
    await page.waitForTimeout(300)
    await shot('05-whatif-variant')
    await crop('whatif-diff', 'whatif-diff')
    await crop('whatif-result', 'whatif-result')

    // Schema sheet, presentation, dark, dev, data error
    await open('?speed=instant#/generate')
    await page.getByRole('button', { name: 'Schema D and K' }).click()
    await page.waitForTimeout(300)
    await shot('06-schema-sheet')
    await open('?present=1&speed=instant#/')
    await shot('07-present-overview')
    await open('?present=1&speed=instant#/modes')
    await shot('07-present-four-modes')
    await open('?theme=dark&speed=instant#/generate')
    await shot('08-dark-generate-validate')
    await open('?dev=1&speed=instant#/generate')
    await shot('09-dev-generate-validate')
    await open('?dev=1&speed=instant#/modes')
    await shot('09-dev-four-modes')
    await open('?dev=1&data=fixtures/broken.json')
    await shot('10-data-error')

    // What-if must not exist anywhere without flags
    await open('#/whatif')
    const hash = await page.evaluate(() => location.hash)
    const navHasWhatif = await page.getByRole('navigation').getByText('What-if').count()
    if (hash !== '#/' || navHasWhatif) problems.push(`What-if visible without flags (hash=${hash}, nav=${navHasWhatif})`)

    await browser.close()
  })
  console.log(`\nSaved ${saved.length} screenshots in ${OUT}`)
  for (const f of saved) console.log('  ' + path.relative(ROOT, f))
  if (problems.length) {
    console.error('\nProblems:\n' + problems.map((p) => '  - ' + p).join('\n'))
    process.exitCode = 1
  }
}

(process.argv.includes('--paper') ? paperMain() : main()).catch((e) => {
  console.error(e)
  process.exit(1)
})
