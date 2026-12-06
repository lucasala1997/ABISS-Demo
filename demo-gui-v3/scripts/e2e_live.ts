/*
 * npm run e2e:live — the live flow of demo v3 end to end, headless, without GPUs.
 *
 * Builds the GUI into a temp folder, copies ./data to a temp folder, and starts an isolated gateway on 127.0.0.1:8766
 * (--operator, --pod local:<temp pod home>, its own --state-dir and --data-dir): the real gateway on 8765, its state and
 * ./data are never touched (dist/ is not rebuilt either: the gateway on 8765 serves it). A visitor, in operator mode:
 *   1. opens the Overview, uploads toy_db/exports/bikeshare_toy_csv.zip as bikeshare_toy, checks the schema (5 tables,
 *      inferred keys), the keys checked (one that does not hold refused, one that holds applied), the count line, and
 *      the full-taxonomy button there and back (39 candidates, then the 9 of the mini run again);
 *   2. replaces run.sh with gateway/scripts/replay_run.sh (the replay pod: it replays the fixture run_bikeshare);
 *   3. sees the database under Uploaded in the menu (disabled, spinner), the chip, the panel's stepper advancing;
 *   4. gets the toast "bikeshare_toy is ready · Open", opens Generate & Validate on it, checks Results against dbStats of
 *      the imported JSON, downloads the benchmark and checks the zip;
 *   5. uploads bikeshare_fail with a run.sh that exits 1: red state, one-line message, Retry and Remove; removes it (Remove
 *      asks for a confirmation first);
 *   6. uploads a .zip of two databases (bikeshare_toy's SQLite file alone, healthtech_toy BIRD-shaped) as the
 *      collection "Toys_DBs" (shown with its case, id toys_dbs): the schema per database, one job replaying
 *      run_resident_multidb (one ABISS call on both), the menu "Toys_DBs › bikeshare_toy", the toast "Toys_DBs: 2
 *      databases ready", both databases selectable under it, the Results of the collection (its table,
 *      its tiles) and the download of the whole collection in ABISS's layout, and of one of its databases.
 * The gateway prints its operator token at start (I5): the page asks for it in a prompt, which the E2E answers from the
 * gateway's log.
 * Then the built app without a gateway (a static server on 8767): no page error, and the failed polls back off.
 * Screenshots in shots/e2e/ (1440×900, the dialog also at 390×844). Exits 1 on the first failed check.
 */
import { execFileSync, spawn, type ChildProcess } from 'node:child_process'
import fs from 'node:fs'
import http from 'node:http'
import net from 'node:net'
import os from 'node:os'
import path from 'node:path'
import { chromium, type BrowserContext, type Page } from 'playwright'
import { dbStats } from '../src/data/dbStats'
import type { QuestionIndexRow } from '../src/data/schema'

const ROOT = path.resolve(import.meta.dirname, '..')
const REPO = path.resolve(ROOT, '..')
const GATEWAY = path.join(REPO, 'gateway')
const FIXTURE = path.join(GATEWAY, 'tests', 'fixtures', 'run_bikeshare')
const FIXTURE_MULTI = path.join(GATEWAY, 'tests', 'fixtures', 'run_resident_multidb')
const HEALTH_DIR = path.join(REPO, 'toy_db', 'healthtech_toy')
/** the collection's name as typed in the dialog (shown with its case) and its id (lowercase: paths, data, downloads) */
const COLLECTION_LABEL = 'Toys_DBs'
const COLLECTION = COLLECTION_LABEL.toLowerCase()
const MEMBERS = ['bikeshare_toy', 'healthtech_toy']
const REPLAY = path.join(GATEWAY, 'scripts', 'replay_run.sh')
const CSV_ZIP = path.join(REPO, 'toy_db', 'exports', 'bikeshare_toy_csv.zip')
const TOY_SQLITE = path.join(REPO, 'toy_db', 'bikeshare_toy', 'bikeshare_toy.sqlite')
const SHOTS = path.join(ROOT, 'shots', 'e2e')
const PORT = 8766
const STATIC_PORT = 8767
const REAL_PORT = 8765
const BASE = `http://127.0.0.1:${PORT}/`
const DB = 'bikeshare_toy'
const FAIL_DB = 'bikeshare_fail'
const STEP_S = 4
const READY_TIMEOUT_MS = 240_000
const NO_GATEWAY_WATCH_MS = 30_000
const SYSTEM_CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
const DESKTOP = { width: 1440, height: 900 }
const PHONE = { width: 390, height: 844 }

const FAIL_SCRIPT = `#!/bin/bash
# E2E failure path: the run fails at once, with the protocol of jobs.run_script
set -euo pipefail
JOB="$(cd "$(dirname "\${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$JOB/run/logs"
trap 'printf "{\\"phase\\": \\"failed\\", \\"exit_code\\": %s}\\n" "$?" > "$JOB/status.json"' EXIT
printf '{"phase": "started", "exit_code": null}\\n' > "$JOB/status.json"
echo "RuntimeError: the E2E run fails on purpose" >> "$JOB/run/logs/generation.log"
exit 1
`

/* ---------- reporting ---------- */

const log: string[] = []
const say = (line: string) => {
  log.push(line)
  console.log(line)
}
class CheckFailed extends Error {}
function check(ok: unknown, what: string): asserts ok {
  if (!ok) throw new CheckFailed(what)
  say(`  ok  ${what}`)
}
const shots: string[] = []
async function shot(page: Page, name: string) {
  const file = path.join(SHOTS, `${name}.png`)
  await page.waitForTimeout(250)
  await page.screenshot({ path: file })
  shots.push(path.relative(ROOT, file))
}

/* ---------- processes ---------- */

const portFree = (port: number) =>
  new Promise<boolean>((res) => {
    const s = net.createServer().once('error', () => res(false))
    s.listen(port, '127.0.0.1', () => s.close(() => res(true)))
  })

async function waitFor(url: string, ms: number) {
  const t0 = Date.now()
  while (Date.now() - t0 < ms) {
    try {
      if ((await fetch(url)).ok) return
    } catch {
      // not up yet
    }
    await new Promise((r) => setTimeout(r, 250))
  }
  throw new Error(`${url} did not answer in ${ms} ms`)
}

function killGroup(p: ChildProcess | null) {
  if (!p?.pid) return
  try {
    process.kill(-p.pid, 'SIGTERM')
  } catch {
    // gone already
  }
}

/** The built app as a plain static server: no /api (404), as when the GUI is served without a gateway. */
function staticServer(dir: string): http.Server {
  const types: Record<string, string> = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.woff2': 'font/woff2', '.svg': 'image/svg+xml', '.png': 'image/png' }
  return http.createServer((req, res) => {
    const url = decodeURIComponent((req.url ?? '/').split('?')[0])
    const file = path.join(dir, url.endsWith('/') ? `${url}index.html` : url)
    if (!file.startsWith(dir) || !fs.existsSync(file) || !fs.statSync(file).isFile()) {
      res.writeHead(404, { 'Content-Type': 'text/plain' }).end('not found')
      return
    }
    res.writeHead(200, { 'Content-Type': types[path.extname(file)] ?? 'application/octet-stream' })
    fs.createReadStream(file).pipe(res)
  })
}

/* ---------- data ---------- */

interface DemoJson {
  databases: { id: string; dataset?: string }[]
  question_index?: QuestionIndexRow[]
  collections?: { id: string; n_databases?: number; status?: string }[]
  validation_stages: { id: number; name: string; pre_check?: boolean }[]
  taxonomy: { categories: { type: 'answerable' | 'ambiguous' | 'unanswerable'; subcategories: { id: string }[] }[] }
}

/** Uploaded databases (and uploaded collections) in the copy of the data would clash with this run's names: they go, as
 * the gateway's removal does. */
function dropUploaded(dataDir: string): string[] {
  const file = path.join(dataDir, 'abiss_demo_data.json')
  const demo = JSON.parse(fs.readFileSync(file, 'utf8')) as DemoJson
  const collections = (demo.collections ?? []).filter((c) => c.status === 'upload' && c.id !== 'Uploaded').map((c) => c.id)
  const gone = demo.databases.filter((d) => d.dataset === 'Uploaded' || collections.includes(d.dataset ?? '')).map((d) => d.id)
  if (gone.length === 0 && collections.length === 0) return []
  demo.databases = demo.databases.filter((d) => !gone.includes(d.id))
  demo.question_index = (demo.question_index ?? []).filter((r) => !gone.includes(r.db_id) && !collections.includes(r.collection))
  demo.collections = (demo.collections ?? []).filter((c) => !collections.includes(c.id))
  for (const c of demo.collections) if (c.id === 'Uploaded') c.n_databases = 0
  for (const id of gone) fs.rmSync(path.join(dataDir, 'questions', 'Uploaded', id), { recursive: true, force: true })
  for (const c of collections) fs.rmSync(path.join(dataDir, 'questions', c), { recursive: true, force: true })
  fs.writeFileSync(file, JSON.stringify(demo))
  return [...gone, ...collections]
}

/** A visitor's .zip of two databases: bikeshare_toy's SQLite file alone, healthtech_toy as BIRD lays it out. A .zip
 * that holds a SQLite file is read for its SQLite files only, so both are SQLite here. */
function collectionZip(tmp: string): string {
  const dir = path.join(tmp, 'collection')
  fs.mkdirSync(path.join(dir, 'bikeshare_toy'), { recursive: true })
  fs.copyFileSync(TOY_SQLITE, path.join(dir, 'bikeshare_toy', 'bikeshare_toy.sqlite'))
  fs.cpSync(HEALTH_DIR, path.join(dir, 'healthtech_toy'), { recursive: true })
  const zip = path.join(tmp, `${COLLECTION}.zip`)
  execFileSync('zip', ['-q', '-r', zip, 'bikeshare_toy', 'healthtech_toy'], { cwd: dir })
  return zip
}

/** Files under a folder with their size and mtime, to show that the E2E left the real ones alone. */
function listing(dir: string): Map<string, string> {
  const out = new Map<string, string>()
  const walk = (d: string) => {
    if (!fs.existsSync(d)) return
    for (const e of fs.readdirSync(d, { withFileTypes: true })) {
      const p = path.join(d, e.name)
      if (e.isDirectory()) walk(p)
      else {
        const st = fs.statSync(p)
        out.set(path.relative(dir, p), `${st.size}:${st.mtimeMs}`)
      }
    }
  }
  walk(dir)
  return out
}
const changed = (a: Map<string, string>, b: Map<string, string>) => [...new Set([...a.keys(), ...b.keys()])].filter((k) => a.get(k) !== b.get(k))

/** The replay script as the operator edits it: FIXTURE, STEP_S and FAIL set in the script itself. */
function replayScript(fixture = FIXTURE): string {
  let text = fs.readFileSync(REPLAY, 'utf8')
  for (const [key, value] of [
    ['FIXTURE', fixture],
    ['STEP_S', String(STEP_S)],
    ['FAIL', ''],
  ]) {
    const re = new RegExp(`^${key}=.*$`, 'm')
    if (!re.test(text)) throw new Error(`${REPLAY} has no ${key}= line`)
    text = text.replace(re, `${key}='${value}'`)
  }
  return text
}

/* ---------- the browser ---------- */

async function launch(profile: string): Promise<BrowserContext> {
  const bundled = chromium.executablePath()
  const executablePath = fs.existsSync(bundled) ? undefined : SYSTEM_CHROME
  say(`browser: ${executablePath ?? bundled} (headless, profile ${profile})`)
  return chromium.launchPersistentContext(profile, { headless: true, executablePath, viewport: DESKTOP, acceptDownloads: true })
}

interface Watch {
  errors: string[]
  pageErrors: string[]
  jobsRequests: number
}
function watch(page: Page): Watch {
  const w: Watch = { errors: [], pageErrors: [], jobsRequests: 0 }
  page.on('console', (m) => m.type() === 'error' && w.errors.push(m.text()))
  page.on('pageerror', (e) => w.pageErrors.push(String(e)))
  page.on('request', (r) => r.url().endsWith('/api/jobs') && r.method() === 'GET' && w.jobsRequests++)
  return w
}

const dialog = (page: Page) => page.getByRole('dialog', { name: 'Bring your database' })
const panelCard = (page: Page, db: string, kind = 'Database') => page.locator(`section[aria-label="${kind} ${db}"]`)

async function uploadAndRead(page: Page, file: string, name: string) {
  const d = dialog(page)
  await d.waitFor()
  await d.locator('input[type=file]').setInputFiles(file)
  const field = d.getByLabel('Database name')
  await field.fill(name)
  await d.getByRole('button', { name: 'Read the file' }).click()
  await d.getByRole('region', { name: 'Schema read from the file' }).waitFor({ timeout: 30_000 })
}

async function replaceScript(page: Page, script: string) {
  const d = dialog(page)
  await d.getByRole('button', { name: 'Advanced' }).click()
  const area = d.getByRole('textbox', { name: 'run.sh' })
  await area.waitFor()
  // the textarea is disabled until the generated script has arrived
  await page.waitForFunction(() => {
    const t = document.querySelector<HTMLTextAreaElement>('textarea[aria-label="run.sh"]')
    return !!t && !t.disabled && t.value.length > 0
  })
  check((await area.inputValue()).includes('do_question_generation.py'), 'the editor starts from the generated run.sh')
  await area.fill(script)
  await d.getByText('edited run.sh', { exact: true }).waitFor()
  check(true, 'the "edited run.sh" marker shows next to Start')
}

async function openDbMenu(page: Page) {
  await page.getByRole('combobox', { name: 'db' }).click()
  await page.getByRole('listbox').waitFor()
}

/** The steps of the panel card, as "label:state" */
const stepStates = (page: Page, db: string) =>
  panelCard(page, db)
    .locator('ol > li')
    .evaluateAll((lis) => lis.map((li) => li.textContent?.replace(/\s+/g, ' ').trim() ?? ''))

async function tileValue(page: Page, label: string): Promise<string> {
  return page.evaluate((l) => {
    const el = Array.from(document.querySelectorAll('div')).find((d) => d.textContent === l && d.children.length === 0)
    return el?.parentElement?.querySelector('.font-mono')?.textContent ?? ''
  }, label)
}

/* ---------- the run ---------- */

async function main() {
  const t0 = Date.now()
  fs.mkdirSync(SHOTS, { recursive: true })
  for (const f of fs.readdirSync(SHOTS)) if (f.endsWith('.png')) fs.rmSync(path.join(SHOTS, f))
  for (const p of [PORT, STATIC_PORT]) if (!(await portFree(p))) throw new Error(`port ${p} is taken: stop what listens there first`)
  const realBefore = { data: listing(path.join(ROOT, 'data')), state: listing(path.join(GATEWAY, 'state')) }
  const realUp = !(await portFree(REAL_PORT))
  say(`real gateway on ${REAL_PORT}: ${realUp ? 'listening (left alone)' : 'not running'}`)

  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'abiss-e2e-'))
  const dist = path.join(tmp, 'dist')
  const dataDir = path.join(tmp, 'data')
  say(`temp folder ${tmp}`)
  say('building the GUI (tsc -b, vite build into the temp folder)…')
  execFileSync('npx', ['tsc', '-b'], { cwd: ROOT, stdio: 'inherit' })
  execFileSync('npx', ['vite', 'build', '--outDir', dist, '--emptyOutDir', '--logLevel', 'warn'], { cwd: ROOT, stdio: 'inherit' })
  fs.cpSync(path.join(ROOT, 'data'), dataDir, { recursive: true })
  const dropped = dropUploaded(dataDir)
  say(`data copied${dropped.length ? `; uploaded databases dropped from the copy: ${dropped.join(', ')}` : ''}`)
  const failDb = path.join(tmp, `${FAIL_DB}.sqlite`)
  fs.copyFileSync(TOY_SQLITE, failDb)

  let gateway: ChildProcess | null = null
  let server: http.Server | null = null
  let context: BrowserContext | null = null
  try {
    const gwLog = fs.openSync(path.join(tmp, 'gateway.log'), 'a')
    gateway = spawn(
      'uv',
      // --no-benchmark: the replay pod has no do_interaction.py; the benchmark phase of v4 is covered by the gateway's
      // tests (tests/test_benchmark_phase.py) and by the pod run of 2 Dec (notes/runs/20261202-sleep1-datahealth)
      ['run', 'python', '-m', 'abiss_gateway', '--port', String(PORT), '--operator', '--no-benchmark', '--pod', `local:${path.join(tmp, 'pod')}`, '--data-dir', dataDir, '--state-dir', path.join(tmp, 'state'), '--gui-dist', dist, '--gui-dir', ROOT],
      { cwd: GATEWAY, detached: true, stdio: ['ignore', gwLog, gwLog] },
    )
    await waitFor(`${BASE}api/health`, 60_000)
    say(`gateway on ${PORT} (log ${path.join(tmp, 'gateway.log')})`)
    const token = /Operator token[^:]*: (\S+)/.exec(fs.readFileSync(path.join(tmp, 'gateway.log'), 'utf8'))?.[1]
    check(!!token, 'the gateway printed its operator token at start')

    context = await launch(path.join(tmp, 'chrome-profile'))
    const page = context.pages()[0] ?? (await context.newPage())
    const w = watch(page)
    let prompts = 0
    page.on('dialog', (dlg) => {
      if (dlg.type() === 'prompt' && dlg.message().startsWith('Operator token')) {
        prompts++
        void dlg.accept(token)
      } else void dlg.dismiss()
    })

    say('1. Overview, upload dialog')
    await page.goto(`${BASE}?operator=1`)
    await page.getByRole('button', { name: 'Upload a database' }).waitFor()
    await shot(page, '01-overview')
    await page.getByRole('button', { name: 'Upload a database' }).click()
    await uploadAndRead(page, CSV_ZIP, DB)
    const d = dialog(page)
    const schema = d.getByRole('region', { name: 'Schema read from the file' })
    const tables = await schema.locator('ul > li').count()
    check(tables === 5, `the schema lists 5 tables (${tables})`)
    const inferred = await schema.getByText(', inferred from column names').count()
    check(inferred > 0, `keys inferred from the column names are marked (${inferred} badges)`)
    // the keys: the visitor checks them; one that does not hold is refused with its reason, one that holds is applied
    await d.getByRole('button', { name: 'Check the keys' }).click()
    const keys = d.getByRole('group', { name: /^Keys of / })
    await keys.waitFor()
    await keys.getByLabel('Primary key of trips').selectOption('bike_id')
    const before = w.errors.length
    await keys.getByRole('button', { name: 'Apply the keys' }).click()
    await keys.getByRole('alert').waitFor({ timeout: 10_000 })
    // the refusal is a 400 of api/keys, which the browser logs: expected here, so it does not count as a console error
    const refusal = w.errors.slice(before).filter((e) => /status of 400/.test(e))
    check(refusal.length === 1, `the refusal is the one expected 400 of api/keys (${refusal.length})`)
    w.errors.splice(before, w.errors.length - before, ...w.errors.slice(before).filter((e) => !/status of 400/.test(e)))
    check(/cannot be the primary key/.test((await keys.getByRole('alert').textContent()) ?? ''), 'a primary key that does not hold (bike_id of trips) is refused, with the reason')
    await keys.getByLabel('Primary key of trips').selectOption('trip_id')
    await keys.getByLabel('trips.end_station_id references').selectOption('')
    await keys.getByRole('button', { name: 'Apply the keys' }).click()
    await keys.waitFor({ state: 'detached', timeout: 10_000 })
    const tripsRow = schema.locator('ul > li').filter({ hasText: /^trips/ })
    const tripsInferred = await tripsRow.getByText(', inferred from column names').count()
    const tripsKeys = await tripsRow.locator('span.font-mono.whitespace-nowrap, span.inline-flex').count()
    check(tripsInferred === 0 && !(await tripsRow.textContent())?.includes('end_station_id →'), `the keys of trips are the visitor's now (none inferred, end_station_id no longer a reference; ${tripsKeys} badges)`)
    const countText = (await d.locator('p[aria-live="polite"]').first().textContent({ timeout: 10_000 })) ?? ''
    await page.waitForFunction(() => /candidates/.test(document.querySelector('[role=dialog] p[aria-live="polite"]')?.textContent ?? ''))
    const countLine = (await d.locator('p[aria-live="polite"]').first().textContent()) ?? countText
    check(countLine.includes('≈ 9 candidates (12 questions: ambiguous ones have two readings)'), `the count line predicts the tile: "${countLine.trim()}"`)
    const blocks = await d.locator('[role="group"][aria-label$=" subcategories"]').count()
    check(blocks === 3, `the subcategories sit in one block per category (${blocks})`)
    const full = d.getByRole('button', { name: /Full taxonomy · ABISS default/ })
    check((await full.getAttribute('aria-pressed')) === 'false', 'the full-taxonomy button is not active on the three of the mini run')
    const countIs = (re: RegExp) => page.waitForFunction((src) => new RegExp(src).test(document.querySelector('[role=dialog] p[aria-live="polite"]')?.textContent ?? ''), re.source, { timeout: 10_000 })
    await full.click()
    await countIs(/≈ 39 candidates \(60 questions/)
    check((await full.getAttribute('aria-pressed')) === 'true', 'Full taxonomy selects all 13 subcategories: ≈ 39 candidates (60 questions) with the three models, button active')
    await full.click()
    await countIs(/≈ 9 candidates \(12 questions/)
    check((await full.getAttribute('aria-pressed')) === 'false', 'a second click gives back the three: ≈ 9 candidates again')
    await shot(page, '02-dialog-schema')
    await page.setViewportSize(PHONE)
    await shot(page, '03-dialog-phone-390')
    await page.setViewportSize(DESKTOP)

    say('2. operator script: the replay pod')
    check(prompts === 1, 'the page asked for the operator token once')
    await replaceScript(page, replayScript())
    await shot(page, '04-dialog-advanced-edited')
    await d.getByRole('button', { name: 'Start generation' }).scrollIntoViewIfNeeded()
    await shot(page, '05-dialog-start-edited-marker')
    await d.getByRole('button', { name: 'Start generation' }).click()
    await d.waitFor({ state: 'detached' })
    check(true, 'Start closes the dialog')

    say('3. while it runs: the menu, the chip, the panel')
    await page.goto(`${BASE}?operator=1#/generate`)
    const chip = page.getByRole('button', { name: /1 database processing/ })
    await chip.waitFor({ timeout: 15_000 })
    check(true, 'the chip says "1 database processing"')
    await openDbMenu(page)
    const option = page.getByRole('option', { name: new RegExp(`^${DB}`) })
    await option.waitFor()
    check((await option.getAttribute('aria-disabled')) === 'true', 'the database is under Uploaded in the menu, disabled')
    check((await option.locator('.job-spinner').count()) === 1, 'with a spinner')
    check(await page.getByRole('listbox').getByText('Uploaded', { exact: true }).isVisible(), 'under the heading Uploaded')
    await option.scrollIntoViewIfNeeded()
    await shot(page, '06-menu-processing')
    await page.keyboard.press('Escape')
    await chip.click()
    await panelCard(page, DB).waitFor()
    await shot(page, '07-panel-started')
    const seen: string[] = []
    let validationShot = false
    const toast = page.getByRole('status').filter({ hasText: `${DB} is ready` })
    const deadline = Date.now() + READY_TIMEOUT_MS
    while (Date.now() < deadline && !(await toast.isVisible())) {
      if (await panelCard(page, DB).isVisible()) {
        const s = (await stepStates(page, DB)).join(' | ')
        if (s && seen.at(-1) !== s) {
          seen.push(s)
          say(`     panel: ${s}`)
        }
        if (!validationShot && /Validation stage \d+\/10\s*\(active\)/.test(s)) {
          validationShot = true
          await shot(page, '08-panel-validation')
        }
      }
      await page.waitForTimeout(1000)
    }
    check(seen.length >= 3, `the stepper advanced (${seen.length} distinct states)`)
    check(validationShot, 'the stepper showed "Validation stage n/10"')

    say('4. ready: toast, Generate & Validate, Results, download')
    await toast.waitFor({ timeout: 5000 })
    check(true, `toast "${DB} is ready · Open" after ${Math.round((Date.now() - t0) / 1000)} s`)
    await shot(page, '09-toast-ready')
    const toastBox = await toast.locator('> div').first().boundingBox()
    const barBox = await page.locator('[data-bottom-bar]').first().boundingBox()
    check(toastBox && barBox && toastBox.y + toastBox.height <= barBox.y, `the toast does not cover the replay bar (toast ends at ${toastBox ? Math.round(toastBox.y + toastBox.height) : '?'} px, bar starts at ${barBox ? Math.round(barBox.y) : '?'} px)`)
    await toast.getByRole('button', { name: 'Open' }).click()
    await page.waitForURL(/#\/generate/)
    const dbToken = page.getByRole('combobox', { name: 'db' })
    check(((await dbToken.textContent()) ?? '').includes(DB), 'Open goes to Generate & Validate on the database')
    const demo = JSON.parse(fs.readFileSync(path.join(dataDir, 'abiss_demo_data.json'), 'utf8')) as DemoJson
    const rows = (demo.question_index ?? []).filter((r) => r.collection === 'Uploaded' && r.db_id === DB)
    await page.getByText('Candidates', { exact: true }).first().waitFor({ timeout: 15_000 })
    const shownCards = await page.evaluate((nlqs) => nlqs.filter((t) => document.body.innerText.includes(t)).length, rows.map((r) => r.nlq))
    check(shownCards > 0, `Generate & Validate shows cards of ${DB} (${shownCards} on screen)`)
    await shot(page, '10-generate-validate')

    await page.goto(`${BASE}?operator=1#/results`)
    await page.getByText('Candidates written', { exact: true }).waitFor()
    const ctx = { stages: demo.validation_stages, subcategories: demo.taxonomy.categories.flatMap((c) => c.subcategories.map((s) => ({ id: s.id, type: c.type }))) }
    const want = dbStats((demo.question_index ?? []).filter((r) => r.collection === 'Uploaded'), DB, ctx)
    say(`     dbStats of the imported JSON: ${want.candidates} candidates, ${want.kept} kept`)
    check((await tileValue(page, 'Candidates written')) === want.candidates.toLocaleString('en-US'), `tile "Candidates written" = ${want.candidates}`)
    check((await tileValue(page, 'Entered the benchmark')) === want.kept.toLocaleString('en-US'), `tile "Entered the benchmark" = ${want.kept}`)
    await shot(page, '11-results')
    const link = page.getByRole('link', { name: 'Download the benchmark' })
    check((await link.getAttribute('href')) === `api/export/${DB}.zip`, 'the Download button points at api/export/<db>.zip')
    const [download] = await Promise.all([page.waitForEvent('download'), link.click()])
    const zipFile = path.join(tmp, `${DB}_abiss_benchmark.zip`)
    await download.saveAs(zipFile)
    check(download.suggestedFilename() === `${DB}_abiss_benchmark.zip`, `the download is ${download.suggestedFilename()}`)
    const names = execFileSync('unzip', ['-Z1', zipFile], { encoding: 'utf8' }).split('\n').filter(Boolean)
    for (const want of ['README.md', 'questions.json', 'questions.csv', 'validation.csv'])
      check(names.includes(want), `the zip has ${want}`)
    check(names.includes(`database/${DB}/${DB}.sqlite`), 'the zip has database/<db>/<db>.sqlite')
    check(names.some((n) => n.startsWith('abiss_native/')), `the zip has abiss_native/ (${names.filter((n) => n.startsWith('abiss_native/')).length} files)`)

    say('5. failure path')
    await page.goto(`${BASE}?operator=1#/`)
    await page.getByRole('button', { name: 'Upload a database' }).click()
    await uploadAndRead(page, failDb, FAIL_DB)
    await replaceScript(page, FAIL_SCRIPT)
    await dialog(page).getByRole('button', { name: 'Start generation' }).click()
    await dialog(page).waitFor({ state: 'detached' })
    await page.getByRole('button', { name: /processing|failed/ }).first().click()
    const failCard = panelCard(page, FAIL_DB)
    await failCard.locator('p.text-fail').waitFor({ timeout: 60_000 })
    const message = ((await failCard.locator('p.text-fail').textContent()) ?? '').trim()
    check(message === 'RuntimeError: the E2E run fails on purpose', `red state with a one-line message: "${message}"`)
    check(await failCard.getByRole('button', { name: 'Retry' }).isVisible(), 'Retry is there')
    check(await failCard.getByRole('button', { name: 'Remove' }).isVisible(), 'Remove is there')
    check((await failCard.getAttribute('class'))?.includes('border-fail') ?? false, 'the card is red')
    await shot(page, '12-failed')
    await failCard.getByRole('button', { name: 'Remove' }).click()
    await failCard.getByRole('button', { name: 'Yes, remove' }).waitFor()
    check(await failCard.isVisible(), 'Remove asks for a confirmation first (the card is still there)')
    await shot(page, '12b-remove-confirm')
    await failCard.getByRole('button', { name: 'Yes, remove' }).click()
    await failCard.waitFor({ state: 'detached', timeout: 15_000 })
    check(true, 'Remove takes it out of the panel')
    check(prompts === 1, `the token was asked once in the session (${prompts})`)
    await page.keyboard.press('Escape')
    await page.goto(`${BASE}?operator=1#/generate`)
    await openDbMenu(page)
    check((await page.getByRole('option', { name: new RegExp(`^${FAIL_DB}`) }).count()) === 0, `${FAIL_DB} is gone from the menu`)
    check((await page.getByRole('option', { name: new RegExp(`^${DB}`) }).count()) === 1, `${DB} stays in the menu`)
    await shot(page, '13-menu-after-remove')
    await page.keyboard.press('Escape')
    say('6. a collection: a .zip of two databases, one job, both databases selectable, the collection downloaded')
    const cpage = await context.newPage()
    const wc = watch(cpage)
    // a new tab: its session asks for the operator token again
    cpage.on('dialog', (dlg) => void (dlg.type() === 'prompt' && dlg.message().startsWith('Operator token') ? dlg.accept(token) : dlg.dismiss()))
    await cpage.goto(`${BASE}?operator=1#/`)
    await cpage.getByRole('button', { name: 'Upload a database' }).click()
    await uploadAndRead(cpage, collectionZip(tmp), COLLECTION_LABEL)
    const cd = dialog(cpage)
    const cschema = cd.getByRole('region', { name: 'Schema read from the file' })
    for (const [db, want] of [['bikeshare_toy', 5], ['healthtech_toy', 8]] as const) {
      const got = await cschema.locator(`section[aria-label="Database ${db}"] ul > li`).count()
      check(got === want, `the schema of ${COLLECTION_LABEL} › ${db} lists ${want} tables (${got})`)
    }
    await cpage.waitForFunction(() => /over 2 databases/.test(document.querySelector('[role=dialog] p[aria-live="polite"]')?.textContent ?? ''), null, { timeout: 10_000 })
    const cline = ((await cd.locator('p[aria-live="polite"]').first().textContent()) ?? '').trim()
    check(cline.includes('≈ 18 candidates') && cline.includes('over 2 databases'), `the count line counts both databases: "${cline}"`)
    await shot(cpage, '15-collection-dialog')
    await replaceScript(cpage, replayScript(FIXTURE_MULTI))
    await cd.getByRole('button', { name: 'Start generation' }).click()
    await cd.waitFor({ state: 'detached' })
    await cpage.goto(`${BASE}?operator=1#/generate`)
    const cchip = cpage.getByRole('button', { name: /2 databases processing/ })
    await cchip.waitFor({ timeout: 15_000 })
    check(true, 'the chip counts the two databases of the one job: "2 databases processing"')
    await openDbMenu(cpage)
    const member = cpage.getByRole('option', { name: new RegExp(`^${COLLECTION_LABEL} › bikeshare_toy`) })
    await member.waitFor()
    check((await member.getAttribute('aria-disabled')) === 'true', `"${COLLECTION_LABEL} › bikeshare_toy" (the name as typed) is under Uploaded while the job runs, disabled`)
    await shot(cpage, '16-collection-menu-processing')
    await cpage.keyboard.press('Escape')
    await cchip.click()
    await panelCard(cpage, COLLECTION_LABEL, 'Collection').waitFor()
    check(await panelCard(cpage, COLLECTION_LABEL, 'Collection').getByText('2 databases, one run').isVisible(), 'the panel has one card for the collection, naming its two databases')
    await cpage.keyboard.press('Escape')
    const ctoast = cpage.getByRole('status').filter({ hasText: `${COLLECTION_LABEL}: 2 databases ready` })
    await ctoast.waitFor({ timeout: READY_TIMEOUT_MS })
    check(true, `toast "${COLLECTION_LABEL}: 2 databases ready · Open"`)
    await shot(cpage, '17-collection-toast')
    await ctoast.getByRole('button', { name: 'Open' }).click()
    await cpage.waitForURL(/#\/generate/)
    const collText = ((await cpage.getByRole('combobox', { name: 'collection of databases' }).textContent()) ?? '').trim()
    check(collText === COLLECTION_LABEL, `Open goes to Generate & Validate on the collection, shown as typed: "${collText}"`)
    await openDbMenu(cpage)
    // the databases of the selected collection, not the Uploaded group below them (where the single bikeshare_toy is)
    const mainOptions = cpage.getByRole('listbox').locator('[role=option]:not([role=group] *)')
    for (const db of MEMBERS) {
      const o = mainOptions.filter({ hasText: new RegExp(`^${db}\\d`) })
      check((await o.count()) === 1 && (await o.getAttribute('aria-disabled')) !== 'true', `${db} is selectable under ${COLLECTION}`)
    }
    await mainOptions.filter({ hasText: /^healthtech_toy\d/ }).click()
    const cdemo = JSON.parse(fs.readFileSync(path.join(dataDir, 'abiss_demo_data.json'), 'utf8')) as DemoJson
    const crows = (cdemo.question_index ?? []).filter((r) => r.collection === COLLECTION)
    const per = MEMBERS.map((db) => [db, crows.filter((r) => r.db_id === `${COLLECTION}.${db}`).length, crows.filter((r) => r.db_id === `${COLLECTION}.${db}` && r.outcome === 'accepted').length] as const)
    check(JSON.stringify(per) === JSON.stringify([['bikeshare_toy', 4, 3], ['healthtech_toy', 4, 2]]), `imported per database: ${per.map(([db, w, a]) => `${db} ${w}/${a}`).join(', ')}`)
    const hrows = crows.filter((r) => r.db_id === `${COLLECTION}.healthtech_toy`)
    await cpage.getByText('Candidates', { exact: true }).first().waitFor({ timeout: 15_000 })
    const shownH = await cpage.evaluate((nlqs) => nlqs.filter((t) => document.body.innerText.includes(t)).length, hrows.map((r) => r.nlq))
    check(shownH > 0, `Generate & Validate shows cards of ${COLLECTION} › healthtech_toy (${shownH} on screen)`)
    await shot(cpage, '18-collection-generate')

    await cpage.goto(`${BASE}?operator=1#/results`)
    await cpage.getByText('Candidates written', { exact: true }).waitFor()
    await openDbMenu(cpage)
    await cpage.getByRole('listbox').getByRole('option', { name: /^all databases/ }).click()
    const table = cpage.getByRole('table', { name: 'Databases of the collection' })
    await table.waitFor()
    const trs = await table.locator('tbody tr').evaluateAll((rs) => rs.map((r) => Array.from(r.querySelectorAll('td')).map((c) => c.textContent?.trim())))
    check(JSON.stringify(trs) === JSON.stringify([['bikeshare_toy', '5', '4', '3'], ['healthtech_toy', '8', '4', '2']]), `Results of ${COLLECTION}: the table of its databases (${JSON.stringify(trs)})`)
    const call = dbStats(crows, 'all', ctx)
    check((await tileValue(cpage, 'Candidates written')) === String(call.candidates) && (await tileValue(cpage, 'Entered the benchmark')) === String(call.kept), `the tiles of the whole collection: ${call.candidates} written, ${call.kept} kept`)
    await shot(cpage, '19-collection-results')
    const clink = cpage.getByRole('link', { name: 'Download the collection' })
    check((await clink.getAttribute('href')) === `api/export/${COLLECTION}.zip`, 'the Download button of all databases points at api/export/<collection>.zip')
    const [cdl] = await Promise.all([cpage.waitForEvent('download'), clink.click()])
    const czip = path.join(tmp, `${COLLECTION}_abiss_benchmark.zip`)
    await cdl.saveAs(czip)
    const cnames = execFileSync('unzip', ['-Z1', czip], { encoding: 'utf8' }).split('\n').filter(Boolean)
    for (const want of ['README.md', 'questions/questions.json', 'databases/bikeshare_toy/bikeshare_toy.sqlite', 'databases/healthtech_toy/healthtech_toy.sqlite', 'databases/healthtech_toy/database_description/employees.csv', 'benchmark/healthtech_toy/questions.json'])
      check(cnames.includes(want), `the collection's zip has ${want}`)
    const creadme = execFileSync('unzip', ['-p', czip, 'README.md'], { encoding: 'utf8' })
    check(creadme.includes(`# ABISS benchmark for the collection \`${COLLECTION_LABEL}\``) && cdl.suggestedFilename() === `${COLLECTION}_abiss_benchmark.zip`, `its README names ${COLLECTION_LABEL}, its file is ${cdl.suggestedFilename()}`)
    check(creadme.includes('--db_ids bikeshare_toy healthtech_toy'), 'its README says how to run it with ABISS (--db_ids bikeshare_toy healthtech_toy)')
    const one = await fetch(`${BASE}api/export/${COLLECTION}.healthtech_toy.zip`)
    check(one.ok && (one.headers.get('content-type') ?? '').includes('zip'), `the download of one database of the collection answers (${one.status})`)
    check(wc.pageErrors.length === 0 && wc.errors.length === 0, `no page or console error in the collection's flow${wc.errors.length ? `: ${wc.errors.join(' / ')}` : ''}`)
    await cpage.close()

    say(`     console errors with the gateway: ${w.errors.length}${w.errors.length ? `: ${[...new Set(w.errors)].join(' / ')}` : ''}`)
    check(w.pageErrors.length === 0, `no page error with the gateway${w.pageErrors.length ? `: ${w.pageErrors.join(' / ')}` : ''}`)
    check(w.errors.length === 0, 'no console error with the gateway')
    await page.close()

    say(`6. the built app without a gateway (static server on ${STATIC_PORT}, ${NO_GATEWAY_WATCH_MS / 1000} s)`)
    server = staticServer(dist)
    await new Promise<void>((res) => server!.listen(STATIC_PORT, '127.0.0.1', res))
    const bare = await context.newPage()
    const wb = watch(bare)
    await bare.goto(`http://127.0.0.1:${STATIC_PORT}/`)
    await bare.waitForTimeout(NO_GATEWAY_WATCH_MS)
    await shot(bare, '14-no-gateway-overview')
    const appErrors = wb.errors.filter((e) => !/Failed to load resource: the server responded with a status of 404/.test(e))
    say(`     ${wb.jobsRequests} polls of api/jobs, ${wb.errors.length} console errors (${wb.errors.length - appErrors.length} of them the browser's own 404 line)`)
    check(wb.pageErrors.length === 0, 'no page error without the gateway')
    check(appErrors.length === 0, `no console error from the app without the gateway${appErrors.length ? `: ${appErrors.join(' / ')}` : ''}`)
    // nextDelay doubles from 3 s at the first failure: polls at 0, 6, 18 s (then 42 s) in the first 30 s
    check(wb.jobsRequests <= 5, `the polls back off (${wb.jobsRequests} in ${NO_GATEWAY_WATCH_MS / 1000} s)`)
    check(wb.errors.length <= wb.jobsRequests, 'at most one console line per failed poll')
    check(!(await bare.getByRole('button', { name: 'Upload a database' }).isVisible()), 'without the gateway the Overview is that of v2 (no upload button)')
    await bare.close()
  } finally {
    await context?.close().catch(() => {})
    await new Promise<void>((res) => (server ? server.close(() => res()) : res()))
    killGroup(gateway)
    await new Promise((r) => setTimeout(r, 1500))
    if (gateway?.pid) {
      try {
        process.kill(-gateway.pid, 'SIGKILL')
      } catch {
        // ended with SIGTERM
      }
    }
  }

  say('7. isolation')
  check(await portFree(PORT), `nothing listens on ${PORT} any more`)
  if (realUp) check(!(await portFree(REAL_PORT)), `the real gateway still listens on ${REAL_PORT}`)
  const realAfter = { data: listing(path.join(ROOT, 'data')), state: listing(path.join(GATEWAY, 'state')) }
  const dataChanged = changed(realBefore.data, realAfter.data)
  const stateChanged = changed(realBefore.state, realAfter.state)
  say(`     real data/ files changed meanwhile: ${dataChanged.length ? dataChanged.join(', ') : 'none'}`)
  say(`     real gateway/state files changed meanwhile: ${stateChanged.length ? stateChanged.join(', ') : 'none'} (the real gateway writes jobs.json as its run goes)`)
  check(![...dataChanged, ...stateChanged].some((f) => f.includes(FAIL_DB)), `no ${FAIL_DB} in the real data or state`)
  const realJobs = fs.existsSync(path.join(GATEWAY, 'state', 'jobs.json')) ? fs.readFileSync(path.join(GATEWAY, 'state', 'jobs.json'), 'utf8') : ''
  check(!realJobs.includes(FAIL_DB), 'the real gateway has no job of this E2E')
  fs.rmSync(tmp, { recursive: true, force: true })
  say(`E2E passed in ${Math.round((Date.now() - t0) / 1000)} s; screenshots:`)
  for (const s of shots) say(`  ${s}`)
}

main().catch((e) => {
  say(`E2E FAILED: ${e instanceof CheckFailed ? e.message : (e?.stack ?? e)}`)
  process.exit(1)
})
