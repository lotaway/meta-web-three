import { chromium } from 'playwright'
import AxeBuilder from '@axe-core/playwright'
import pixelmatch from 'pixelmatch'
import { PNG } from 'pngjs'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const updateVisual = process.argv.includes('--update-visual')
const targets = [
  {
    name: 'client',
    url: process.env.CLIENT_URL ?? 'http://127.0.0.1:8081',
    routes: parseRoutes(process.env.CLIENT_ROUTES, ['/', '/search', '/category', '/cart', '/profile', '/orders']),
    storageState: process.env.CLIENT_STORAGE_STATE,
    baseline: 'apps/client/quality/visual-baselines'
  },
  {
    name: 'backstage-admin',
    url: process.env.BACKSTAGE_ADMIN_URL ?? 'http://127.0.0.1:5173',
    routes: parseRoutes(process.env.BACKSTAGE_ADMIN_ROUTES, ['/#/login', '/#/home', '/#/pms/product', '/#/oms/order', '/#/mes/equipment', '/#/blockchain/wallet']),
    storageState: process.env.BACKSTAGE_ADMIN_STORAGE_STATE,
    baseline: 'apps/backstage-admin/quality/visual-baselines'
  }
]
const viewports = [
  { width: 390, height: 844 },
  { width: 844, height: 390 },
  { width: 768, height: 1024 },
  { width: 1280, height: 800 },
  { width: 1920, height: 1080 }
]
const violations = []
const warnings = []

function parseRoutes(value, defaults) {
  const routes = (value ?? '').split(',').map(route => route.trim()).filter(Boolean)
  return routes.length ? routes : defaults
}

function report(target, viewport, message) {
  violations.push(target + ' ' + viewport.width + 'x' + viewport.height + ': ' + message)
}

function listenForErrors(page, target) {
  const pageErrors = []
  const failedResponses = []
  page.on('pageerror', error => pageErrors.push(error.message))
  page.on('response', response => {
    if (response.status() < 400 || [401, 403].includes(response.status())) return
    if (new URL(response.url()).origin === new URL(target.url).origin) {
      failedResponses.push(response.status() + ' ' + response.url())
    }
  })
  return { pageErrors, failedResponses }
}

async function installMetrics(page) {
  await page.addInitScript(() => {
    window.__qualityMetrics = { cls: 0, lcp: 0 }
    try {
      new PerformanceObserver(list => {
        for (const entry of list.getEntries()) {
          if (!entry.hadRecentInput) window.__qualityMetrics.cls += entry.value
        }
      }).observe({ type: 'layout-shift', buffered: true })
      new PerformanceObserver(list => {
        for (const entry of list.getEntries()) {
          window.__qualityMetrics.lcp = Math.max(window.__qualityMetrics.lcp, entry.startTime)
        }
      }).observe({ type: 'largest-contentful-paint', buffered: true })
    } catch {
    }
  })
}

async function loadPage(page, target, route, viewport) {
  try {
    const response = await page.goto(new URL(route, target.url).toString(), { waitUntil: 'domcontentloaded', timeout: 30000 })
    await page.waitForTimeout(1200)
    if (!response || response.status() >= 400 && ![401, 403].includes(response.status())) {
      report(target.name, viewport, 'page returned HTTP ' + (response?.status() ?? 'no response'))
    }
    return true
  } catch (error) {
    report(target.name, viewport, 'page load failed: ' + error.message)
    return false
  }
}

async function collectStructure(page) {
  return page.evaluate(() => {
    const ids = [...document.querySelectorAll('[id]')].map(element => element.id).filter(Boolean)
    const paints = performance.getEntriesByType('paint')
    const resources = performance.getEntriesByType('resource')
    const navigation = performance.getEntriesByType('navigation')[0]
    return {
      duplicateIds: ids.filter((id, index) => ids.indexOf(id) !== index),
      missingAlt: [...document.images].filter(image => !image.hasAttribute('alt')).length,
      brokenImages: [...document.images].filter(image => image.complete && image.naturalWidth === 0 && image.src).length,
      unlabeledControls: [...document.querySelectorAll('input:not([type="hidden"]),select,textarea')].filter(element => {
        return !element.hasAttribute('aria-label') && !element.hasAttribute('aria-labelledby') && !element.labels?.length
      }).length,
      emptyInteractive: [...document.querySelectorAll('button,a[href],[role="button"]')].filter(element => {
        return !element.innerText.trim() && !element.getAttribute('aria-label') && !element.getAttribute('aria-labelledby') && !element.getAttribute('title')
      }).length,
      overflow: document.documentElement.scrollWidth > window.innerWidth + 1,
      fcp: paints.find(entry => entry.name === 'first-contentful-paint')?.startTime ?? 0,
      transferSize: (navigation?.transferSize ?? 0) + resources.filter(entry => new URL(entry.name).origin === location.origin).reduce((total, entry) => total + (entry.transferSize || 0), 0),
      cls: window.__qualityMetrics?.cls ?? 0,
      lcp: window.__qualityMetrics?.lcp ?? 0
    }
  })
}

function reportStructure(target, viewport, structure) {
  if (structure.duplicateIds.length) report(target.name, viewport, 'duplicate IDs: ' + [...new Set(structure.duplicateIds)].join(', '))
  if (structure.missingAlt) report(target.name, viewport, 'images missing alt text: ' + structure.missingAlt)
  if (structure.brokenImages) report(target.name, viewport, 'broken images: ' + structure.brokenImages)
  if (structure.unlabeledControls) report(target.name, viewport, 'unlabeled form controls: ' + structure.unlabeledControls)
  if (structure.emptyInteractive) report(target.name, viewport, 'interactive elements without accessible names: ' + structure.emptyInteractive)
  if (structure.overflow) report(target.name, viewport, 'horizontal page overflow')
  if (structure.fcp > 3000) report(target.name, viewport, 'FCP exceeds 3000ms: ' + Math.round(structure.fcp) + 'ms')
  if (structure.lcp > 4000) report(target.name, viewport, 'LCP exceeds 4000ms: ' + Math.round(structure.lcp) + 'ms')
  if (structure.cls > 0.1) report(target.name, viewport, 'CLS exceeds 0.1: ' + structure.cls.toFixed(3))
  if (structure.transferSize > 5_000_000) report(target.name, viewport, 'initial same-origin transfer exceeds 5MB: ' + structure.transferSize)
}

async function checkKeyboard(page, target, viewport) {
  const count = await page.locator('a[href],button:not([disabled]),input:not([disabled]):not([type="hidden"]),select:not([disabled]),textarea:not([disabled]),[tabindex]:not([tabindex="-1"])').count()
  if (!count) return
  await page.keyboard.press('Tab')
  const visible = await page.evaluate(() => {
    const element = document.activeElement
    if (!element || element === document.body || element === document.documentElement) return false
    const rect = element.getBoundingClientRect()
    const style = getComputedStyle(element)
    return rect.width > 0 && rect.height > 0
      && (style.outlineStyle !== 'none' && parseFloat(style.outlineWidth) > 0 || style.boxShadow !== 'none')
  })
  if (!visible) report(target.name, viewport, 'keyboard focus is not visible on the first tab stop')
}

async function checkAccessibility(page, target, viewport) {
  try {
    const result = await new AxeBuilder({ page })
      .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa', 'best-practice'])
      .analyze()
    for (const item of result.violations) {
      const message = 'axe ' + item.impact + ': ' + item.id + ' (' + item.nodes.length + ' node(s))'
      if (item.impact === 'critical' || item.impact === 'serious') report(target.name, viewport, message)
      else warnings.push(target.name + ' ' + viewport.width + 'x' + viewport.height + ': ' + message)
    }
  } catch (error) {
    report(target.name, viewport, 'axe execution failed: ' + error.message)
  }
}

async function compareBaseline(baselinePath, screenshot, actualPath, target, viewport) {
  try {
    const baseline = PNG.sync.read(await readFile(baselinePath))
    const actual = PNG.sync.read(screenshot)
    if (baseline.width !== actual.width || baseline.height !== actual.height) {
      report(target.name, viewport, 'visual baseline dimensions changed')
      return
    }
    const diff = new PNG({ width: actual.width, height: actual.height })
    const pixels = pixelmatch(baseline.data, actual.data, diff.data, actual.width, actual.height, { threshold: 0.1, includeAA: false })
    const ratio = pixels / (actual.width * actual.height)
    if (ratio > 0.005) {
      await writeFile(actualPath.replace('.png', '.diff.png'), PNG.sync.write(diff))
      report(target.name, viewport, 'visual difference ' + (ratio * 100).toFixed(2) + '% exceeds 0.50%')
    }
  } catch {
    report(target.name, viewport, 'visual baseline missing; review and run quality:visual:update')
  }
}

async function captureVisual(page, target, route, viewport) {
  await page.evaluate(() => {
    document.activeElement?.blur()
    window.scrollTo(0, 0)
  })
  const routeName = route === '/' ? 'root' : route.replace(/^\/+|\/+$/g, '').replace(/[^a-zA-Z0-9_-]+/g, '-')
  const filename = routeName + '-' + viewport.width + 'x' + viewport.height + '.png'
  const baselinePath = resolve(root, target.baseline, filename)
  const actualPath = resolve(root, '.quality-results', target.name, filename)
  await mkdir(dirname(actualPath), { recursive: true })
  const screenshot = await page.screenshot({ animations: 'disabled', caret: 'hide' })
  await writeFile(actualPath, screenshot)
  if (updateVisual) {
    await mkdir(dirname(baselinePath), { recursive: true })
    await writeFile(baselinePath, screenshot)
    return
  }
  await compareBaseline(baselinePath, screenshot, actualPath, target, viewport)
}

async function inspectPage(browser, target, route, viewport) {
  const mobile = Math.min(viewport.width, viewport.height) < 600
  const options = { viewport, deviceScaleFactor: 1, isMobile: mobile, hasTouch: mobile }
  if (target.storageState) options.storageState = target.storageState
  const context = await browser.newContext(options)
  try {
    const page = await context.newPage()
    const errors = listenForErrors(page, target)
    await installMetrics(page)
    if (!await loadPage(page, target, route, viewport)) return
    reportStructure(target, viewport, await collectStructure(page))
    await checkKeyboard(page, target, viewport)
    await checkAccessibility(page, target, viewport)
    for (const error of errors.pageErrors) report(target.name, viewport, 'runtime error: ' + error)
    for (const response of errors.failedResponses) report(target.name, viewport, 'failed same-origin request: ' + response)
    await captureVisual(page, target, route, viewport)
  } finally {
    await context.close()
  }
}

const browser = await chromium.launch({ headless: true })
try {
  for (const target of targets) {
    for (const route of target.routes) {
      for (const viewport of viewports) {
        await inspectPage(browser, target, route, viewport)
      }
    }
  }
} finally {
  await browser.close()
}

for (const warning of warnings) process.stdout.write('WARN ' + warning + '\n')
if (updateVisual) process.stdout.write('Visual baselines updated. Review screenshots before committing them.\n')
if (violations.length) {
  for (const violation of violations) process.stderr.write('FAIL ' + violation + '\n')
  process.stderr.write('Browser quality gate failed with ' + violations.length + ' violation(s).\n')
  process.exitCode = 1
} else {
  process.stdout.write('Browser quality gate passed across ' + targets.length + ' apps and ' + viewports.length + ' viewports.\n')
}
