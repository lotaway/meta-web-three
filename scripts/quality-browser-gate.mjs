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
    routes: (process.env.CLIENT_ROUTES ?? '/').split(',').map(route => route.trim()).filter(Boolean).length ? (process.env.CLIENT_ROUTES ?? '/').split(',').map(route => route.trim()).filter(Boolean) : ['/'],
    baseline: 'apps/client/quality/visual-baselines'
  },
  {
    name: 'backstage-admin',
    url: process.env.BACKSTAGE_ADMIN_URL ?? 'http://127.0.0.1:5173',
    routes: (process.env.BACKSTAGE_ADMIN_ROUTES ?? '/').split(',').map(route => route.trim()).filter(Boolean).length ? (process.env.BACKSTAGE_ADMIN_ROUTES ?? '/').split(',').map(route => route.trim()).filter(Boolean) : ['/'],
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

function report(target, viewport, message) {
  violations.push(target + ' ' + viewport.width + 'x' + viewport.height + ': ' + message)
}

async function inspectPage(browser, target, route, viewport) {
  const mobile = Math.min(viewport.width, viewport.height) < 600
  const context = await browser.newContext({
    viewport,
    deviceScaleFactor: 1,
    isMobile: mobile,
    hasTouch: mobile
  })
  const page = await context.newPage()
  const pageErrors = []
  const failedResponses = []
  page.on('pageerror', error => pageErrors.push(error.message))
  page.on('response', response => {
    if (response.status() < 400 || response.status() === 401 || response.status() === 403) return
    if (new URL(response.url()).origin === new URL(target.url).origin) {
      failedResponses.push(response.status() + ' ' + response.url())
    }
  })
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
  let response
  try {
    response = await page.goto(new URL(route, target.url).toString(), { waitUntil: 'domcontentloaded', timeout: 30000 })
    await page.waitForTimeout(1200)
  } catch (error) {
    report(target.name, viewport, 'page load failed: ' + error.message)
    await context.close()
    return
  }
  if (!response || response.status() >= 400) {
    report(target.name, viewport, 'page returned HTTP ' + (response?.status() ?? 'no response'))
  }
  const structure = await page.evaluate(() => {
    const ids = [...document.querySelectorAll('[id]')].map(element => element.id).filter(Boolean)
    const duplicateIds = ids.filter((id, index) => ids.indexOf(id) !== index)
    const missingAlt = [...document.images].filter(image => !image.hasAttribute('alt')).map(image => image.currentSrc || image.src)
    const brokenImages = [...document.images].filter(image => image.complete && image.naturalWidth === 0 && image.src).map(image => image.currentSrc || image.src)
    const unlabeledControls = [...document.querySelectorAll('input:not([type="hidden"]),select,textarea')].filter(element => {
      if (element.hasAttribute('aria-label') || element.hasAttribute('aria-labelledby')) return false
      if (element.labels?.length) return false
      return true
    }).map(element => element.outerHTML.slice(0, 180))
    const emptyInteractive = [...document.querySelectorAll('button,a[href],[role="button"]')].filter(element => {
      return !element.innerText.trim() && !element.getAttribute('aria-label') && !element.getAttribute('aria-labelledby') && !element.getAttribute('title')
    }).map(element => element.outerHTML.slice(0, 180))
    const navigation = performance.getEntriesByType('navigation')[0]
    const paints = performance.getEntriesByType('paint')
    const fcp = paints.find(entry => entry.name === 'first-contentful-paint')?.startTime ?? 0
    const transferSize = performance.getEntriesByType('resource')
      .filter(entry => new URL(entry.name).origin === location.origin)
      .reduce((total, entry) => total + (entry.transferSize || 0), 0)
    return {
      duplicateIds,
      missingAlt,
      brokenImages,
      unlabeledControls,
      emptyInteractive,
      overflow: document.documentElement.scrollWidth > window.innerWidth + 1,
      fcp,
      loadTime: navigation?.loadEventEnd ?? 0,
      transferSize,
      cls: window.__qualityMetrics?.cls ?? 0,
      lcp: window.__qualityMetrics?.lcp ?? 0
    }
  })
  if (structure.duplicateIds.length) report(target.name, viewport, 'duplicate IDs: ' + [...new Set(structure.duplicateIds)].join(', '))
  if (structure.missingAlt.length) report(target.name, viewport, 'images missing alt text: ' + structure.missingAlt.length)
  if (structure.brokenImages.length) report(target.name, viewport, 'broken images: ' + structure.brokenImages.join(', '))
  if (structure.unlabeledControls.length) report(target.name, viewport, 'unlabeled form controls: ' + structure.unlabeledControls.length)
  if (structure.emptyInteractive.length) report(target.name, viewport, 'interactive elements without accessible names: ' + structure.emptyInteractive.length)
  if (structure.overflow) report(target.name, viewport, 'horizontal page overflow')
  if (structure.fcp > 3000) report(target.name, viewport, 'FCP exceeds 3000ms: ' + Math.round(structure.fcp) + 'ms')
  if (structure.lcp > 4000) report(target.name, viewport, 'LCP exceeds 4000ms: ' + Math.round(structure.lcp) + 'ms')
  if (structure.cls > 0.1) report(target.name, viewport, 'CLS exceeds 0.1: ' + structure.cls.toFixed(3))
  if (structure.transferSize > 5_000_000) report(target.name, viewport, 'initial same-origin transfer exceeds 5MB: ' + structure.transferSize)
  if (pageErrors.length) report(target.name, viewport, 'runtime errors: ' + pageErrors.join(' | '))
  if (failedResponses.length) report(target.name, viewport, 'failed same-origin requests: ' + failedResponses.join(' | '))
  const focusableCount = await page.locator('a[href],button:not([disabled]),input:not([disabled]):not([type="hidden"]),select:not([disabled]),textarea:not([disabled]),[tabindex]:not([tabindex="-1"])').count()
  if (focusableCount) {
    await page.keyboard.press('Tab')
    const focus = await page.evaluate(() => {
      const element = document.activeElement
      if (!element || element === document.body || element === document.documentElement) return { visible: false }
      const rect = element.getBoundingClientRect()
      const style = getComputedStyle(element)
      const visible = rect.width > 0
        && rect.height > 0
        && (style.outlineStyle !== 'none' && parseFloat(style.outlineWidth) > 0 || style.boxShadow !== 'none')
      return { visible }
    })
    if (!focus.visible) report(target.name, viewport, 'keyboard focus is not visible on the first tab stop')
  }
  const accessibility = await new AxeBuilder({ page })
    .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa', 'best-practice'])
    .analyze()
  for (const violation of accessibility.violations) {
    const message = 'axe ' + violation.impact + ': ' + violation.id + ' (' + violation.nodes.length + ' node(s))'
    if (violation.impact === 'critical' || violation.impact === 'serious') report(target.name, viewport, message)
    else warnings.push(target.name + ' ' + viewport.width + 'x' + viewport.height + ': ' + message)
  }
  const routeName = route === '/' ? 'root' : route.replace(/^\/+|\/+$/g, '').replace(/[^a-zA-Z0-9_-]+/g, '-')
  await page.evaluate(() => {
    document.activeElement?.blur()
    window.scrollTo(0, 0)
  })
  const filename = routeName + '-' + viewport.width + 'x' + viewport.height + '.png'
  const baselinePath = resolve(root, target.baseline, filename)
  const actualPath = resolve(root, '.quality-results', target.name, filename)
  await mkdir(dirname(actualPath), { recursive: true })
  const screenshot = await page.screenshot({ animations: 'disabled', caret: 'hide' })
  await writeFile(actualPath, screenshot)
  if (updateVisual) {
    await mkdir(dirname(baselinePath), { recursive: true })
    await writeFile(baselinePath, screenshot)
  } else {
    try {
      const baseline = PNG.sync.read(await readFile(baselinePath))
      const actual = PNG.sync.read(screenshot)
      if (baseline.width !== actual.width || baseline.height !== actual.height) {
        report(target.name, viewport, 'visual baseline dimensions changed')
      } else {
        const diff = new PNG({ width: actual.width, height: actual.height })
        const differentPixels = pixelmatch(baseline.data, actual.data, diff.data, actual.width, actual.height, {
          threshold: 0.1,
          includeAA: false
        })
        const ratio = differentPixels / (actual.width * actual.height)
        if (ratio > 0.005) {
          await writeFile(actualPath.replace('.png', '.diff.png'), PNG.sync.write(diff))
          report(target.name, viewport, 'visual difference ' + (ratio * 100).toFixed(2) + '% exceeds 0.50%')
        }
      }
    } catch {
      report(target.name, viewport, 'visual baseline missing; review and run quality:visual:update')
    }
  }
  await context.close()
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
if (updateVisual) {
  process.stdout.write('Visual baselines updated. Review screenshots before committing them.\n')
}
if (violations.length) {
  for (const violation of violations) process.stderr.write('FAIL ' + violation + '\n')
  process.stderr.write('Browser quality gate failed with ' + violations.length + ' violation(s).\n')
  process.exitCode = 1
} else {
  process.stdout.write('Browser quality gate passed across ' + targets.length + ' apps and ' + viewports.length + ' viewports.\n')
}
