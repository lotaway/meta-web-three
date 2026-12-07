import { readFileSync, readdirSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'

/**
 * Every static URL declared in src/apis/*.ts must resolve to a gateway service
 * prefix. A missing prefix makes the discovery-locator route return 404.
 * This test reads the real source files so new API modules are covered without
 * having to remember to update a fixture.
 */
const root = process.cwd()
const httpSource = readFileSync(join(root, 'src/utils/http.ts'), 'utf8')
const mapBlock = httpSource.match(/const SERVICE_PREFIX_MAP[^=]*= \{([\s\S]*?)\n\}/)?.[1]
expect(mapBlock, 'SERVICE_PREFIX_MAP must exist in src/utils/http.ts').toBeTruthy()

const serviceMap: Record<string, string> = {}
const entryPattern = /'([^']+)'\s*:\s*'([^']+)'/g
let match: RegExpExecArray | null
while ((match = entryPattern.exec(mapBlock!)) !== null) {
  serviceMap[match[1]] = match[2]
}
const prefixes = Object.keys(serviceMap).sort((a, b) => b.length - a.length)

function resolveService(url: string): string | undefined {
  const found = prefixes.find(prefix => url.startsWith(prefix) || url.startsWith('/' + prefix))
  return found ? serviceMap[found] : undefined
}

function walk(dir: string, files: string[] = []): string[] {
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry)
    if (statSync(full).isDirectory()) walk(full, files)
    else if (entry.endsWith('.ts')) files.push(full)
  }
  return files
}

const urlPattern = /url:\s*['"`]([^'"`]+)['"`]/g

function staticUrlsFrom(file: string): { url: string; file: string }[] {
  const text = readFileSync(file, 'utf8')
  const urls: { url: string; file: string }[] = []
  let m: RegExpExecArray | null
  while ((m = urlPattern.exec(text)) !== null) {
    // Skip template URLs with interpolated path parameters; their static
    // prefix is still asserted via the other literal URLs in the same module.
    if (m[1].includes('${')) continue
    urls.push({ url: m[1], file })
  }
  return urls
}

describe('API service prefix coverage', () => {
  it('maps every static URL in src/apis to a gateway service', () => {
    const apiFiles = walk(join(root, 'src/apis'))
    expect(apiFiles.length).toBeGreaterThan(0)

    const unmapped: string[] = []
    let checked = 0
    for (const file of apiFiles) {
      for (const { url } of staticUrlsFrom(file)) {
        checked++
        if (!resolveService(url)) {
          unmapped.push(`${url} (${file.replace(root + '/', '')})`)
        }
      }
    }

    expect(checked).toBeGreaterThan(0)
    expect(unmapped, `unmapped URLs:\n${unmapped.join('\n')}`).toEqual([])
  })

  it('resolves ambiguous /api/supplier sub-paths to the owning service', () => {
    expect(resolveService('/api/supplier/list')).toBe('mall-catalog-service')
    expect(resolveService('/api/supplier/register')).toBe('mall-catalog-service')
    expect(resolveService('/api/supplier/verify')).toBe('mall-catalog-service')
    expect(resolveService('/api/supplier/suppliers')).toBe('scm-inventory-service')
    expect(resolveService('/api/supplier/suppliers/1')).toBe('scm-inventory-service')
    expect(resolveService('/api/supplier/suppliers/code/ABC')).toBe('scm-inventory-service')
  })

  it('keeps the longest-prefix rule for admin sub-paths', () => {
    expect(resolveService('/api/admin/after-sale/list')).toBe('mall-trade-service')
    expect(resolveService('/api/admin/inventory-alert/list')).toBe('scm-inventory-service')
    expect(resolveService('/api/admin/recommendation/rule/list')).toBe('mall-catalog-service')
    expect(resolveService('/api/admin/user-action/list')).toBe('mall-user-service')
  })
})
