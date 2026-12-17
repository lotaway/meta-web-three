import { readFileSync, readdirSync, statSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'

import { SERVICE_PREFIX_MAP, resolveServicePrefix } from '@/utils/servicePrefixMap'

function walk(dir: string, files: string[] = []): string[] {
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry)
    if (statSync(full).isDirectory()) walk(full, files)
    else if (entry.endsWith('.ts')) files.push(full)
  }
  return files
}

const urlPattern = /url:\s*['"`]([^'"`]+)['"`]/g

function urlsFrom(file: string): string[] {
  const text = readFileSync(file, 'utf8')
  const urls: string[] = []
  let match: RegExpExecArray | null
  while ((match = urlPattern.exec(text)) !== null) {
    urls.push(match[1])
  }
  return urls
}

function withoutTemplate(url: string): string {
  return url.replace(/\$\{[^}]+\}/g, 'x')
}

describe('API service prefix coverage', () => {
  it('maps every URL literal in src/apis to a gateway service', () => {
    const apiFiles = walk(join(process.cwd(), 'src/apis'))
    expect(apiFiles.length).toBeGreaterThan(0)

    const unmapped: string[] = []
    let checked = 0
    let templates = 0
    for (const file of apiFiles) {
      for (const url of urlsFrom(file)) {
        checked++
        if (url.includes('${')) templates++
        if (!resolveServicePrefix(withoutTemplate(url))) {
          unmapped.push(`${url} (${file.replace(process.cwd() + '/', '')})`)
        }
      }
    }

    expect(checked).toBeGreaterThan(0)
    expect(templates).toBeGreaterThan(0)
    expect(unmapped, `unmapped URLs:\n${unmapped.join('\n')}`).toEqual([])
  })

  it('resolves ambiguous /api/supplier sub-paths to the owning service', () => {
    expect(resolveServicePrefix('/api/supplier/list')).toBe('mall-catalog-service')
    expect(resolveServicePrefix('/api/supplier/register')).toBe('mall-catalog-service')
    expect(resolveServicePrefix('/api/supplier/suppliers')).toBe('scm-inventory-service')
    expect(resolveServicePrefix('/api/supplier/suppliers/1')).toBe('scm-inventory-service')
  })

  it('keeps the longest-prefix rule for admin sub-paths', () => {
    expect(resolveServicePrefix('/api/admin/after-sale/list')).toBe('mall-trade-service')
    expect(resolveServicePrefix('/api/admin/inventory-alert/list')).toBe('scm-inventory-service')
    expect(resolveServicePrefix('/api/admin/recommendation/rule/list')).toBe('mall-catalog-service')
    expect(resolveServicePrefix('/api/admin/user-action/list')).toBe('mall-user-service')
  })

  it('applies the same resolution to template URLs', () => {
    expect(resolveServicePrefix(withoutTemplate('/api/rma/${id}'))).toBe('scm-logistics-service')
    expect(resolveServicePrefix(withoutTemplate('/brand/${brandId}/product/list'))).toBe('mall-catalog-service')
    expect(Object.keys(SERVICE_PREFIX_MAP).length).toBeGreaterThan(0)
  })
})
