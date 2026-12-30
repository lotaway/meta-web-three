import { beforeAll, describe, it } from '@jest/globals'
import { by, device, element, expect } from 'detox'

describe('client navigation smoke', () => {
  beforeAll(async () => {
    await device.launchApp({ newInstance: true })
  })

  it('renders the home screen', async () => {
    await expect(element(by.id('home-page'))).toBeVisible()
  })

  it('opens search from the home screen', async () => {
    await element(by.id('search-input')).tap()
    await expect(element(by.id('search-page'))).toBeVisible()
  })

  it('accepts a search query and submits it', async () => {
    const input = element(by.id('search-query-input'))
    await input.replaceText('iPhone')
    await expect(input).toHaveText('iPhone')
    await element(by.id('search-submit')).tap()
  })
})
