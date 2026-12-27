import { describe, it, beforeAll } from '@jest/globals'
import { device, element, by, expect as detoxExpect } from 'detox'

describe('app smoke', () => {
  beforeAll(async () => {
    await device.launchApp({ newInstance: true })
  })

  it('launches and renders the home screen', async () => {
    try {
      await detoxExpect(element(by.id('home-page'))).toBeVisible()
    } catch (err) {
      console.error('SMOKE_ASSERT_FAILED', err instanceof Error ? err.message : String(err))
      throw err
    }
  })
})
