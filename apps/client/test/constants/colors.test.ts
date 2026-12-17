import { Colors } from '@/constants/Colors'

function luminance(hex: string): number {
  const raw = hex.replace('#', '')
  const value = raw.length === 3
    ? raw.split('').map(character => character + character).join('')
    : raw
  const channels = [0, 2, 4]
    .map(index => parseInt(value.slice(index, index + 2), 16) / 255)
    .map(channel => channel <= 0.03928
      ? channel / 12.92
      : Math.pow((channel + 0.055) / 1.055, 2.4))
  return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]
}

function contrast(foreground: string, background: string): number {
  const a = luminance(foreground)
  const b = luminance(background)
  return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05)
}

describe('Colors accessibility', () => {
  it('keeps light-theme text colors at WCAG AA contrast on cards', () => {
    const background = Colors.light.card
    for (const color of [
      Colors.light.primary,
      Colors.light.secondary,
      Colors.light.textSecondary,
      Colors.light.fontColorLight,
    ]) {
      expect(contrast(color, background)).toBeGreaterThanOrEqual(4.5)
    }
  })

  it('keeps dark-theme text colors at WCAG AA contrast on cards', () => {
    const background = Colors.dark.card
    for (const color of [
      Colors.dark.primary,
      Colors.dark.secondary,
      Colors.dark.textSecondary,
    ]) {
      expect(contrast(color, background)).toBeGreaterThanOrEqual(4.5)
    }
  })
})
