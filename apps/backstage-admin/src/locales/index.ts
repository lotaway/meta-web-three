import { reactive, computed, watch } from 'vue'
import { createI18n } from 'vue-i18n'
import type { Language } from 'element-plus/es/locale'
import zhCN from './zh-CN'
import enUS from './en-US'
import zhCn from 'element-plus/es/locale/lang/zh-cn'
import en from 'element-plus/es/locale/lang/en'

export type LocaleType = 'zh-CN' | 'en-US'

export const locales = {
  'zh-CN': zhCN,
  'en-US': enUS,
}

export const elementLocales: Record<LocaleType, Language> = {
  'zh-CN': zhCn,
  'en-US': en,
}

const currentLocale = reactive<{ value: LocaleType }>({
  value: (localStorage.getItem('locale') as LocaleType) || 'zh-CN'
})

export const currentElementLocale = computed(() => elementLocales[currentLocale.value])

export function getLocale(): LocaleType {
  return currentLocale.value
}

export function setLocale(locale: LocaleType): void {
  currentLocale.value = locale
  localStorage.setItem('locale', locale)
}

export function t(key: string, locale?: LocaleType): string {
  let value: unknown = locales[locale || currentLocale.value]

  for (const k of key.split('.')) {
    if (value && typeof value === 'object') {
      value = (value as Record<string, unknown>)[k]
    } else {
      return key
    }
  }

  return typeof value === 'string' ? value : key
}

export const i18n = createI18n({
  legacy: false,
  globalInjection: true,
  locale: currentLocale.value,
  fallbackLocale: 'zh-CN',
  messages: locales,
  escapeParameter: true,
  missingWarn: false,
  fallbackWarn: false,
})

watch(
  () => currentLocale.value,
  (locale) => {
    i18n.global.locale.value = locale
  }
)

export default i18n
