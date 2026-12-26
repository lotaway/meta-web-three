import SvgIcon from '@/components/SvgIcon/index.vue' // SVG icon component
import type { App } from 'vue'

export function setupSvgIcon(app: App) {
  app.component('svg-icon', SvgIcon)
}

const modules = import.meta.glob('./svg/*.svg')

Object.keys(modules).forEach(key => {
  const module = modules[key]
  if (module) {
    module()
  }
})
