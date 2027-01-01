import { reactive, ref } from 'vue'
import { defineStore } from 'pinia'

interface SidebarState {
  opened: boolean
  withoutAnimation: boolean
}

const createSidebarState = (): SidebarState => reactive({ opened: true, withoutAnimation: false })

const createSidebarActions = (sidebar: SidebarState) => ({
  toggleSideBar: () => { sidebar.opened = !sidebar.opened },
  closeSideBar: (withoutAnimation: boolean) => {
    sidebar.opened = false
    sidebar.withoutAnimation = withoutAnimation
  },
  openSideBar: (withoutAnimation: boolean) => {
    sidebar.opened = true
    sidebar.withoutAnimation = withoutAnimation
  },
})

export const useAppStore = defineStore('app', () => {
  const sidebar = createSidebarState()
  const device = ref('desktop')
  return {
    sidebar,
    device,
    ...createSidebarActions(sidebar),
    toggleDevice: (deviceType: string) => { device.value = deviceType },
  }
})
