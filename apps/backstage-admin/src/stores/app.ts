import { reactive, ref } from 'vue'
import { defineStore } from 'pinia'

export const useAppStore = defineStore('app', () => {
  const sidebar = reactive({
    opened: true,
    withoutAnimation: false,
  })
  const device = ref('desktop')

  function toggleSideBar() {
    sidebar.opened = !sidebar.opened
  }

  function closeSideBar(withoutAnimation: boolean) {
    sidebar.opened = false
    sidebar.withoutAnimation = withoutAnimation
  }

  function openSideBar(withoutAnimation: boolean) {
    sidebar.opened = true
    sidebar.withoutAnimation = withoutAnimation
  }

  function toggleDevice(deviceType: string) {
    device.value = deviceType
  }

  return {
    sidebar,
    device,
    toggleSideBar,
    closeSideBar,
    openSideBar,
    toggleDevice,
  }
})
