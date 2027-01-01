import { defineStore } from 'pinia'
import { shallowRef } from 'vue'
import { asyncRouterMap, constantRouterMap } from '@/router/index'
import type { UmsMenu } from '@/types/menu'
import type { RouteRecordExt } from '@/types/router'
import { t } from '@/locales'
import { BLOCKCHAIN_ENABLED } from '@/utils/env'

function applyMenuToRoute(menu: UmsMenu, route: RouteRecordExt) {
  if (menu.title != null && menu.title !== '') {
    route.meta ??= {}
    route.meta.title = t(`menu.${menu.title}`) || menu.title
  }
  if (menu.icon != null && menu.icon !== '') {
    route.meta ??= {}
    route.meta.icon = menu.icon
  }
  if (menu.hidden != null) route.hidden = menu.hidden !== 0
  if (menu.sort != null) route.sort = menu.sort
}

function hasPermission(menus: UmsMenu[], route: RouteRecordExt) {
  if (typeof route.name !== 'string' || route.name.length === 0) return true

  const currMenu = getMenu(route.name, menus)
  if (currMenu) {
    applyMenuToRoute(currMenu, route)
    return true
  }

  route.sort = route.hidden === true ? -1 : 0
  return route.hidden === true
}

function getMenu(name: string, menus: UmsMenu[]) {
  return menus.find(menu => name === menu.name) || null
}

const isBlockchainEnabled = BLOCKCHAIN_ENABLED

function isBlockchainRoute(path: string): boolean {
  return path.startsWith('/blockchain') || path.startsWith('/solana')
}

function filterBlockchainRoutes(routes: RouteRecordExt[]): RouteRecordExt[] {
  return routes.filter(route => {
    if (isBlockchainRoute(route.path)) return false
    if (route.children) {
      route.children = route.children.filter(child => !isBlockchainRoute(child.path))
    }
    return true
  })
}

function sortRouters(accessedRouters: RouteRecordExt[]) {
  accessedRouters.forEach(router => {
    if (router.children && router.children.length > 0) {
      router.children.sort((a, b) => compare(a, b))
    }
  })
  accessedRouters.sort((a, b) => compare(a, b))
}

function compare(a: RouteRecordExt, b: RouteRecordExt) {
  if (a.sort && b.sort) {
    return b.sort - a.sort
  } else {
    return 0
  }
}

function filterRouteByMenu(route: RouteRecordExt, menus: UmsMenu[]) {
  if (!hasPermission(menus, route)) return false
  if (route.children && route.children.length > 0) {
    route.children = route.children.filter(child => hasPermission(menus, child))
  }
  return true
}

function buildAccessedRouters(menus: UmsMenu[]) {
  let accessedRouters = asyncRouterMap.filter(route => filterRouteByMenu(route, menus))
  if (!isBlockchainEnabled) accessedRouters = filterBlockchainRoutes(accessedRouters)
  sortRouters(accessedRouters)
  return accessedRouters
}

export const usePermissionStore = defineStore('permission', () => {
  const routers = shallowRef(constantRouterMap)
  const addRouters = shallowRef<RouteRecordExt[]>([])
  const generateRoutes = (data: { menus: UmsMenu[]; username: string }) => {
    const accessedRouters = buildAccessedRouters(data.menus)
    addRouters.value = accessedRouters
    routers.value = constantRouterMap.concat(accessedRouters)
  }

  return {
    routers,
    addRouters,
    generateRoutes,
  }
})

export default usePermissionStore
