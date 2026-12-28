<script lang="ts" setup>
import { computed, type PropType } from 'vue'
import { useI18n } from 'vue-i18n'

defineOptions({
  name: 'SidebarItem'
})

const { t } = useI18n()

const translateTitle = (title: string | undefined) => {
  if (!title) return ''

  if (title.includes('.') && !title.includes(' ')) {
    return t(title)
  }
  return title
}

const toStr = (v: unknown): string => {
  if (v === null || v === undefined) return ''
  if (typeof v === 'object') return ''
  return String(v)
}

const joinPath = (...parts: unknown[]): string => {
  return parts.map(p => toStr(p)).filter(Boolean).join('/')
}

interface SidebarRoute {
  path: string
  name?: string | symbol
  children?: SidebarRoute[]
  meta?: { title?: unknown; icon?: unknown }
  hidden?: boolean
  alwaysShow?: boolean
}

const props = defineProps({

  routes: {
    type: Array as PropType<SidebarRoute[]>
  },

  isNest: {
    type: Boolean,
    default: false
  }
})

interface ProcessedRoute {
  path: string
  name: string
  children?: ProcessedRoute[]
  meta?: { title?: string; icon?: string }
  hidden?: boolean
  alwaysShow?: boolean
}

const processedRoutes = computed((): ProcessedRoute[] => {
  const process = (route: SidebarRoute): ProcessedRoute => ({
    path: route.path,
    name: toStr(route.name),
    children: route.children?.map(process),
    meta: {
      title: toStr(route.meta?.title),
      icon: toStr(route.meta?.icon),
    },
    hidden: route.hidden,
    alwaysShow: route.alwaysShow
  })

  return props.routes!
    .filter(item => !item.hidden && item.children)
    .map(process)
})

const hasOneShowingChildren = (children: ProcessedRoute[]) => {
  const showingChildren = children.filter(item => !item.hidden)
  return showingChildren.length === 1
}

const getFilteredChildren = (children: ProcessedRoute[]) => {
  return children.filter(child => !child.hidden)
}

const calcIndex = (item: ProcessedRoute): string => {
  return item.name || item.path
}

const calcChildIndex = (parent: ProcessedRoute, child: ProcessedRoute): string => {
  return joinPath(parent.path, child.path)
}
</script>

<template>
  <div class="menu-wrapper">
    <template v-for="item in processedRoutes">

      <router-link
        v-if="item.children && hasOneShowingChildren(item.children) && !item.children[0]?.children && !item.alwaysShow"
        :to="calcChildIndex(item, item.children[0]!)" :key="item.children[0]?.name">
        <el-menu-item :index="calcChildIndex(item, item.children[0]!)"
          :class="{ 'submenu-title-noDropdown': !isNest }">
          <svg-icon v-if="item.children[0]?.meta?.icon"
            :icon-class="item.children[0]!.meta!.icon">
          </svg-icon>
          <template #title>
            <span v-if="item.children[0]?.meta?.title">{{ translateTitle(item.children[0]!.meta!.title) }}</span>
          </template>
        </el-menu-item>
      </router-link>

      <el-sub-menu v-else :index="calcIndex(item)" :key="calcIndex(item)">

        <template #title>
          <svg-icon v-if="item.meta?.icon" :icon-class="item.meta.icon"></svg-icon>
          <span v-if="item.meta?.title">{{ translateTitle(item.meta.title) }}</span>
        </template>

        <template v-for="child in getFilteredChildren(item.children!)">
          <sidebar-item :is-nest="true" class="nest-menu" v-if="child.children && child.children.length > 0"
            :routes="[child]" :key="child.path"></sidebar-item>

          <a v-else-if="child.path.startsWith('http')" :href="child.path" target="_blank" rel="noopener noreferrer"
            :aria-label="child.meta?.title ? translateTitle(child.meta.title) : undefined"
            :key="child.name || child.path">
            <el-menu-item :index="calcChildIndex(item, child)">
              <svg-icon v-if="child.meta?.icon" :icon-class="child.meta.icon"></svg-icon>
              <template #title>
                <span v-if="child.meta?.title">{{ translateTitle(child.meta.title) }}</span>
              </template>
            </el-menu-item>
          </a>

          <router-link v-else :to="calcChildIndex(item, child)" :key="'route-' + (child.name || child.path)">
            <el-menu-item :index="calcChildIndex(item, child)">
              <svg-icon v-if="child.meta?.icon" :icon-class="child.meta.icon"></svg-icon>
              <template #title>
                <span v-if="child.meta?.title">{{ translateTitle(child.meta.title) }}</span>
              </template>
            </el-menu-item>
          </router-link>
        </template>
      </el-sub-menu>

    </template>
  </div>
</template>
