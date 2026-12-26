import { createRouter, createWebHashHistory } from 'vue-router'
import Layout from '@/views/layout/Layout.vue'
import type { RouteRecordExt } from '@/types/router'

export const constantRouterMap: RouteRecordExt[] = [
  { path: '/404', component: () => import('@/views/normal/404/index.vue'), hidden: true },
  { path: '/login', component: () => import('@/views/normal/login/index.vue'), hidden: true },
  { path: '/register', component: () => import('@/views/normal/register/index.vue'), hidden: true },
  {
    path: '',
    component: Layout,
    redirect: '/home',
    meta: { title: '首页', icon: 'home' },
    children: [
      {
        path: 'home',
        name: 'home',
        component: () => import('@/views/home/index.vue'),
        meta: { title: '首页', icon: 'dashboard' },
      },

    ],
  },
]
import { commerceRoutes } from './routes/commerce'
import { manufacturingRoutes } from './routes/manufacturing'
import { supplyChainRoutes } from './routes/supply-chain'
import { platformRoutes } from './routes/platform'
import { operationsRoutes } from './routes/operations'
import { businessRoutes } from './routes/business'

export const asyncRouterMap: RouteRecordExt[] = [
  ...commerceRoutes,
  ...manufacturingRoutes,
  ...supplyChainRoutes,
  ...platformRoutes,
  ...operationsRoutes,
  ...businessRoutes
]

const router = createRouter({
  history: createWebHashHistory(),
  routes: constantRouterMap,
})

export default router
