import Layout from '@/views/layout/Layout.vue'
import type { RouteRecordExt } from '@/types/router'

export const operationsRoutes: RouteRecordExt[] = [
{
    path: '/data-analysis',
    component: Layout,
    redirect: '/data-analysis/index',
    name: 'dataAnalysis',
    meta: { title: '数据分析', icon: 'data-analysis' },
    children: [
      {
        path: 'index',
        name: 'dataAnalysisManage',
        component: () => import('@/views/data-analysis/index.vue'),
        meta: { title: '数据看板', icon: 'data-dashboard' },
      },
    ],
  },
{
    path: '/message',
    component: Layout,
    redirect: '/message/index',
    name: 'message',
    meta: { title: '消息管理', icon: 'message' },
    children: [
      {
        path: 'index',
        name: 'messageManage',
        component: () => import('@/views/message/index.vue'),
        meta: { title: '通知列表', icon: 'message-list' },
      },
    ],
  },
{
    path: '/social',
    component: Layout,
    redirect: '/social/index',
    name: 'social',
    meta: { title: '社交电商', icon: 'social' },
    children: [
      {
        path: 'index',
        name: 'socialManage',
        component: () => import('@/views/social/index.vue'),
        meta: { title: '社交电商管理', icon: 'social-commerce' },
      },
    ],
  },
{
    path: '/user-action',
    component: Layout,
    redirect: '/user-action/index',
    name: 'userAction',
    meta: { title: '用户行为分析', icon: 'analysis' },
    children: [
      {
        path: 'index',
        name: 'userActionManage',
        component: () => import('@/views/user-action/index.vue'),
        meta: { title: '行为分析', icon: 'user-action' },
      },
    ],
  },
{
    path: '/procurement',
    component: Layout,
    redirect: '/procurement/index',
    name: 'procurement',
    meta: { title: '采购管理', icon: 'shopping-cart' },
    children: [
      {
        path: 'index',
        name: 'procurementManage',
        component: () => import('@/views/procurement/index.vue'),
        meta: { title: '采购单列表', icon: 'procurement-list' },
      },
    ],
  },
{
    path: '/warehouse',
    component: Layout,
    redirect: '/warehouse/index',
    name: 'warehouse',
    meta: { title: 'warehouse.warehouseManagement', icon: 'inventory' },
    children: [
      {
        path: 'index',
        name: 'warehouseManage',
        component: () => import('@/views/warehouse/index.vue'),
        meta: { title: 'warehouse.warehouseManagement', icon: 'warehouse' },
      },
    ],
  },
{
    path: '/invoice',
    component: Layout,
    redirect: '/invoice/index',
    name: 'invoice',
    meta: { title: '发票管理', icon: 'document' },
    children: [
      {
        path: 'index',
        name: 'invoiceManage',
        component: () => import('@/views/invoice/index.vue'),
        meta: { title: '发票列表', icon: 'invoice-list' },
      },
    ],
  },
{
    path: '/commission',
    component: Layout,
    redirect: '/commission/index',
    name: 'commission',
    meta: { title: '佣金管理', icon: 'money' },
    children: [
      {
        path: 'index',
        name: 'commissionManage',
        component: () => import('@/views/commission/index.vue'),
        meta: { title: '佣金记录', icon: 'commission-list' },
      },
    ],
  },
{
    path: '/media',
    component: Layout,
    redirect: '/media/index',
    name: 'media',
    meta: { title: '媒体管理', icon: 'picture' },
    children: [
      {
        path: 'index',
        name: 'mediaManage',
        component: () => import('@/views/media/index.vue'),
        meta: { title: '用户存储', icon: 'media-storage' },
      },
    ],
  },
{
    path: '/developer-portal',
    component: Layout,
    redirect: '/developer-portal/index',
    name: 'developerPortal',
    meta: { title: '开发者门户', icon: 'developer' },
    children: [
      {
        path: 'index',
        name: 'developerPortalManage',
        component: () => import('@/views/developer-portal/index.vue'),
        meta: { title: '开发者管理', icon: 'developer-portal' },
      },
    ],
  }
]
