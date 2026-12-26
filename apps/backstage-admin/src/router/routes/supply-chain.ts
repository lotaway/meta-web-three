import Layout from '@/views/layout/Layout.vue'
import type { RouteRecordExt } from '@/types/router'

export const supplyChainRoutes: RouteRecordExt[] = [
{
    path: '/cash',
    component: Layout,
    redirect: '/cash',
    name: 'cash',
    meta: { title: 'cash.title', icon: 'wallet' },
    children: [
      {
        path: '',
        name: 'cashDashboard',
        component: () => import('@/views/cash/index.vue'),
        meta: { title: 'cash.dashboard', icon: 'cash-dashboard' },
      },
      {
        path: 'plan',
        name: 'cashPlan',
        component: () => import('@/views/cash/plan/index.vue'),
        meta: { title: 'cash.plan.title', icon: 'cash-plan' },
      },
      {
        path: 'account',
        name: 'bankAccount',
        component: () => import('@/views/cash/account/index.vue'),
        meta: { title: 'cash.account.title', icon: 'bank-account' },
      },
      {
        path: 'transfer',
        name: 'cashTransfer',
        component: () => import('@/views/cash/transfer/index.vue'),
        meta: { title: 'cash.transfer.title', icon: 'cash-transfer' },
      },
      {
        path: 'reconciliation',
        name: 'bankReconciliation',
        component: () => import('@/views/cash/reconciliation/index.vue'),
        meta: { title: 'cash.reconciliation.title', icon: 'bank-reconciliation' },
      },
      {
        path: 'forecast',
        name: 'cashFlowForecast',
        component: () => import('@/views/cash/forecast/index.vue'),
        meta: { title: 'cash.forecast.title', icon: 'cash-forecast' },
      },
    ],
  },
{
    path: '/settlement',
    component: Layout,
    redirect: '/settlement/list',
    name: 'settlement',
    meta: { title: 'settlement.title', icon: 'money' },
    children: [
      {
        path: 'list',
        name: 'settlementList',
        component: () => import('@/views/settlement/index.vue'),
        meta: { title: 'settlement.list.title', icon: 'settlement-list' },
      },
    ],
  },
{
    path: '/inventory',
    component: Layout,
    redirect: '/inventory/alert',
    name: 'inventory',
    meta: { title: 'inventory.title', icon: 'inventory' },
    children: [
      {
        path: 'alert',
        name: 'inventoryAlert',
        component: () => import('@/views/inventory/inventory-alert/index.vue'),
        meta: { title: 'inventory.alert.title', icon: 'alert' },
      },
    ],
  },
{
    path: '/logistics',
    component: Layout,
    redirect: '/logistics/list',
    name: 'logistics',
    meta: { title: 'logistics.title', icon: 'truck' },
    children: [
      {
        path: 'list',
        name: 'logisticsList',
        component: () => import('@/views/logistics/index.vue'),
        meta: { title: 'logistics.list.title', icon: 'truck' },
      },
    ],
  },
{
    path: '/supplier',
    component: Layout,
    redirect: '/supplier/list',
    name: 'supplier',
    meta: { title: 'supplier.title', icon: 'supplier' },
    children: [
      {
        path: 'list',
        name: 'supplierList',
        component: () => import('@/views/supplier/index.vue'),
        meta: { title: 'supplier.list.title', icon: 'supplier' },
      },
    ],
  },
{
    path: '/rma',
    component: Layout,
    redirect: '/rma/list',
    name: 'rma',
    meta: { title: 'rma.title', icon: 'truck' },
    children: [
      {
        path: 'list',
        name: 'rmaList',
        component: () => import('@/views/rma/index.vue'),
        meta: { title: 'rma.list.title', icon: 'list' },
      },
    ],
  },
{
    path: '/dom',
    component: Layout,
    redirect: '/dom/list',
    name: 'dom',
    meta: { title: 'dom.title', icon: 'order' },
    children: [
      {
        path: 'list',
        name: 'domList',
        component: () => import('@/views/dom/index.vue'),
        meta: { title: 'dom.list.title', icon: 'list' },
      },
    ],
  },
{
    path: '/review',
    component: Layout,
    redirect: '/review/list',
    name: 'review',
    meta: { title: 'review.title', icon: 'comment' },
    children: [
      {
        path: 'list',
        name: 'reviewList',
        component: () => import('@/views/review/index.vue'),
        meta: { title: 'review.list.title', icon: 'comment' },
      },
    ],
  },
{
    path: '/tenant',
    component: Layout,
    redirect: '/tenant/list',
    name: 'tenantMgmt',
    meta: { title: 'Tenant Management', icon: 'user' },
    children: [
      {
        path: 'list',
        name: 'tenantList',
        component: () => import('@/views/tenant/index.vue'),
        meta: { title: 'Tenant List', icon: 'user' },
      },
    ],
  },
{
    path: '/hrm',
    component: Layout,
    redirect: '/hrm/employee',
    name: 'hrm',
    meta: { title: 'hrm.title', icon: 'user' },
    children: [
      {
        path: 'employee',
        name: 'hrmEmployee',
        component: () => import('@/views/hrm/index.vue'),
        meta: { title: 'hrm.employee.title', icon: 'user' },
      },
    ],
  }
]
