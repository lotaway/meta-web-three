import Layout from '@/views/layout/Layout.vue'
import type { RouteRecordExt } from '@/types/router'

export const businessRoutes: RouteRecordExt[] = [
{
    path: '/finance',
    component: Layout,
    redirect: '/finance/index',
    name: 'finance',
    meta: { title: '财务管理', icon: 'money' },
    children: [
      {
        path: 'index',
        name: 'financeManage',
        component: () => import('@/views/finance/index.vue'),
        meta: { title: '财务总览', icon: 'finance-dashboard' },
      },
    ],
  },
{
    path: '/budget',
    component: Layout,
    redirect: '/budget/index',
    name: 'budget',
    meta: { title: '预算管理', icon: 'money' },
    children: [
      {
        path: 'index',
        name: 'budgetManage',
        component: () => import('@/views/budget/index.vue'),
        meta: { title: '预算列表', icon: 'budget-list' },
      },
    ],
  },
{
    path: '/asset',
    component: Layout,
    redirect: '/asset/card',
    name: 'asset',
    meta: { title: '资产管理', icon: 'product' },
    children: [
      {
        path: 'card',
        name: 'assetCard',
        component: () => import('@/views/asset/card/index.vue'),
        meta: { title: '资产卡片', icon: 'asset-card' },
      },
      {
        path: 'depreciation',
        name: 'assetDepreciation',
        component: () => import('@/views/asset/depreciation/index.vue'),
        meta: { title: '折旧管理', icon: 'asset-depreciation' },
      },
      {
        path: 'disposal',
        name: 'assetDisposal',
        component: () => import('@/views/asset/disposal/index.vue'),
        meta: { title: '资产处置', icon: 'asset-disposal' },
      },
      {
        path: 'inventory',
        name: 'assetInventory',
        component: () => import('@/views/asset/inventory/index.vue'),
        meta: { title: '资产盘点', icon: 'asset-inventory' },
      },
    ],
  },
{
    path: '/production',
    component: Layout,
    redirect: '/production/index',
    name: 'production',
    meta: { title: '生产管理', icon: 'mes' },
    children: [
      {
        path: 'index',
        name: 'productionManage',
        component: () => import('@/views/production/index.vue'),
        meta: { title: '生产工单', icon: 'production-order' },
      },
    ],
  },
{
    path: '/ai-warehouse',
    component: Layout,
    redirect: '/ai-warehouse/index',
    name: 'aiWarehouse',
    meta: { title: 'AI仓库管理', icon: 'ai' },
    children: [
      {
        path: 'index',
        name: 'aiWarehouseManage',
        component: () => import('@/views/ai-warehouse/index.vue'),
        meta: { title: 'AI仓库总览', icon: 'ai-warehouse' },
      },
    ],
  },
{
    path: '/digital-twin',
    component: Layout,
    redirect: '/digital-twin/index',
    name: 'digitalTwin',
    meta: { title: '数字孪生管理', icon: 'monitor' },
    children: [
      {
        path: 'index',
        name: 'digitalTwinManage',
        component: () => import('@/views/digital-twin/index.vue'),
        meta: { title: '数字孪生总览', icon: 'digital-twin' },
      },
    ],
  },
{
    path: '/crm',
    component: Layout,
    redirect: '/crm/dashboard',
    name: 'crm',
    meta: { title: 'crm.title', icon: 'user' },
    children: [
      {
        path: 'dashboard',
        name: 'crmDashboard',
        component: () => import('@/views/crm/index.vue'),
        meta: { title: 'crm.dashboard.title', icon: 'crm-dashboard' },
      },
      {
        path: 'leads',
        name: 'crmLeads',
        component: () => import('@/views/crm/leads/index.vue'),
        meta: { title: 'crm.lead.title', icon: 'crm-leads' },
      },
      {
        path: 'opportunities',
        name: 'crmOpportunities',
        component: () => import('@/views/crm/opportunities/index.vue'),
        meta: { title: 'crm.opportunity.title', icon: 'crm-opportunity' },
      },
      {
        path: 'tickets',
        name: 'crmTickets',
        component: () => import('@/views/crm/tickets/index.vue'),
        meta: { title: 'crm.ticket.title', icon: 'crm-ticket' },
      },
      {
        path: 'campaigns',
        name: 'crmCampaigns',
        component: () => import('@/views/crm/campaigns/index.vue'),
        meta: { title: 'crm.campaign.title', icon: 'crm-campaign' },
      },
      {
        path: 'contacts',
        name: 'crmContacts',
        component: () => import('@/views/crm/contacts/index.vue'),
        meta: { title: 'crm.contact.title', icon: 'crm-contact' },
      },
    ],
  }
]
