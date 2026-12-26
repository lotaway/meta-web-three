import Layout from '@/views/layout/Layout.vue'
import type { RouteRecordExt } from '@/types/router'

export const platformRoutes: RouteRecordExt[] = [
{
    path: '/ai',
    component: Layout,
    redirect: '/ai/routing',
    name: 'ai',
    meta: { title: 'ai.title', icon: 'ai' },
    children: [
      {
        path: 'routing',
        name: 'aiRouting',
        component: () => import('@/views/ai/route-optimizer/index.vue'),
        meta: { title: 'ai.routing.title', icon: 'route' },
      },
      {
        path: 'forecasting',
        name: 'aiForecasting',
        component: () => import('@/views/ai/forecasting/index.vue'),
        meta: { title: 'ai.forecasting.title', icon: 'forecast' },
      },
    ],
  },
{
    path: '/blockchain',
    component: Layout,
    redirect: '/blockchain/traceability',
    name: 'blockchain',
    meta: { title: 'blockchain.title', icon: 'blockchain' },
    children: [
      {
        path: 'traceability',
        name: 'blockchainTraceability',
        component: () => import('@/views/blockchain/traceability/index.vue'),
        meta: { title: 'blockchain.traceability.title', icon: 'trace' },
      },
      {
        path: 'wallet',
        name: 'blockchainWallet',
        component: () => import('@/views/blockchain/wallet/index.vue'),
        meta: { title: 'blockchain.wallet.title', icon: 'wallet' },
      },
    ],
  },
{
    path: '/solana',
    component: Layout,
    redirect: '/solana/token',
    name: 'solana',
    meta: { title: 'solana.title', icon: 'blockchain' },
    children: [
      {
        path: 'token',
        name: 'solanaToken',
        component: () => import('@/views/solana/token/index.vue'),
        meta: { title: 'solana.token.title', icon: 'coin' },
      },
      {
        path: 'marketplace',
        name: 'solanaMarketplace',
        component: () => import('@/views/solana/marketplace/index.vue'),
        meta: { title: 'solana.marketplace.title', icon: 'shopping-cart' },
      },
      {
        path: 'marketplace/my-listings',
        name: 'solanaMyListings',
        component: () => import('@/views/solana/marketplace/my-listings.vue'),
        meta: { title: 'solana.marketplace.myListings', icon: 'list', hidden: true },
      },
      {
        path: 'activity',
        name: 'solanaActivity',
        component: () => import('@/views/solana/activity/index.vue'),
        meta: { title: 'solana.activity.title', icon: 'trophy' },
      },
      {
        path: 'activity/detail',
        name: 'solanaActivityDetail',
        component: () => import('@/views/solana/activity/detail.vue'),
        meta: { title: 'solana.activity.detail', hidden: true },
      },
      {
        path: 'commission',
        name: 'solanaCommission',
        component: () => import('@/views/solana/commission/index.vue'),
        meta: { title: 'solana.commission.title', icon: 'link' },
      },
    ],
  },
{
    path: '/bi',
    component: Layout,
    redirect: '/bi/dashboard',
    name: 'bi',
    meta: { title: 'bi.title', icon: 'data-analysis' },
    children: [
      {
        path: 'dashboard',
        name: 'biDashboard',
        component: () => import('@/views/bi/index.vue'),
        meta: { title: 'bi.dashboard', icon: 'bi-dashboard' },
      },
      {
        path: 'sales',
        name: 'biSales',
        component: () => import('@/views/bi/sales.vue'),
        meta: { title: 'bi.salesAnalysis', icon: 'bi-sales' },
      },
      {
        path: 'financial',
        name: 'biFinancial',
        component: () => import('@/views/bi/financial.vue'),
        meta: { title: 'bi.financialAnalysis', icon: 'bi-financial' },
      },
      {
        path: 'inventory',
        name: 'biInventory',
        component: () => import('@/views/bi/inventory.vue'),
        meta: { title: 'bi.inventoryAnalysis', icon: 'bi-inventory' },
      },
      {
        path: 'production',
        name: 'biProduction',
        component: () => import('@/views/bi/production.vue'),
        meta: { title: 'bi.productionAnalysis', icon: 'bi-production' },
      },
    ],
  },
{
    path: '/group-buying',
    component: Layout,
    redirect: '/group-buying/activities',
    name: 'groupBuying',
    meta: { title: 'groupBuying.title', icon: 'shopping-cart' },
    children: [
      {
        path: 'activities',
        name: 'groupBuyingActivities',
        component: () => import('@/views/group-buying/index.vue'),
        meta: { title: 'groupBuying.activities', icon: 'group-buying' },
      },
    ],
  },
{
    path: '/live',
    component: Layout,
    redirect: '/live/rooms',
    name: 'live',
    meta: { title: '直播管理', icon: 'video-camera' },
    children: [
      {
        path: 'rooms',
        name: 'liveRooms',
        component: () => import('@/views/live/index.vue'),
        meta: { title: '直播间管理', icon: 'live-room' },
      },
      {
        path: 'anchor',
        name: 'liveAnchor',
        component: () => import('@/views/live/anchor.vue'),
        meta: { title: '主播管理', icon: 'live-anchor' },
      },
      {
        path: 'product',
        name: 'liveProduct',
        component: () => import('@/views/live/product.vue'),
        meta: { title: '直播商品', icon: 'live-product' },
      },
      {
        path: 'order',
        name: 'liveOrder',
        component: () => import('@/views/live/order.vue'),
        meta: { title: '直播订单', icon: 'live-order' },
      },
      {
        path: 'comment',
        name: 'liveComment',
        component: () => import('@/views/live/comment.vue'),
        meta: { title: '直播评论', icon: 'live-comment' },
      },
    ],
  },
{
    path: '/mall-supplier',
    component: Layout,
    redirect: '/mall-supplier/list',
    name: 'mallSupplier',
    meta: { title: '供应商管理', icon: 'supplier' },
    children: [
      {
        path: 'list',
        name: 'mallSupplierList',
        component: () => import('@/views/mall-supplier/index.vue'),
        meta: { title: '供应商列表', icon: 'supplier-list' },
      },
    ],
  },
{
    path: '/payment',
    component: Layout,
    redirect: '/payment/index',
    name: 'payment',
    meta: { title: 'payment.title', icon: 'money' },
    children: [
      {
        path: 'index',
        name: 'paymentManage',
        component: () => import('@/views/payment/index.vue'),
        meta: { title: 'payment.order.list.title', icon: 'payment-list' },
      },
    ],
  },
{
    path: '/user',
    component: Layout,
    redirect: '/user/index',
    name: 'user',
    meta: { title: '用户管理', icon: 'user' },
    children: [
      {
        path: 'index',
        name: 'userManage',
        component: () => import('@/views/user/index.vue'),
        meta: { title: '用户列表', icon: 'user-list' },
      },
    ],
  },
{
    path: '/project',
    component: Layout,
    redirect: '/project/index',
    name: 'project',
    meta: { title: '项目管理', icon: 'project' },
    children: [
      {
        path: 'index',
        name: 'projectManage',
        component: () => import('@/views/project/index.vue'),
        meta: { title: '项目列表', icon: 'project-list' },
      },
    ],
  }
]
