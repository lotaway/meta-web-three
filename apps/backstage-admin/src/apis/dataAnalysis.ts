import http from '@/utils/http'

export interface SalesStatisticsDTO {
  date: string
  orderCount: number
  productCount: number
  totalAmount: number
  orderAmount: number
  refundAmount: number
  newUserCount: number
  activeUserCount: number
}

export interface SalesTrendDTO {
  trendList: SalesStatisticsDTO[]
  totalOrders: number
  totalAmount: number
  totalNewUsers: number
  growthRate?: number
}

export interface CategorySalesDTO {
  category: string
  salesAmount: number
  orderCount: number
  proportion: number
}

export interface RegionDistributionDTO {
  region: string
  userCount: number
  proportion: number
}

export interface CategoryPreferenceDTO {
  category: string
  userCount: number
  proportion: number
}

export interface UserPortraitDTO {
  totalUsers: number
  newUsers: number
  activeUsers: number
  avgAge: number
  genderRatio: string
  regionDistribution: RegionDistributionDTO[]
  categoryPreference: CategoryPreferenceDTO[]
}

export interface UserProfileDTO {
  userId: number
  age: number
  gender: string
  region: string
  preference: string
  purchaseFrequency: number
  totalSpent: number
  orderCount: number
  categoryPreference: string
}

export interface InventoryAlertDTO {
  productId: string
  productName: string
  alertType: string
  currentStock: number
  threshold: number
}

export interface InventoryOverviewDTO {
  totalProducts: number
  totalStock: number
  lowStockCount: number
  overstockCount: number
  avgTurnoverRate: number
  alerts: InventoryAlertDTO[]
}

export interface InventoryAnalysisDTO {
  productId: string
  productName: string
  category: string
  currentStock: number
  safetyStock: number
  reorderPoint: number
  turnoverRate: number
  stockDays: number
  stockStatus: string
}

export function getSalesTrendAPI(startDate: string, endDate: string) {
  return http<SalesTrendDTO>({
    url: '/api/v1/analysis/sales/trend',
    method: 'get',
    params: { startDate, endDate }
  })
}

export function getDailySalesAPI(date: string) {
  return http<SalesStatisticsDTO>({
    url: '/api/v1/analysis/sales/daily',
    method: 'get',
    params: { date }
  })
}

export function getCategorySalesAPI(startDate: string, endDate: string) {
  return http<CategorySalesDTO[]>({
    url: '/api/v1/analysis/sales/category',
    method: 'get',
    params: { startDate, endDate }
  })
}

export function getUserPortraitAPI(startDate: string, endDate: string) {
  return http<UserPortraitDTO>({
    url: '/api/v1/analysis/user/portrait',
    method: 'get',
    params: { startDate, endDate }
  })
}

export function getUserProfileAPI(userId: number) {
  return http<UserProfileDTO>({
    url: `/api/v1/analysis/user/profile/${userId}`,
    method: 'get'
  })
}

export function getInventoryOverviewAPI() {
  return http<InventoryOverviewDTO>({
    url: '/api/v1/analysis/inventory/overview',
    method: 'get'
  })
}

export function getProductInventoryAPI(productId: string) {
  return http<InventoryAnalysisDTO>({
    url: `/api/v1/analysis/inventory/product/${productId}`,
    method: 'get'
  })
}

export function getLowStockProductsAPI() {
  return http<InventoryAnalysisDTO[]>({
    url: '/api/v1/analysis/inventory/low-stock',
    method: 'get'
  })
}

export function getOverstockProductsAPI() {
  return http<InventoryAnalysisDTO[]>({
    url: '/api/v1/analysis/inventory/overstock',
    method: 'get'
  })
}

export interface HotProductDTO {
  productId: string
  productName: string
  salesCount: number
  salesAmount: number
}

export interface SalesByHourDTO {
  hour: number
  sales: number
  orders: number
}

export interface RealTimeDashboardDTO {
  todaySales: number
  todayOrders: number
  todayVisitors: number
  conversionRate: number
  todayProfit: number
  pendingOrders: number
  lowStockAlerts: number
  pendingPayments: number
  hotProducts: HotProductDTO[]
  salesByHour: SalesByHourDTO[]
  orderStatusDistribution: Record<string, number>
  categorySalesDistribution: Record<string, number>
  weekOverWeekGrowth: number
  monthOverMonthGrowth: number
}

export function getRealTimeDashboardAPI() {
  return http<RealTimeDashboardDTO>({
    url: '/api/v1/analysis/dashboard/realtime',
    method: 'get'
  })
}
