import { ref, onMounted, reactive, type TabPaneName } from 'vue'
import { ElMessage } from 'element-plus'
import {
  getKYCListAPI,
  reviewKYCAPI,
  getCryptoPriceListAPI,
  getExchangeOrderListAPI,
  getPaymentStatisticsAPI,
  type UserKYC,
  type UserKYCQueryParams,
  type CryptoPrice,
  type CryptoPriceQueryParams,
  type ExchangeOrder,
  type ExchangeOrderQueryParams,
  type PaymentStatistics
} from '@/apis/payment'
import { MESSAGE_DURATION_SHORT, DEFAULT_PAGE_SIZE } from '@/constants'
import { t } from '@/locales'

export const usePaymentManagement = () => {
const loading = ref(false)
const activeTab = ref('kyc')
const statistics = ref<PaymentStatistics>({
  totalKYC: 0,
  pendingKYC: 0,
  totalOrders: 0,
  completedOrders: 0,
  cryptoSymbols: 0
})


const kycQuery = reactive<UserKYCQueryParams>({
  pageNum: 1,
  pageSize: DEFAULT_PAGE_SIZE,
  userId: undefined,
  level: undefined,
  status: undefined
})

const kycList = ref<UserKYC[]>([])
const kycTotal = ref(0)


const cryptoQuery = reactive<CryptoPriceQueryParams>({
  pageNum: 1,
  pageSize: DEFAULT_PAGE_SIZE,
  symbol: '',
  baseCurrency: '',
  quoteCurrency: '',
  source: ''
})

const cryptoList = ref<CryptoPrice[]>([])
const cryptoTotal = ref(0)


const orderQuery = reactive<ExchangeOrderQueryParams>({
  pageNum: 1,
  pageSize: DEFAULT_PAGE_SIZE,
  userId: undefined,
  orderNo: '',
  status: undefined,
  orderType: undefined
})

const orderList = ref<ExchangeOrder[]>([])
const orderTotal = ref(0)


const reviewDialogVisible = ref(false)
const reviewForm = reactive({
  status: 'APPROVED',
  reviewerId: '',
  reviewNotes: ''
})
const reviewingId = ref<number | undefined>()


const kycLevelOptions = [
  { label: 'L0 - Basic', value: 'L0' },
  { label: 'L1 - Identity', value: 'L1' },
  { label: 'L2 - Advanced', value: 'L2' },
  { label: 'L3 - Enterprise', value: 'L3' }
]

const kycStatusOptions = [
  { label: 'Pending', value: 'PENDING' },
  { label: 'Approved', value: 'APPROVED' },
  { label: 'Rejected', value: 'REJECTED' },
  { label: 'Expired', value: 'EXPIRED' }
]

const orderStatusOptions = [
  { label: 'Pending', value: 'PENDING' },
  { label: 'Paid', value: 'PAID' },
  { label: 'Processing', value: 'PROCESSING' },
  { label: 'Completed', value: 'COMPLETED' },
  { label: 'Failed', value: 'FAILED' },
  { label: 'Expired', value: 'EXPIRED' },
  { label: 'Cancelled', value: 'CANCELLED' }
]

const orderTypeOptions = [
  { label: 'Buy Crypto', value: 'BUY_CRYPTO' },
  { label: 'Sell Crypto', value: 'SELL_CRYPTO' }
]

const getKYCStatusTagType = (status: string): 'success' | 'info' | 'danger' | 'warning' => {
  const map: Record<string, 'success' | 'info' | 'danger' | 'warning'> = {
    'PENDING': 'warning',
    'APPROVED': 'success',
    'REJECTED': 'danger',
    'EXPIRED': 'info'
  }
  return map[status] || 'info'
}

const getOrderStatusTagType = (status: string): 'success' | 'info' | 'danger' | 'warning' => {
  const map: Record<string, 'success' | 'info' | 'danger' | 'warning'> = {
    'PENDING': 'warning',
    'PAID': 'warning',
    'PROCESSING': 'warning',
    'COMPLETED': 'success',
    'FAILED': 'danger',
    'EXPIRED': 'info',
    'CANCELLED': 'info'
  }
  return map[status] || 'info'
}

const getOrderTypeTagType = (type: string): 'success' | 'info' | 'danger' | 'warning' => {
  return type === 'BUY_CRYPTO' ? 'success' : 'warning'
}


const loadStatistics = async () => {
  try {
    const res = await getPaymentStatisticsAPI()
    statistics.value = res.data
  } catch (error) {
    console.error('Failed to load statistics:', error)
  }
}


const getKYCList = async () => {
  loading.value = true
  try {
    const res = await getKYCListAPI(kycQuery)
    kycList.value = res.data.list
    kycTotal.value = res.data.total
  } catch (error) {
    console.error('Failed to load KYC list:', error)
  } finally {
    loading.value = false
  }
}


const getCryptoList = async () => {
  loading.value = true
  try {
    const res = await getCryptoPriceListAPI(cryptoQuery)
    cryptoList.value = res.data.list
    cryptoTotal.value = res.data.total
  } catch (error) {
    console.error('Failed to load crypto price list:', error)
  } finally {
    loading.value = false
  }
}


const getOrderList = async () => {
  loading.value = true
  try {
    const res = await getExchangeOrderListAPI(orderQuery)
    orderList.value = res.data.list
    orderTotal.value = res.data.total
  } catch (error) {
    console.error('Failed to load exchange order list:', error)
  } finally {
    loading.value = false
  }
}


const handleKYCSearch = () => {
  kycQuery.pageNum = 1
  getKYCList()
}


const handleKYCReset = () => {
  kycQuery.userId = undefined
  kycQuery.level = undefined
  kycQuery.status = undefined
  kycQuery.pageNum = 1
  getKYCList()
}


const handleCryptoSearch = () => {
  cryptoQuery.pageNum = 1
  getCryptoList()
}


const handleCryptoReset = () => {
  cryptoQuery.symbol = ''
  cryptoQuery.baseCurrency = ''
  cryptoQuery.quoteCurrency = ''
  cryptoQuery.source = ''
  cryptoQuery.pageNum = 1
  getCryptoList()
}


const handleOrderSearch = () => {
  orderQuery.pageNum = 1
  getOrderList()
}


const handleOrderReset = () => {
  orderQuery.userId = undefined
  orderQuery.orderNo = ''
  orderQuery.status = undefined
  orderQuery.orderType = undefined
  orderQuery.pageNum = 1
  getOrderList()
}


const handleReviewKYC = (row: UserKYC) => {
  reviewingId.value = row.id
  reviewForm.status = 'APPROVED'
  reviewForm.reviewerId = ''
  reviewForm.reviewNotes = ''
  reviewDialogVisible.value = true
}


const handleReviewSubmit = async () => {
  if (reviewingId.value === undefined) return
  try {
    await reviewKYCAPI(reviewingId.value, {
      status: reviewForm.status,
      reviewerId: reviewForm.reviewerId,
      reviewNotes: reviewForm.reviewNotes
    })
    ElMessage.success({ message: t('common.updateSuccess'), duration: MESSAGE_DURATION_SHORT })
    reviewDialogVisible.value = false
    getKYCList()
    loadStatistics()
  } catch (error) {
    console.error('Failed to review KYC:', error)
  }
}


const handleTabChange = (name: TabPaneName) => {
  activeTab.value = String(name)
  if (activeTab.value === 'kyc') {
    getKYCList()
  } else if (activeTab.value === 'crypto') {
    getCryptoList()
  } else if (activeTab.value === 'orders') {
    getOrderList()
  }
}


const handleKYCPageChange = (page: number) => {
  kycQuery.pageNum = page
  getKYCList()
}

const handleCryptoPageChange = (page: number) => {
  cryptoQuery.pageNum = page
  getCryptoList()
}

const handleOrderPageChange = (page: number) => {
  orderQuery.pageNum = page
  getOrderList()
}


const formatDateTime = (dateTime: string) => {
  if (!dateTime) return '-'
  return dateTime.slice(0, 19).replace('T', ' ')
}

const formatAmount = (amount: number, decimals = 2) => {
  if (amount === undefined || amount === null) return '-'
  return amount.toFixed(decimals)
}


onMounted(() => {
  loadStatistics()
  getKYCList()
})

  return {
    loading,
    activeTab,
    statistics,
    kycQuery,
    kycList,
    kycTotal,
    cryptoQuery,
    cryptoList,
    cryptoTotal,
    orderQuery,
    orderList,
    orderTotal,
    reviewDialogVisible,
    reviewForm,
    reviewingId,
    kycLevelOptions,
    kycStatusOptions,
    orderStatusOptions,
    orderTypeOptions,
    getKYCStatusTagType,
    getOrderStatusTagType,
    getOrderTypeTagType,
    loadStatistics,
    getKYCList,
    getCryptoList,
    getOrderList,
    handleKYCSearch,
    handleKYCReset,
    handleCryptoSearch,
    handleCryptoReset,
    handleOrderSearch,
    handleOrderReset,
    handleReviewKYC,
    handleReviewSubmit,
    handleTabChange,
    handleKYCPageChange,
    handleCryptoPageChange,
    handleOrderPageChange,
    formatDateTime,
    formatAmount
  }
}
