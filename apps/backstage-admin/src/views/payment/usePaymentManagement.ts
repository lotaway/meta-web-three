import { computed, ref, onMounted, reactive } from 'vue'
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

type TabPaneName = string | number

function createPaymentViewState() {
  return { loading: ref(false), activeTab: ref('kyc'), statistics: ref<PaymentStatistics>({
    totalKYC: 0, pendingKYC: 0, totalOrders: 0, completedOrders: 0, cryptoSymbols: 0
  }) }
}

function createPaymentKycState() {
  return {
    kycQuery: reactive<UserKYCQueryParams>({ pageNum: 1, pageSize: DEFAULT_PAGE_SIZE, userId: undefined, level: undefined, status: undefined }),
    kycList: ref<UserKYC[]>([]),
    kycTotal: ref(0)
  }
}

function createPaymentCryptoState() {
  return {
    cryptoQuery: reactive<CryptoPriceQueryParams>({ pageNum: 1, pageSize: DEFAULT_PAGE_SIZE, symbol: '', baseCurrency: '', quoteCurrency: '', source: '' }),
    cryptoList: ref<CryptoPrice[]>([]),
    cryptoTotal: ref(0)
  }
}

function createPaymentOrderState() {
  return {
    orderQuery: reactive<ExchangeOrderQueryParams>({ pageNum: 1, pageSize: DEFAULT_PAGE_SIZE, userId: undefined, orderNo: '', status: undefined, orderType: undefined }),
    orderList: ref<ExchangeOrder[]>([]),
    orderTotal: ref(0)
  }
}

function createPaymentReviewState() {
  return {
    reviewDialogVisible: ref(false),
    reviewForm: reactive({ status: 'APPROVED', reviewerId: '', reviewNotes: '' }),
    reviewingId: ref<number | undefined>()
  }
}

function createKycOptions() {
  return {
    kycLevelOptions: computed(() => [
      { label: t('paymentMessages.kycLevelL0'), value: 'L0' },
      { label: t('paymentMessages.kycLevelL1'), value: 'L1' },
      { label: t('paymentMessages.kycLevelL2'), value: 'L2' },
      { label: t('paymentMessages.kycLevelL3'), value: 'L3' }
    ]),
    kycStatusOptions: computed(() => [
      { label: t('paymentMessages.kycStatusPending'), value: 'PENDING' },
      { label: t('paymentMessages.kycStatusApproved'), value: 'APPROVED' },
      { label: t('paymentMessages.kycStatusRejected'), value: 'REJECTED' },
      { label: t('paymentMessages.kycStatusExpired'), value: 'EXPIRED' }
    ])
  }
}

function createOrderOptions() {
  return {
    orderStatusOptions: computed(() => [
      { label: t('paymentMessages.orderStatusPending'), value: 'PENDING' },
      { label: t('paymentMessages.orderStatusPaid'), value: 'PAID' },
      { label: t('paymentMessages.orderStatusProcessing'), value: 'PROCESSING' },
      { label: t('paymentMessages.orderStatusCompleted'), value: 'COMPLETED' },
      { label: t('paymentMessages.orderStatusFailed'), value: 'FAILED' },
      { label: t('paymentMessages.orderStatusExpired'), value: 'EXPIRED' },
      { label: t('paymentMessages.orderStatusCancelled'), value: 'CANCELLED' }
    ]),
    orderTypeOptions: computed(() => [
      { label: t('paymentMessages.orderTypeBuyCrypto'), value: 'BUY_CRYPTO' },
      { label: t('paymentMessages.orderTypeSellCrypto'), value: 'SELL_CRYPTO' }
    ])
  }
}

function createPaymentOptions() {
  return { ...createKycOptions(), ...createOrderOptions() }
}

function createPaymentState() {
  return {
    ...createPaymentViewState(),
    ...createPaymentKycState(),
    ...createPaymentCryptoState(),
    ...createPaymentOrderState(),
    ...createPaymentReviewState(),
    ...createPaymentOptions()
  }
}

type PaymentState = ReturnType<typeof createPaymentState>

async function loadPaymentStatistics(state: PaymentState) {
  try {
    const response = await getPaymentStatisticsAPI()
    state.statistics.value = response.data
  } catch (error: unknown) {
    console.error('Failed to load payment statistics:', error)
    ElMessage.error(t('paymentMessages.loadStatisticsFailed'))
  }
}

async function loadKYCList(state: PaymentState) {
  state.loading.value = true
  try {
    const response = await getKYCListAPI(state.kycQuery)
    state.kycList.value = response.data.list
    state.kycTotal.value = response.data.total
  } catch (error: unknown) {
    console.error('Failed to load KYC list:', error)
    ElMessage.error(t('paymentMessages.loadKycFailed'))
  } finally {
    state.loading.value = false
  }
}

async function loadCryptoList(state: PaymentState) {
  state.loading.value = true
  try {
    const response = await getCryptoPriceListAPI(state.cryptoQuery)
    state.cryptoList.value = response.data.list
    state.cryptoTotal.value = response.data.total
  } catch (error: unknown) {
    console.error('Failed to load crypto price list:', error)
    ElMessage.error(t('paymentMessages.loadCryptoFailed'))
  } finally {
    state.loading.value = false
  }
}

async function loadExchangeOrderList(state: PaymentState) {
  state.loading.value = true
  try {
    const response = await getExchangeOrderListAPI(state.orderQuery)
    state.orderList.value = response.data.list
    state.orderTotal.value = response.data.total
  } catch (error: unknown) {
    console.error('Failed to load exchange order list:', error)
    ElMessage.error(t('paymentMessages.loadOrdersFailed'))
  } finally {
    state.loading.value = false
  }
}

function createPaymentLoaders(state: PaymentState) {
  return {
    loadStatistics: () => loadPaymentStatistics(state),
    getKYCList: () => loadKYCList(state),
    getCryptoList: () => loadCryptoList(state),
    getOrderList: () => loadExchangeOrderList(state)
  }
}

type PaymentLoaders = ReturnType<typeof createPaymentLoaders>

function createKYCQueryActions(state: PaymentState, loaders: PaymentLoaders) {
  const handleKYCSearch = () => { state.kycQuery.pageNum = 1; void loaders.getKYCList() }
  const handleKYCReset = () => {
    state.kycQuery.userId = undefined
    state.kycQuery.level = undefined
    state.kycQuery.status = undefined
    state.kycQuery.pageNum = 1
    void loaders.getKYCList()
  }
  const handleKYCPageChange = (page: number) => { state.kycQuery.pageNum = page; void loaders.getKYCList() }
  return { handleKYCSearch, handleKYCReset, handleKYCPageChange }
}

function createCryptoQueryActions(state: PaymentState, loaders: PaymentLoaders) {
  const handleCryptoSearch = () => { state.cryptoQuery.pageNum = 1; void loaders.getCryptoList() }
  const handleCryptoReset = () => {
    state.cryptoQuery.symbol = ''
    state.cryptoQuery.baseCurrency = ''
    state.cryptoQuery.quoteCurrency = ''
    state.cryptoQuery.source = ''
    state.cryptoQuery.pageNum = 1
    void loaders.getCryptoList()
  }
  const handleCryptoPageChange = (page: number) => { state.cryptoQuery.pageNum = page; void loaders.getCryptoList() }
  return { handleCryptoSearch, handleCryptoReset, handleCryptoPageChange }
}

function createOrderQueryActions(state: PaymentState, loaders: PaymentLoaders) {
  const handleOrderSearch = () => { state.orderQuery.pageNum = 1; void loaders.getOrderList() }
  const handleOrderReset = () => {
    state.orderQuery.userId = undefined
    state.orderQuery.orderNo = ''
    state.orderQuery.status = undefined
    state.orderQuery.orderType = undefined
    state.orderQuery.pageNum = 1
    void loaders.getOrderList()
  }
  const handleOrderPageChange = (page: number) => { state.orderQuery.pageNum = page; void loaders.getOrderList() }
  return { handleOrderSearch, handleOrderReset, handleOrderPageChange }
}

function createPaymentTabActions(state: PaymentState, loaders: PaymentLoaders) {
  const handleTabChange = (name: TabPaneName) => {
    state.activeTab.value = String(name)
    if (state.activeTab.value === 'kyc') void loaders.getKYCList()
    if (state.activeTab.value === 'crypto') void loaders.getCryptoList()
    if (state.activeTab.value === 'orders') void loaders.getOrderList()
  }
  return { handleTabChange }
}

async function submitKYCReview(state: PaymentState, loaders: PaymentLoaders) {
  if (state.reviewingId.value === undefined) return
  try {
    await reviewKYCAPI(state.reviewingId.value, {
      status: state.reviewForm.status, reviewerId: state.reviewForm.reviewerId, reviewNotes: state.reviewForm.reviewNotes
    })
    ElMessage.success({ message: t('common.updateSuccess'), duration: MESSAGE_DURATION_SHORT })
    state.reviewDialogVisible.value = false
    void loaders.getKYCList()
    void loaders.loadStatistics()
  } catch (error: unknown) {
    console.error('Failed to review KYC:', error)
    ElMessage.error(t('paymentMessages.reviewFailed'))
  }
}

function createPaymentReviewActions(state: PaymentState, loaders: PaymentLoaders) {
  const handleReviewKYC = (row: UserKYC) => {
    state.reviewingId.value = row.id
    state.reviewForm.status = 'APPROVED'
    state.reviewForm.reviewerId = ''
    state.reviewForm.reviewNotes = ''
    state.reviewDialogVisible.value = true
  }
  const handleReviewSubmit = () => submitKYCReview(state, loaders)
  return { handleReviewKYC, handleReviewSubmit }
}

function createPaymentDisplayActions() {
  const getKYCStatusTagType = (status: string): 'success' | 'info' | 'danger' | 'warning' => {
    const statusMap: Record<string, 'success' | 'info' | 'danger' | 'warning'> = {
      PENDING: 'warning', APPROVED: 'success', REJECTED: 'danger', EXPIRED: 'info'
    }
    return statusMap[status] || 'info'
  }
  const getOrderStatusTagType = (status: string): 'success' | 'info' | 'danger' | 'warning' => {
    const statusMap: Record<string, 'success' | 'info' | 'danger' | 'warning'> = {
      PENDING: 'warning', PAID: 'warning', PROCESSING: 'warning', COMPLETED: 'success',
      FAILED: 'danger', EXPIRED: 'info', CANCELLED: 'info'
    }
    return statusMap[status] || 'info'
  }
  const getOrderTypeTagType = (type: string): 'success' | 'info' | 'danger' | 'warning' => type === 'BUY_CRYPTO' ? 'success' : 'warning'
  const formatDateTime = (dateTime: string) => !dateTime ? '-' : dateTime.slice(0, 19).replace('T', ' ')
  const formatAmount = (amount: number, decimals = 2) => amount == null ? '-' : amount.toFixed(decimals)
  return { getKYCStatusTagType, getOrderStatusTagType, getOrderTypeTagType, formatDateTime, formatAmount }
}

export const usePaymentManagement = () => {
  const state = createPaymentState()
  const loaders = createPaymentLoaders(state)
  const queryActions = {
    ...createKYCQueryActions(state, loaders),
    ...createCryptoQueryActions(state, loaders),
    ...createOrderQueryActions(state, loaders),
    ...createPaymentTabActions(state, loaders)
  }
  const reviewActions = createPaymentReviewActions(state, loaders)
  const displayActions = createPaymentDisplayActions()
  onMounted(() => {
    void loaders.loadStatistics()
    void loaders.getKYCList()
  })
  return { ...state, ...loaders, ...queryActions, ...reviewActions, ...displayActions }
}
