import { computed, onBeforeUnmount, onMounted, reactive, ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import type { FormInstance, FormRules } from 'element-plus'
import {
  getGroupBuyActivityListAPI,
  getGroupBuyStatisticsAPI,
  createGroupBuyActivityAPI,
  updateGroupBuyActivityAPI,
  deleteGroupBuyActivityAPI,
  getGroupBuyTeamListAPI,
  getGroupBuyOrderListAPI,
  type GroupBuyActivity,
  type GroupBuyTeam,
  type GroupBuyOrder,
  type GroupBuyTeamQueryParams,
  type GroupBuyOrderQueryParams,
  type GroupBuyActivityQueryParams,
  type CreateGroupBuyActivityParams,
  type GroupBuyStatistics
} from '@/apis/groupBuying'
import { DEFAULT_PAGE_SIZE } from '@/constants'

export const useGroupBuyingManagement = () => {
const { t } = useI18n()
const loading = ref(false)
const statisticsLoading = ref(false)
const dialogLoading = ref(false)
const actionLoadingId = ref<number | null>(null)
const activeTab = ref('activities')
const statistics = ref<GroupBuyStatistics>({
  totalActivities: 0,
  activeActivities: 0,
  totalTeams: 0,
  successTeams: 0,
  totalOrders: 0
})
const query = reactive<GroupBuyActivityQueryParams>({
  pageNum: 1,
  pageSize: DEFAULT_PAGE_SIZE,
  activityName: '',
  productId: undefined,
  status: undefined
})
const activityList = ref<GroupBuyActivity[]>([])
const activityTotal = ref(0)
const teamQuery = reactive<GroupBuyTeamQueryParams>({ pageNum: 1, pageSize: DEFAULT_PAGE_SIZE })
const teamList = ref<GroupBuyTeam[]>([])
const teamTotal = ref(0)
const teamLoading = ref(false)
const orderQuery = reactive<GroupBuyOrderQueryParams>({ pageNum: 1, pageSize: DEFAULT_PAGE_SIZE })
const orderList = ref<GroupBuyOrder[]>([])
const orderTotal = ref(0)
const orderLoading = ref(false)
const dialogVisible = ref(false)
const dialogTitle = ref('')
const activityForm = reactive<CreateGroupBuyActivityParams>({
  activityName: '',
  productId: 0,
  productName: '',
  singlePrice: 0,
  groupPrice: 0,
  requiredQuantity: 2,
  validityHours: 24,
  startTime: '',
  endTime: '',
  status: 1
})
const activityFormRef = ref<FormInstance>()
const editingId = ref<number | null>(null)
const statusOptions = computed(() => [
  { label: t('groupBuying.statusActive'), value: 1 },
  { label: t('groupBuying.statusInactive'), value: 0 }
])
const activityRules = computed<FormRules>(() => ({
  activityName: [{ required: true, message: t('groupBuying.activityNameRequired'), trigger: 'blur' }],
  productId: [{ required: true, message: t('groupBuying.productIdRequired'), trigger: 'blur' }],
  productName: [{ required: true, message: t('groupBuying.productNameRequired'), trigger: 'blur' }],
  singlePrice: [{ required: true, message: t('groupBuying.singlePriceRequired'), trigger: 'blur' }],
  groupPrice: [{ required: true, message: t('groupBuying.groupPriceRequired'), trigger: 'blur' }],
  requiredQuantity: [{ required: true, message: t('groupBuying.requiredQuantityRequired'), trigger: 'blur' }],
  validityHours: [{ required: true, message: t('groupBuying.validityHoursRequired'), trigger: 'blur' }],
  startTime: [{ required: true, message: t('groupBuying.startTimeRequired'), trigger: 'change' }],
  endTime: [{ required: true, message: t('groupBuying.endTimeRequired'), trigger: 'change' }]
}))

let disposed = false
let listRequestId = 0
let statisticsRequestId = 0
let teamRequestId = 0
let orderRequestId = 0

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
  statisticsRequestId += 1
  teamRequestId += 1
  orderRequestId += 1
})

const isValidId = (id: unknown): id is number =>
  typeof id === 'number' && Number.isSafeInteger(id) && id > 0

const isDismissed = (error: unknown) => error === 'cancel' || error === 'close'

const formatLocalDateTime = (date: Date) => {
  const local = new Date(date.getTime() - date.getTimezoneOffset() * 60000)
  return local.toISOString().slice(0, 19)
}

const parseLocalDateTime = (value: string) => {
  if (!value) return ''
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? '' : formatLocalDateTime(date)
}

const loadStatistics = async () => {
  const requestId = ++statisticsRequestId
  statisticsLoading.value = true
  try {
    const response = await getGroupBuyStatisticsAPI()
    if (disposed || requestId !== statisticsRequestId) return
    statistics.value = response.data
  } catch (error: unknown) {
    if (disposed || requestId !== statisticsRequestId) return
    console.error('Failed to load group-buy statistics:', error)
    ElMessage.error(t('groupBuying.loadStatisticsFailed'))
  } finally {
    if (!disposed && requestId === statisticsRequestId) statisticsLoading.value = false
  }
}

const getActivityList = async () => {
  const requestId = ++listRequestId
  const params = { ...query }
  loading.value = true
  try {
    const response = await getGroupBuyActivityListAPI(params)
    if (disposed || requestId !== listRequestId) return
    activityList.value = response.data.list ?? []
    activityTotal.value = response.data.total ?? 0
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load group-buy activities:', error)
    ElMessage.error(t('groupBuying.loadActivitiesFailed'))
  } finally {
    if (!disposed && requestId === listRequestId) loading.value = false
  }
}

const getTeamList = async () => {
  const requestId = ++teamRequestId
  teamLoading.value = true
  try {
    const response = await getGroupBuyTeamListAPI({ ...teamQuery })
    if (disposed || requestId !== teamRequestId) return
    teamList.value = response.data.list ?? []
    teamTotal.value = response.data.total ?? 0
  } catch (error: unknown) {
    if (disposed || requestId !== teamRequestId) return
    console.error('Failed to load group-buy teams:', error)
    ElMessage.error(t('groupBuying.loadTeamsFailed'))
  } finally {
    if (!disposed && requestId === teamRequestId) teamLoading.value = false
  }
}

const getOrderList = async () => {
  const requestId = ++orderRequestId
  orderLoading.value = true
  try {
    const response = await getGroupBuyOrderListAPI({ ...orderQuery })
    if (disposed || requestId !== orderRequestId) return
    orderList.value = response.data.list ?? []
    orderTotal.value = response.data.total ?? 0
  } catch (error: unknown) {
    if (disposed || requestId !== orderRequestId) return
    console.error('Failed to load group-buy orders:', error)
    ElMessage.error(t('groupBuying.loadOrdersFailed'))
  } finally {
    if (!disposed && requestId === orderRequestId) orderLoading.value = false
  }
}

const handleTeamPageChange = (page: number) => {
  teamQuery.pageNum = page
  getTeamList()
}

const handleTeamSizeChange = (size: number) => {
  teamQuery.pageNum = 1
  teamQuery.pageSize = size
  getTeamList()
}

const handleOrderPageChange = (page: number) => {
  orderQuery.pageNum = page
  getOrderList()
}

const handleOrderSizeChange = (size: number) => {
  orderQuery.pageNum = 1
  orderQuery.pageSize = size
  getOrderList()
}

const handleSearch = () => {
  query.pageNum = 1
  getActivityList()
}

const handleReset = () => {
  query.activityName = ''
  query.productId = undefined
  query.status = undefined
  query.pageNum = 1
  getActivityList()
}

const handlePageChange = (page: number) => {
  query.pageNum = page
  getActivityList()
}

const handleSizeChange = (size: number) => {
  query.pageNum = 1
  query.pageSize = size
  getActivityList()
}

const resetActivityForm = () => {
  Object.assign(activityForm, {
    activityName: '',
    productId: 0,
    productName: '',
    singlePrice: 0,
    groupPrice: 0,
    requiredQuantity: 2,
    validityHours: 24,
    startTime: formatLocalDateTime(new Date()),
    endTime: formatLocalDateTime(new Date(Date.now() + 7 * 24 * 60 * 60 * 1000)),
    status: 1
  })
}

const handleAdd = () => {
  dialogTitle.value = t('groupBuying.addActivity')
  editingId.value = null
  resetActivityForm()
  dialogVisible.value = true
}

const handleEdit = (row: GroupBuyActivity) => {
  if (!isValidId(row.id)) {
    ElMessage.warning(t('groupBuying.invalidActivityId'))
    return
  }
  dialogTitle.value = t('groupBuying.editActivity')
  editingId.value = row.id
  Object.assign(activityForm, {
    activityName: row.activityName,
    productId: row.productId,
    productName: row.productName,
    singlePrice: row.singlePrice,
    groupPrice: row.groupPrice,
    requiredQuantity: row.requiredQuantity,
    validityHours: row.validityHours,
    startTime: parseLocalDateTime(row.startTime),
    endTime: parseLocalDateTime(row.endTime),
    status: row.status
  })
  dialogVisible.value = true
}

const validateActivityForm = () => {
  if (!activityForm.activityName.trim() || !activityForm.productName.trim()) {
    ElMessage.warning(t('groupBuying.fillRequiredFields'))
    return false
  }
  if (!isValidId(activityForm.productId)) {
    ElMessage.warning(t('groupBuying.invalidProductId'))
    return false
  }
  if (
    !Number.isFinite(activityForm.singlePrice) ||
    activityForm.singlePrice <= 0 ||
    !Number.isFinite(activityForm.groupPrice) ||
    activityForm.groupPrice <= 0 ||
    activityForm.groupPrice >= activityForm.singlePrice
  ) {
    ElMessage.warning(t('groupBuying.invalidPriceRange'))
    return false
  }
  if (!Number.isSafeInteger(activityForm.requiredQuantity) || activityForm.requiredQuantity < 2 || activityForm.requiredQuantity > 100) {
    ElMessage.warning(t('groupBuying.invalidRequiredQuantity'))
    return false
  }
  if (!Number.isSafeInteger(activityForm.validityHours) || activityForm.validityHours < 1 || activityForm.validityHours > 168) {
    ElMessage.warning(t('groupBuying.invalidValidityHours'))
    return false
  }
  const startTime = new Date(activityForm.startTime).getTime()
  const endTime = new Date(activityForm.endTime).getTime()
  if (!Number.isFinite(startTime) || !Number.isFinite(endTime) || endTime <= startTime) {
    ElMessage.warning(t('groupBuying.invalidTimeRange'))
    return false
  }
  return true
}

const buildActivityPayload = (): CreateGroupBuyActivityParams => ({
  ...activityForm,
  activityName: activityForm.activityName.trim(),
  productName: activityForm.productName.trim()
})

const saveActivity = async (data: CreateGroupBuyActivityParams) => {
  if (editingId.value !== null) {
    if (!isValidId(editingId.value)) throw new Error('Invalid group-buy activity ID')
    await updateGroupBuyActivityAPI(editingId.value, data)
    return t('groupBuying.updateSuccess')
  }
  await createGroupBuyActivityAPI(data)
  return t('groupBuying.createSuccess')
}

const handleSubmit = async () => {
  if (dialogLoading.value || !activityFormRef.value) return
  try {
    await activityFormRef.value.validate()
  } catch {
    return
  }
  if (!validateActivityForm()) return
  dialogLoading.value = true
  try {
    const successMessage = await saveActivity(buildActivityPayload())
    if (disposed) return
    ElMessage.success(successMessage)
    dialogVisible.value = false
    await Promise.all([getActivityList(), loadStatistics()])
  } catch (error: unknown) {
    if (disposed) return
    console.error('Failed to save group-buy activity:', error)
    ElMessage.error(t('groupBuying.saveFailed'))
  } finally {
    if (!disposed) dialogLoading.value = false
  }
}

const handleDelete = async (row: GroupBuyActivity) => {
  if (!isValidId(row.id) || actionLoadingId.value !== null) {
    if (!isValidId(row.id)) ElMessage.warning(t('groupBuying.invalidActivityId'))
    return
  }
  const activityId = row.id
  actionLoadingId.value = activityId
  try {
    await ElMessageBox.confirm(t('groupBuying.confirmDelete'), t('common.warning'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await deleteGroupBuyActivityAPI(activityId)
    if (disposed) return
    ElMessage.success(t('groupBuying.deleteSuccess'))
    await Promise.all([getActivityList(), loadStatistics()])
  } catch (error: unknown) {
    if (disposed || isDismissed(error)) return
    console.error('Failed to delete group-buy activity:', error)
    ElMessage.error(t('groupBuying.deleteFailed'))
  } finally {
    if (!disposed) actionLoadingId.value = null
  }
}

const handleRefresh = () => {
  if (activeTab.value === 'teams') return getTeamList()
  if (activeTab.value === 'orders') return getOrderList()
  return Promise.all([getActivityList(), loadStatistics()])
}

const handleTabChange = (tab: string | number) => {
  activeTab.value = String(tab)
  if (activeTab.value === 'teams') getTeamList()
  else if (activeTab.value === 'orders') getOrderList()
  else getActivityList()
}

const getStatusTagType = (status: number): 'success' | 'info' | 'danger' | 'warning' =>
  status === 1 ? 'success' : 'info'

const getStatusText = (status: number) =>
  statusOptions.value.find(item => item.value === status)?.label ?? t('groupBuying.statusUnknown')

const getTeamStatusTagType = (status: string): 'success' | 'info' | 'danger' | 'warning' => {
  if (status === 'SUCCESS') return 'success'
  if (status === 'PENDING' || status === 'ACTIVE' || status === 'FORMING') return 'warning'
  if (status === 'FAILED' || status === 'CANCELLED') return 'danger'
  return 'info'
}

const getOrderStatusTagType = (status: string): 'success' | 'info' | 'danger' | 'warning' => {
  if (status === 'SUCCESS' || status === 'PAID') return 'success'
  if (status === 'PENDING' || status === 'CREATED') return 'warning'
  if (status === 'FAILED' || status === 'CANCELLED') return 'danger'
  return 'info'
}

const teamStatusLabels: Record<string, string> = {
  PENDING: 'teamPending',
  FORMING: 'teamForming',
  SUCCESS: 'teamSuccess',
  FAILED: 'teamFailed',
  EXPIRED: 'teamExpired',
  CANCELLED: 'teamCancelled'
}

const orderStatusLabels: Record<string, string> = {
  PENDING: 'orderPending',
  CREATED: 'orderPending',
  PAID: 'orderPaid',
  SUCCESS: 'orderSuccess',
  FAILED: 'orderFailed',
  CANCELLED: 'orderCancelled',
  REFUNDED: 'orderRefunded'
}

const getTeamStatusText = (status: string) =>
  teamStatusLabels[status] ? t(`groupBuying.${teamStatusLabels[status]}`) : status

const getOrderStatusText = (status: string) =>
  orderStatusLabels[status] ? t(`groupBuying.${orderStatusLabels[status]}`) : status

onMounted(() => {
  getActivityList()
  loadStatistics()
})

  return {
    t,
    loading,
    statisticsLoading,
    dialogLoading,
    actionLoadingId,
    activeTab,
    statistics,
    query,
    activityList,
    activityTotal,
    teamQuery,
    teamList,
    teamTotal,
    teamLoading,
    orderQuery,
    orderList,
    orderTotal,
    orderLoading,
    dialogVisible,
    dialogTitle,
    activityForm,
    activityFormRef,
    statusOptions,
    activityRules,
    handleSearch,
    handleReset,
    handlePageChange,
    handleSizeChange,
    handleAdd,
    handleEdit,
    handleSubmit,
    handleDelete,
    handleRefresh,
    handleTabChange,
    handleTeamPageChange,
    handleTeamSizeChange,
    handleOrderPageChange,
    handleOrderSizeChange,
    getStatusTagType,
    getStatusText,
    getTeamStatusTagType,
    getOrderStatusTagType,
    getTeamStatusText,
    getOrderStatusText
  }

}
