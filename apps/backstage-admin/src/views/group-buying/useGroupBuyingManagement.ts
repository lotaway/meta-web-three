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
import {
  getActivityFormValidationError,
  getTeamStatusTagType,
  getOrderStatusTagType,
  getTeamStatusText,
  getOrderStatusText,
  toActivityFormData
} from './groupBuying.utils'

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
  if (!isValidId(row.id)) return ElMessage.warning(t('groupBuying.invalidActivityId'))
  dialogTitle.value = t('groupBuying.editActivity')
  editingId.value = row.id
  Object.assign(activityForm, toActivityFormData(row, parseLocalDateTime))
  dialogVisible.value = true
}

const validateActivityForm = () => {
  const errorKey = getActivityFormValidationError(activityForm)
  if (errorKey) ElMessage.warning(t(errorKey))
  return errorKey === null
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

const refreshActivityData = () => Promise.all([getActivityList(), loadStatistics()])

const validateActivityFormRef = async () => {
  if (!activityFormRef.value) return false
  try {
    await activityFormRef.value.validate()
    return true
  } catch {
    return false
  }
}

const reportSaveFailure = (error: unknown) => {
  console.error('Failed to save group-buy activity:', error)
  ElMessage.error(t('groupBuying.saveFailed'))
}

const handleSubmit = async () => {
  if (dialogLoading.value || !await validateActivityFormRef() || !validateActivityForm()) return
  dialogLoading.value = true
  try {
    const successMessage = await saveActivity(buildActivityPayload())
    if (disposed) return
    ElMessage.success(successMessage)
    dialogVisible.value = false
    await refreshActivityData()
  } catch (error: unknown) {
    if (!disposed) reportSaveFailure(error)
  } finally {
    if (!disposed) dialogLoading.value = false
  }
}

const confirmDelete = () => ElMessageBox.confirm(t('groupBuying.confirmDelete'), t('common.warning'), {
  confirmButtonText: t('common.confirm'),
  cancelButtonText: t('common.cancel'),
  type: 'warning'
})

const reportDeleteFailure = (error: unknown) => {
  if (isDismissed(error)) return
  console.error('Failed to delete group-buy activity:', error)
  ElMessage.error(t('groupBuying.deleteFailed'))
}

const handleDelete = async (row: GroupBuyActivity) => {
  if (!isValidId(row.id) || actionLoadingId.value !== null) {
    if (!isValidId(row.id)) ElMessage.warning(t('groupBuying.invalidActivityId'))
    return
  }
  actionLoadingId.value = row.id
  try {
    await confirmDelete()
    await deleteGroupBuyActivityAPI(row.id)
    if (disposed) return
    ElMessage.success(t('groupBuying.deleteSuccess'))
    await refreshActivityData()
  } catch (error: unknown) {
    if (!disposed) reportDeleteFailure(error)
  } finally {
    if (!disposed) actionLoadingId.value = null
  }
}

const handleRefresh = () => {
  if (activeTab.value === 'teams') return getTeamList()
  if (activeTab.value === 'orders') return getOrderList()
  return refreshActivityData()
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
    getTeamStatusText: (status: string) => getTeamStatusText(status, t),
    getOrderStatusText: (status: string) => getOrderStatusText(status, t)
  }

}
