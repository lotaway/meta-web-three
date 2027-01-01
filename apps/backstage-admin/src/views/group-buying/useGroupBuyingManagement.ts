import { computed, onBeforeUnmount, onMounted, reactive, ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import type { FormInstance, FormRules } from 'element-plus'
import { useI18n } from 'vue-i18n'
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

class GroupBuyingController {
  private t: (key: string) => string
  private disposed = false
  private listRequestId = 0
  private statisticsRequestId = 0
  private teamRequestId = 0
  private orderRequestId = 0

  loading = ref(false)
  statisticsLoading = ref(false)
  dialogLoading = ref(false)
  actionLoadingId = ref<number | null>(null)
  activeTab = ref('activities')
  statistics = ref<GroupBuyStatistics>({
    totalActivities: 0,
    activeActivities: 0,
    totalTeams: 0,
    successTeams: 0,
    totalOrders: 0
  })
  query = reactive<GroupBuyActivityQueryParams>({
    pageNum: 1,
    pageSize: DEFAULT_PAGE_SIZE,
    activityName: '',
    productId: undefined,
    status: undefined
  })
  activityList = ref<GroupBuyActivity[]>([])
  activityTotal = ref(0)
  teamQuery = reactive<GroupBuyTeamQueryParams>({ pageNum: 1, pageSize: DEFAULT_PAGE_SIZE })
  teamList = ref<GroupBuyTeam[]>([])
  teamTotal = ref(0)
  teamLoading = ref(false)
  orderQuery = reactive<GroupBuyOrderQueryParams>({ pageNum: 1, pageSize: DEFAULT_PAGE_SIZE })
  orderList = ref<GroupBuyOrder[]>([])
  orderTotal = ref(0)
  orderLoading = ref(false)
  dialogVisible = ref(false)
  dialogTitle = ref('')
  activityForm = reactive<CreateGroupBuyActivityParams>({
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
  activityFormRef = ref<FormInstance>()
  editingId = ref<number | null>(null)
  statusOptions = computed(() => [
    { label: this.t('groupBuying.statusActive'), value: 1 },
    { label: this.t('groupBuying.statusInactive'), value: 0 }
  ])
  activityRules = computed<FormRules>(() => ({
    activityName: [{ required: true, message: this.t('groupBuying.activityNameRequired'), trigger: 'blur' }],
    productId: [{ required: true, message: this.t('groupBuying.productIdRequired'), trigger: 'blur' }],
    productName: [{ required: true, message: this.t('groupBuying.productNameRequired'), trigger: 'blur' }],
    singlePrice: [{ required: true, message: this.t('groupBuying.singlePriceRequired'), trigger: 'blur' }],
    groupPrice: [{ required: true, message: this.t('groupBuying.groupPriceRequired'), trigger: 'blur' }],
    requiredQuantity: [{ required: true, message: this.t('groupBuying.requiredQuantityRequired'), trigger: 'blur' }],
    validityHours: [{ required: true, message: this.t('groupBuying.validityHoursRequired'), trigger: 'blur' }],
    startTime: [{ required: true, message: this.t('groupBuying.startTimeRequired'), trigger: 'change' }],
    endTime: [{ required: true, message: this.t('groupBuying.endTimeRequired'), trigger: 'change' }]
  }))

  constructor(t: (key: string) => string) {
    this.t = t
  }

  registerLifecycle() {
    onMounted(() => {
      this.getActivityList()
      this.loadStatistics()
    })
    onBeforeUnmount(() => {
      this.disposed = true
      this.listRequestId += 1
      this.statisticsRequestId += 1
      this.teamRequestId += 1
      this.orderRequestId += 1
    })
  }

  async loadStatistics() {
    const requestId = ++this.statisticsRequestId
    this.statisticsLoading.value = true
    try {
      const response = await getGroupBuyStatisticsAPI()
      if (this.disposed || requestId !== this.statisticsRequestId) return
      this.statistics.value = response.data
    } catch (error: unknown) {
      if (this.disposed || requestId !== this.statisticsRequestId) return
      console.error('Failed to load group-buy statistics:', error)
      ElMessage.error(this.t('groupBuying.loadStatisticsFailed'))
    } finally {
      if (!this.disposed && requestId === this.statisticsRequestId) this.statisticsLoading.value = false
    }
  }

  async getActivityList() {
    const requestId = ++this.listRequestId
    const params = { ...this.query }
    this.loading.value = true
    try {
      const response = await getGroupBuyActivityListAPI(params)
      if (this.disposed || requestId !== this.listRequestId) return
      this.activityList.value = response.data.list ?? []
      this.activityTotal.value = response.data.total ?? 0
    } catch (error: unknown) {
      if (this.disposed || requestId !== this.listRequestId) return
      console.error('Failed to load group-buy activities:', error)
      ElMessage.error(this.t('groupBuying.loadActivitiesFailed'))
    } finally {
      if (!this.disposed && requestId === this.listRequestId) this.loading.value = false
    }
  }

  async getTeamList() {
    const requestId = ++this.teamRequestId
    this.teamLoading.value = true
    try {
      const response = await getGroupBuyTeamListAPI({ ...this.teamQuery })
      if (this.disposed || requestId !== this.teamRequestId) return
      this.teamList.value = response.data.list ?? []
      this.teamTotal.value = response.data.total ?? 0
    } catch (error: unknown) {
      if (this.disposed || requestId !== this.teamRequestId) return
      console.error('Failed to load group-buy teams:', error)
      ElMessage.error(this.t('groupBuying.loadTeamsFailed'))
    } finally {
      if (!this.disposed && requestId === this.teamRequestId) this.teamLoading.value = false
    }
  }

  async getOrderList() {
    const requestId = ++this.orderRequestId
    this.orderLoading.value = true
    try {
      const response = await getGroupBuyOrderListAPI({ ...this.orderQuery })
      if (this.disposed || requestId !== this.orderRequestId) return
      this.orderList.value = response.data.list ?? []
      this.orderTotal.value = response.data.total ?? 0
    } catch (error: unknown) {
      if (this.disposed || requestId !== this.orderRequestId) return
      console.error('Failed to load group-buy orders:', error)
      ElMessage.error(this.t('groupBuying.loadOrdersFailed'))
    } finally {
      if (!this.disposed && requestId === this.orderRequestId) this.orderLoading.value = false
    }
  }

  handleTeamPageChange(page: number) {
    this.teamQuery.pageNum = page
    this.getTeamList()
  }

  handleTeamSizeChange(size: number) {
    this.teamQuery.pageNum = 1
    this.teamQuery.pageSize = size
    this.getTeamList()
  }

  handleOrderPageChange(page: number) {
    this.orderQuery.pageNum = page
    this.getOrderList()
  }

  handleOrderSizeChange(size: number) {
    this.orderQuery.pageNum = 1
    this.orderQuery.pageSize = size
    this.getOrderList()
  }

  handleSearch() {
    this.query.pageNum = 1
    this.getActivityList()
  }

  handleReset() {
    this.query.activityName = ''
    this.query.productId = undefined
    this.query.status = undefined
    this.query.pageNum = 1
    this.getActivityList()
  }

  handlePageChange(page: number) {
    this.query.pageNum = page
    this.getActivityList()
  }

  handleSizeChange(size: number) {
    this.query.pageNum = 1
    this.query.pageSize = size
    this.getActivityList()
  }

  resetActivityForm() {
    Object.assign(this.activityForm, {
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

  handleAdd() {
    this.dialogTitle.value = this.t('groupBuying.addActivity')
    this.editingId.value = null
    this.resetActivityForm()
    this.dialogVisible.value = true
  }

  handleEdit(row: GroupBuyActivity) {
    if (!isValidId(row.id)) return ElMessage.warning(this.t('groupBuying.invalidActivityId'))
    this.dialogTitle.value = this.t('groupBuying.editActivity')
    this.editingId.value = row.id
    Object.assign(this.activityForm, toActivityFormData(row, parseLocalDateTime))
    this.dialogVisible.value = true
  }

  validateActivityForm() {
    const errorKey = getActivityFormValidationError(this.activityForm)
    if (errorKey) ElMessage.warning(this.t(errorKey))
    return errorKey === null
  }

  buildActivityPayload(): CreateGroupBuyActivityParams {
    return {
      ...this.activityForm,
      activityName: this.activityForm.activityName.trim(),
      productName: this.activityForm.productName.trim()
    }
  }

  async saveActivity(data: CreateGroupBuyActivityParams) {
    if (this.editingId.value !== null) {
      if (!isValidId(this.editingId.value)) throw new Error('Invalid group-buy activity ID')
      await updateGroupBuyActivityAPI(this.editingId.value, data)
      return this.t('groupBuying.updateSuccess')
    }
    await createGroupBuyActivityAPI(data)
    return this.t('groupBuying.createSuccess')
  }

  refreshActivityData() {
    return Promise.all([this.getActivityList(), this.loadStatistics()])
  }

  async validateActivityFormRef() {
    if (!this.activityFormRef.value) return false
    try {
      await this.activityFormRef.value.validate()
      return true
    } catch {
      return false
    }
  }

  reportSaveFailure(error: unknown) {
    console.error('Failed to save group-buy activity:', error)
    ElMessage.error(this.t('groupBuying.saveFailed'))
  }

  async handleSubmit() {
    if (this.dialogLoading.value || !await this.validateActivityFormRef() || !this.validateActivityForm()) return
    this.dialogLoading.value = true
    try {
      const successMessage = await this.saveActivity(this.buildActivityPayload())
      if (this.disposed) return
      ElMessage.success(successMessage)
      this.dialogVisible.value = false
      await this.refreshActivityData()
    } catch (error: unknown) {
      if (!this.disposed) this.reportSaveFailure(error)
    } finally {
      if (!this.disposed) this.dialogLoading.value = false
    }
  }

  confirmDelete() {
    return ElMessageBox.confirm(this.t('groupBuying.confirmDelete'), this.t('common.warning'), {
      confirmButtonText: this.t('common.confirm'),
      cancelButtonText: this.t('common.cancel'),
      type: 'warning'
    })
  }

  reportDeleteFailure(error: unknown) {
    if (isDismissed(error)) return
    console.error('Failed to delete group-buy activity:', error)
    ElMessage.error(this.t('groupBuying.deleteFailed'))
  }

  async handleDelete(row: GroupBuyActivity) {
    if (!isValidId(row.id) || this.actionLoadingId.value !== null) {
      if (!isValidId(row.id)) ElMessage.warning(this.t('groupBuying.invalidActivityId'))
      return
    }
    this.actionLoadingId.value = row.id
    try {
      await this.confirmDelete()
      await deleteGroupBuyActivityAPI(row.id)
      if (this.disposed) return
      ElMessage.success(this.t('groupBuying.deleteSuccess'))
      await this.refreshActivityData()
    } catch (error: unknown) {
      if (!this.disposed) this.reportDeleteFailure(error)
    } finally {
      if (!this.disposed) this.actionLoadingId.value = null
    }
  }

  handleRefresh() {
    if (this.activeTab.value === 'teams') return this.getTeamList()
    if (this.activeTab.value === 'orders') return this.getOrderList()
    return this.refreshActivityData()
  }

  handleTabChange(tab: string | number) {
    this.activeTab.value = String(tab)
    if (this.activeTab.value === 'teams') this.getTeamList()
    else if (this.activeTab.value === 'orders') this.getOrderList()
    else this.getActivityList()
  }

  getStatusTagType(status: number): 'success' | 'info' | 'danger' | 'warning' {
    return status === 1 ? 'success' : 'info'
  }

  getStatusText(status: number) {
    return this.statusOptions.value.find(item => item.value === status)?.label ?? this.t('groupBuying.statusUnknown')
  }

  exposeStateLeft() {
    return {
      loading: this.loading,
      statisticsLoading: this.statisticsLoading,
      dialogLoading: this.dialogLoading,
      actionLoadingId: this.actionLoadingId,
      activeTab: this.activeTab,
      statistics: this.statistics,
      query: this.query,
      activityList: this.activityList,
      activityTotal: this.activityTotal,
      teamQuery: this.teamQuery,
      teamList: this.teamList,
      teamTotal: this.teamTotal,
    }
  }

  exposeStateRight() {
    return {
      teamLoading: this.teamLoading,
      orderQuery: this.orderQuery,
      orderList: this.orderList,
      orderTotal: this.orderTotal,
      orderLoading: this.orderLoading,
      dialogVisible: this.dialogVisible,
      dialogTitle: this.dialogTitle,
      activityForm: this.activityForm,
      activityFormRef: this.activityFormRef,
      statusOptions: this.statusOptions,
      activityRules: this.activityRules,
    }
  }

  exposeActions() {
    return {
      handleSearch: () => this.handleSearch(),
      handleReset: () => this.handleReset(),
      handlePageChange: (page: number) => this.handlePageChange(page),
      handleSizeChange: (size: number) => this.handleSizeChange(size),
      handleAdd: () => this.handleAdd(),
      handleEdit: (row: GroupBuyActivity) => this.handleEdit(row),
      handleSubmit: () => this.handleSubmit(),
      handleDelete: (row: GroupBuyActivity) => this.handleDelete(row),
      handleRefresh: () => this.handleRefresh(),
      handleTabChange: (tab: string | number) => this.handleTabChange(tab),
      handleTeamPageChange: (page: number) => this.handleTeamPageChange(page),
      handleTeamSizeChange: (size: number) => this.handleTeamSizeChange(size),
      handleOrderPageChange: (page: number) => this.handleOrderPageChange(page),
      handleOrderSizeChange: (size: number) => this.handleOrderSizeChange(size),
    }
  }

  exposeFormatters() {
    return {
      getStatusTagType: (status: number) => this.getStatusTagType(status),
      getStatusText: (status: number) => this.getStatusText(status),
      getTeamStatusTagType,
      getOrderStatusTagType,
      getTeamStatusText: (status: string) => getTeamStatusText(status, this.t),
      getOrderStatusText: (status: string) => getOrderStatusText(status, this.t)
    }
  }
}

export const useGroupBuyingManagement = () => {
  const { t } = useI18n()
  const controller = new GroupBuyingController(key => t(key))
  controller.registerLifecycle()
  return {
    t,
    ...controller.exposeStateLeft(),
    ...controller.exposeStateRight(),
    ...controller.exposeActions(),
    ...controller.exposeFormatters(),
  }
}
