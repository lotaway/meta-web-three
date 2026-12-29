import { computed, ref, type Ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { useRouter } from 'vue-router'
import {
  getScheduleOrderListAPI,
  getOverdueOrdersAPI,
  runForwardScheduleAPI,
  runBackwardScheduleAPI,
  startOrderAPI,
  completeOrderAPI,
  cancelOrderAPI,
  addOperationsAPI,
  type ScheduleOrder,
  type ScheduleResult,
  type OperationRequest
} from '@/apis/scheduling'
import { useI18n } from 'vue-i18n'

type Translate = ReturnType<typeof useI18n>['t']
type Disposed = Ref<boolean>
type Router = ReturnType<typeof useRouter>

const scheduleStatusOptions = [
  { value: 'PENDING', label: 'mes.scheduling.statusPENDING' },
  { value: 'SCHEDULED', label: 'mes.scheduling.statusSCHEDULED' },
  { value: 'IN_PROGRESS', label: 'mes.scheduling.statusIN_PROGRESS' },
  { value: 'COMPLETED', label: 'mes.scheduling.statusCOMPLETED' },
  { value: 'DELAYED', label: 'mes.scheduling.statusDELAYED' },
  { value: 'CANCELLED', label: 'mes.scheduling.statusCANCELLED' }
]

function createScheduleQueryState() {
  const listQuery = ref({
    scheduleNo: '',
    status: '' as ScheduleOrder['status'] | '',
    workshopId: '',
    page: 1,
    pageSize: 10
  })
  return { listQuery, listLoading: ref(false) }
}

function createScheduleListDataState(listQuery: ReturnType<typeof createScheduleQueryState>['listQuery']) {
  const orderList = ref<ScheduleOrder[]>([])
  const filteredOrders = computed(() => orderList.value.filter(order => {
    const scheduleNo = listQuery.value.scheduleNo.trim().toLowerCase()
    return !scheduleNo || order.scheduleNo.toLowerCase().includes(scheduleNo)
  }))
  const total = computed(() => filteredOrders.value.length)
  const pagedOrderList = computed(() => {
    const start = (listQuery.value.page - 1) * listQuery.value.pageSize
    return filteredOrders.value.slice(start, start + listQuery.value.pageSize)
  })
  return { orderList, filteredOrders, total, pagedOrderList }
}

function createScheduleListState() {
  const query = createScheduleQueryState()
  return { ...query, ...createScheduleListDataState(query.listQuery), statusOptions: scheduleStatusOptions }
}

function createScheduleExecutionState() {
  return {
    overdueOrders: ref<ScheduleOrder[]>([]),
    lastResult: ref<ScheduleResult | null>(null),
    schedulingForward: ref(false),
    schedulingBackward: ref(false),
    resultTitle: ref(''),
    resultType: ref<'success' | 'warning' | 'error'>('success')
  }
}

function createScheduleOperationsState() {
  return {
    opsDialogVisible: ref(false),
    opsForm: ref<{ operations: OperationRequest[]; orderId: number | null }>({ operations: [], orderId: null }),
    opsSubmitting: ref(false)
  }
}

function createScheduleOrderState() {
  return { ...createScheduleListState(), ...createScheduleExecutionState(), ...createScheduleOperationsState() }
}

type ScheduleOrderState = ReturnType<typeof createScheduleOrderState>

async function loadScheduleOrders(state: ScheduleOrderState, requestId: number, currentRequestId: () => number, disposed: Disposed, t: Translate) {
  if (disposed.value) return
  state.listLoading.value = true
  try {
    const params: { status?: ScheduleOrder['status']; workshopId?: string } = {}
    if (state.listQuery.value.status) params.status = state.listQuery.value.status
    if (state.listQuery.value.workshopId) params.workshopId = state.listQuery.value.workshopId
    const response = await getScheduleOrderListAPI(params)
    if (!disposed.value && requestId === currentRequestId()) state.orderList.value = response.data || []
  } catch (error: unknown) {
    if (!disposed.value && requestId === currentRequestId()) {
      console.error('Failed to load schedule orders:', error)
      ElMessage.error(t('mes.scheduling.loadFailed'))
    }
  } finally {
    if (!disposed.value && requestId === currentRequestId()) state.listLoading.value = false
  }
}

async function loadOverdueOrders(state: ScheduleOrderState, requestId: number, currentRequestId: () => number, disposed: Disposed, t: Translate) {
  if (disposed.value) return
  try {
    const response = await getOverdueOrdersAPI()
    if (!disposed.value && requestId === currentRequestId()) state.overdueOrders.value = response.data || []
  } catch (error: unknown) {
    if (!disposed.value && requestId === currentRequestId()) {
      console.error('Failed to load overdue schedule orders:', error)
      ElMessage.error(t('mes.scheduling.loadFailed'))
    }
  }
}

function useScheduleOrderLoaders(state: ScheduleOrderState, disposed: Disposed, t: Translate) {
  let listRequestId = 0
  let overdueRequestId = 0
  const getList = () => loadScheduleOrders(state, ++listRequestId, () => listRequestId, disposed, t)
  const loadOverdue = () => loadOverdueOrders(state, ++overdueRequestId, () => overdueRequestId, disposed, t)
  return { getList, loadOverdue }
}

type ScheduleOrderLoaders = ReturnType<typeof useScheduleOrderLoaders>

function createScheduleNavigationActions(state: ScheduleOrderState, router: Router, loaders: ScheduleOrderLoaders) {
  return {
    handleFilter: () => {
      state.listQuery.value.page = 1
      return loaders.getList()
    },
    handleCreate: () => router.push({ name: 'schedulingForm' }),
    handleView: (row: ScheduleOrder) => router.push({ name: 'schedulingDetail', query: { id: row.id } })
  }
}

async function submitScheduleOperations(state: ScheduleOrderState, loaders: ScheduleOrderLoaders, t: Translate) {
  if (!state.opsForm.value.orderId || state.opsForm.value.operations.length === 0) {
    ElMessage.warning(t('mes.scheduling.noOperationsWarning'))
    return
  }
  state.opsSubmitting.value = true
  try {
    await addOperationsAPI(state.opsForm.value.orderId, state.opsForm.value.operations)
    ElMessage.success(t('mes.scheduling.opsAdded'))
    state.opsDialogVisible.value = false
    await loaders.getList()
  } catch (error: unknown) {
    console.error('Failed to add schedule operations:', error)
    ElMessage.error(t('mes.scheduling.opsAddFailed'))
  } finally {
    state.opsSubmitting.value = false
  }
}

function createScheduleOperationsActions(state: ScheduleOrderState, loaders: ScheduleOrderLoaders, t: Translate) {
  return {
    handleAddOps: (row: ScheduleOrder) => {
      if (!row.id) return ElMessage.error(t('message.operationFailed'))
      state.opsForm.value = { operations: [], orderId: row.id }
      state.opsDialogVisible.value = true
    },
    addOperation: () => state.opsForm.value.operations.push({
      operationCode: '', operationName: '', resourceCode: '', resourceName: '',
      setupTimeMinutes: 0, processingTimeMinutes: 10, teardownTimeMinutes: 0
    }),
    removeOperation: (index: number) => state.opsForm.value.operations.splice(index, 1),
    submitOperations: () => submitScheduleOperations(state, loaders, t)
  }
}

function applyScheduleResult(state: ScheduleOrderState, result: ScheduleResult, t: Translate) {
  state.lastResult.value = result
  const options = {
    SUCCESS: { title: t('mes.scheduling.scheduleSuccess'), type: 'success' as const },
    PARTIAL: { title: t('mes.scheduling.schedulePartial'), type: 'warning' as const }
  }
  const option = options[result.status as keyof typeof options]
  state.resultTitle.value = option?.title ?? t('mes.scheduling.scheduleFailed')
  state.resultType.value = option?.type ?? 'error'
}

interface ExecuteScheduleContext {
  state: ScheduleOrderState
  loaders: ScheduleOrderLoaders
  loadResources: () => Promise<void>
  runSchedule: typeof runForwardScheduleAPI
  loading: Ref<boolean>
  disposed: Disposed
  t: Translate
}

async function executeSchedule({ state, loaders, loadResources, runSchedule, loading, disposed, t }: ExecuteScheduleContext) {
  const workshopId = state.listQuery.value.workshopId
  if (!workshopId) return ElMessage.warning(t('mes.scheduling.workshopRequired'))
  loading.value = true
  try {
    const response = await runSchedule(workshopId)
    if (disposed.value) return
    applyScheduleResult(state, response.data, t)
    await Promise.all([loaders.getList(), loadResources()])
  } catch (error: unknown) {
    if (!disposed.value) {
      console.error('Failed to run schedule:', error)
      ElMessage.error(t('mes.scheduling.scheduleRunFailed'))
    }
  } finally {
    if (!disposed.value) loading.value = false
  }
}

function createScheduleExecutionActions(state: ScheduleOrderState, loaders: ScheduleOrderLoaders, loadResources: () => Promise<void>, disposed: Disposed, t: Translate) {
  const runForwardSchedule = () => executeSchedule({ state, loaders, loadResources, runSchedule: runForwardScheduleAPI, loading: state.schedulingForward, disposed, t })
  const runBackwardSchedule = () => executeSchedule({ state, loaders, loadResources, runSchedule: runBackwardScheduleAPI, loading: state.schedulingBackward, disposed, t })
  return { runForwardSchedule, runBackwardSchedule }
}

interface ScheduleStatusAction {
  row: ScheduleOrder
  confirmationKey: string
  successKey: string
  action: (id: number) => Promise<unknown>
  operation: string
}

async function updateScheduleOrderStatus(
  { row, confirmationKey, successKey, action, operation }: ScheduleStatusAction,
  loaders: ScheduleOrderLoaders,
  t: Translate
) {
  if (!row.id) return
  try {
    await ElMessageBox.confirm(t(confirmationKey), t('common.warning'), {
      confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning'
    })
    await action(row.id)
    ElMessage.success(t(successKey))
    await loaders.getList()
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return
    console.error(`Failed to ${operation} schedule order:`, error)
    ElMessage.error(t('message.operationFailed'))
  }
}

function createScheduleStatusActions(loaders: ScheduleOrderLoaders, t: Translate) {
  return {
    handleStart: (row: ScheduleOrder) => updateScheduleOrderStatus({ row, confirmationKey: 'mes.scheduling.confirmStart', successKey: 'mes.scheduling.startSuccess', action: startOrderAPI, operation: 'start' }, loaders, t),
    handleComplete: (row: ScheduleOrder) => updateScheduleOrderStatus({ row, confirmationKey: 'mes.scheduling.confirmComplete', successKey: 'mes.scheduling.completeSuccess', action: completeOrderAPI, operation: 'complete' }, loaders, t),
    handleCancel: (row: ScheduleOrder) => updateScheduleOrderStatus({ row, confirmationKey: 'mes.scheduling.confirmCancel', successKey: 'mes.scheduling.cancelSuccess', action: cancelOrderAPI, operation: 'cancel' }, loaders, t)
  }
}

export function useScheduleOrders(t: Translate, router: Router, disposed: Disposed, loadResources: () => Promise<void>) {
  const state = createScheduleOrderState()
  const loaders = useScheduleOrderLoaders(state, disposed, t)
  return {
    ...state,
    ...loaders,
    ...createScheduleNavigationActions(state, router, loaders),
    ...createScheduleOperationsActions(state, loaders, t),
    ...createScheduleExecutionActions(state, loaders, loadResources, disposed, t),
    ...createScheduleStatusActions(loaders, t)
  }
}
