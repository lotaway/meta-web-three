import { ElMessage, ElMessageBox } from 'element-plus'
import type { Router } from 'vue-router'
import {
  addOperationsAPI,
  cancelOrderAPI,
  completeOrderAPI,
  createResourceAPI,
  deleteResourceAPI,
  getOverdueOrdersAPI,
  getResourceListAPI,
  getScheduleOrderListAPI,
  runBackwardScheduleAPI,
  runForwardScheduleAPI,
  startOrderAPI,
  updateResourceAPI,
  type ResourceStatus,
  type ScheduleOrder,
  type ScheduleResource,
} from '@/apis/scheduling'
import { createEmptyResourceForm, type SchedulingState, type Translator } from './useSchedulingState'

type ScheduleDirection = 'forward' | 'backward'
type ScheduleAction = (orderId: number) => Promise<unknown>

async function loadScheduleOrders(state: SchedulingState, t: Translator) {
  state.listLoading.value = true
  try {
    const { status, workshopId } = state.listQuery.value
    const params: { status?: ScheduleOrder['status']; workshopId?: string } = {}
    if (status) params.status = status
    if (workshopId) params.workshopId = workshopId
    state.orderList.value = (await getScheduleOrderListAPI(params)).data ?? []
  } catch {
    ElMessage.error(t('mes.scheduling.loadFailed'))
  } finally {
    state.listLoading.value = false
  }
}

async function loadOverdueOrders(state: SchedulingState, t: Translator) {
  try {
    state.overdueOrders.value = (await getOverdueOrdersAPI()).data ?? []
  } catch (error) {
    console.error('[loadOverdueOrders]', error)
    ElMessage.error(t('mes.scheduling.loadFailed'))
  }
}

async function loadSchedulingResources(state: SchedulingState, t: Translator) {
  state.resourceLoading.value = true
  try {
    state.resourceList.value = (await getResourceListAPI()).data ?? []
  } catch {
    ElMessage.error(t('mes.scheduling.loadFailed'))
  } finally {
    state.resourceLoading.value = false
  }
}

function filterScheduleOrders(state: SchedulingState, getList: () => Promise<void>) {
  state.listQuery.value.page = 1
  void getList()
}

function viewScheduleOrder(router: Router, row: ScheduleOrder) {
  return router.push({ name: 'schedulingDetail', query: { id: row.id } })
}

function createScheduleOrder(router: Router) {
  return router.push({ name: 'schedulingForm' })
}

function addScheduleOperations(state: SchedulingState, row: ScheduleOrder) {
  state.opsForm.value = { operations: [], orderId: row.id ?? null }
  state.opsDialogVisible.value = true
}

function addOperation(state: SchedulingState) {
  state.opsForm.value.operations.push({
    operationCode: '',
    operationName: '',
    resourceCode: '',
    resourceName: '',
    setupTimeMinutes: 0,
    processingTimeMinutes: 10,
    teardownTimeMinutes: 0,
  })
}

function removeOperation(state: SchedulingState, index: number) {
  state.opsForm.value.operations.splice(index, 1)
}

async function submitOperations(state: SchedulingState, t: Translator, getList: () => Promise<void>) {
  const { orderId, operations } = state.opsForm.value
  if (!orderId || operations.length === 0) {
    ElMessage.warning(t('mes.scheduling.noOperationsWarning'))
    return
  }
  state.opsSubmitting.value = true
  try {
    await addOperationsAPI(orderId, operations)
    ElMessage.success(t('mes.scheduling.opsAdded'))
    state.opsDialogVisible.value = false
    await getList()
  } catch {
    ElMessage.error(t('mes.scheduling.opsAddFailed'))
  } finally {
    state.opsSubmitting.value = false
  }
}

function scheduleResultTitle(status: string, t: Translator) {
  if (status === 'SUCCESS') return t('mes.scheduling.scheduleSuccess')
  if (status === 'PARTIAL') return t('mes.scheduling.schedulePartial')
  return t('mes.scheduling.scheduleFailed')
}

function scheduleResultType(status: string): 'success' | 'warning' | 'error' {
  if (status === 'SUCCESS') return 'success'
  return status === 'PARTIAL' ? 'warning' : 'error'
}

function applyScheduleResult(state: SchedulingState, result: Awaited<ReturnType<typeof runForwardScheduleAPI>>['data'], t: Translator) {
  state.lastResult.value = result
  state.resultTitle.value = scheduleResultTitle(result.status, t)
  state.resultType.value = scheduleResultType(result.status)
}

function getConfirmationOptions(t: Translator) {
  return {
    confirmButtonText: t('common.confirm'),
    cancelButtonText: t('common.cancel'),
    type: 'warning' as const,
  }
}

function getScheduleContext(state: SchedulingState, t: Translator, direction: ScheduleDirection) {
  const workshopId = state.listQuery.value.workshopId
  if (!workshopId) {
    ElMessage.warning(t('mes.scheduling.workshopRequired'))
    return null
  }
  return {
    workshopId,
    loading: direction === 'forward' ? state.schedulingForward : state.schedulingBackward,
    run: direction === 'forward' ? runForwardScheduleAPI : runBackwardScheduleAPI,
  }
}

async function runSchedule(
  state: SchedulingState,
  t: Translator,
  direction: ScheduleDirection,
  getList: () => Promise<void>,
  loadResources: () => Promise<void>,
) {
  const context = getScheduleContext(state, t, direction)
  if (!context) return
  context.loading.value = true
  try {
    applyScheduleResult(state, (await context.run(context.workshopId)).data, t)
    await Promise.all([getList(), loadResources()])
  } catch {
    ElMessage.error(t('mes.scheduling.scheduleRunFailed'))
  } finally {
    context.loading.value = false
  }
}
async function confirmOrderAction(
  t: Translator,
  row: ScheduleOrder,
  action: ScheduleAction,
  confirmKey: string,
  successKey: string,
  getList: () => Promise<void>,
) {
  try {
    await ElMessageBox.confirm(t(confirmKey), t('common.warning'), getConfirmationOptions(t))
    if (!row.id) throw new Error('Schedule order ID is missing')
    await action(row.id)
    ElMessage.success(t(successKey))
    await getList()
  } catch (error) {
    if (error !== 'cancel' && error !== 'close') ElMessage.error(t('common.operationFailed'))
  }
}

function startScheduleOrder(t: Translator, row: ScheduleOrder, getList: () => Promise<void>) {
  return confirmOrderAction(t, row, startOrderAPI, 'mes.scheduling.confirmStart', 'mes.scheduling.startSuccess', getList)
}

function completeScheduleOrder(t: Translator, row: ScheduleOrder, getList: () => Promise<void>) {
  return confirmOrderAction(t, row, completeOrderAPI, 'mes.scheduling.confirmComplete', 'mes.scheduling.completeSuccess', getList)
}

function cancelScheduleOrder(t: Translator, row: ScheduleOrder, getList: () => Promise<void>) {
  return confirmOrderAction(t, row, cancelOrderAPI, 'mes.scheduling.confirmCancel', 'mes.scheduling.cancelSuccess', getList)
}

function openCreateResourceDialog(state: SchedulingState) {
  state.resourceForm.value = createEmptyResourceForm()
  state.resourceDialogVisible.value = true
}

function openEditResourceDialog(state: SchedulingState, row: ScheduleResource) {
  state.resourceForm.value = {
    id: row.id,
    resourceCode: row.resourceCode,
    resourceName: row.resourceName,
    resourceType: row.resourceType,
    workshopId: row.workshopId,
    capacityPerShift: row.capacityPerShift || 0,
    description: row.description || '',
    status: row.status,
  }
  state.resourceDialogVisible.value = true
}

async function deleteScheduleResource(state: SchedulingState, t: Translator, row: ScheduleResource, loadResources: () => Promise<void>) {
  try {
    await ElMessageBox.confirm(t('mes.scheduling.confirmDeleteResource'), t('common.warning'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning',
    })
    if (!row.id) throw new Error('Resource ID is missing')
    await deleteResourceAPI(row.id)
    ElMessage.success(t('common.deleteSuccess'))
    await loadResources()
  } catch (error) {
    if (error !== 'cancel' && error !== 'close') ElMessage.error(t('common.operationFailed'))
  }
}

async function updateScheduleResource(state: SchedulingState, t: Translator) {
  const form = state.resourceForm.value
  if (!form.id) return
  await updateResourceAPI(form.id, {
    resourceName: form.resourceName,
    capacityPerShift: form.capacityPerShift,
    status: form.status,
    description: form.description,
  })
  ElMessage.success(t('mes.scheduling.updateResourceSuccess'))
}

async function createScheduleResource(state: SchedulingState, t: Translator) {
  const form = state.resourceForm.value
  await createResourceAPI({
    resourceCode: form.resourceCode,
    resourceName: form.resourceName,
    resourceType: form.resourceType,
    workshopId: form.workshopId,
    capacityPerShift: form.capacityPerShift,
    description: form.description,
  })
  ElMessage.success(t('mes.scheduling.createResourceSuccess'))
}

async function submitScheduleResource(state: SchedulingState, t: Translator, loadResources: () => Promise<void>) {
  const form = state.resourceForm.value
  if (!form.resourceCode || !form.resourceName || !form.workshopId) {
    ElMessage.warning(form.workshopId ? t('mes.scheduling.resourceRequired') : t('mes.scheduling.workshopRequired'))
    return
  }
  state.resourceSubmitting.value = true
  try {
    if (form.id) await updateScheduleResource(state, t)
    else await createScheduleResource(state, t)
    state.resourceDialogVisible.value = false
    await loadResources()
  } catch {
    ElMessage.error(t('common.submitFailed'))
  } finally {
    state.resourceSubmitting.value = false
  }
}

function getStatusType(status: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' {
  const map: Record<string, 'primary' | 'success' | 'warning' | 'info' | 'danger'> = {
    PENDING: 'info', SCHEDULED: 'primary', IN_PROGRESS: 'warning',
    COMPLETED: 'success', DELAYED: 'danger', CANCELLED: 'info',
  }
  return map[status] || 'info'
}

function getPriorityType(priority: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' {
  const map: Record<string, 'primary' | 'success' | 'warning' | 'info' | 'danger'> = {
    LOW: 'info', NORMAL: 'primary', HIGH: 'warning', URGENT: 'danger',
  }
  return map[priority] || 'info'
}

function getOperationStatusType(status: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' {
  const map: Record<string, 'primary' | 'success' | 'warning' | 'info' | 'danger'> = {
    PENDING: 'info', SCHEDULED: 'primary', IN_PROGRESS: 'warning',
    COMPLETED: 'success', BLOCKED: 'danger',
  }
  return map[status] || 'info'
}

function getResourceStatusType(status: ResourceStatus): 'success' | 'warning' | 'info' | 'danger' {
  const map: Record<ResourceStatus, 'success' | 'warning' | 'info' | 'danger'> = {
    AVAILABLE: 'success', OCCUPIED: 'warning', MAINTENANCE: 'info', OFFLINE: 'danger',
  }
  return map[status]
}

function formatDateTime(date: string) {
  return date ? new Date(date).toLocaleString() : '-'
}

function formatDate(date: string) {
  return date ? new Date(date).toLocaleDateString() : '-'
}

function createListActions(state: SchedulingState, t: Translator, router: Router) {
  const getList = () => loadScheduleOrders(state, t)
  const loadOverdue = () => loadOverdueOrders(state, t)
  const loadResources = () => loadSchedulingResources(state, t)
  return {
    getList,
    loadOverdue,
    loadResources,
    handleFilter: () => filterScheduleOrders(state, getList),
    handleCreate: () => createScheduleOrder(router),
    handleView: (row: ScheduleOrder) => viewScheduleOrder(router, row),
  }
}

function createOperationActions(state: SchedulingState, t: Translator, getList: () => Promise<void>) {
  return {
    handleAddOps: (row: ScheduleOrder) => addScheduleOperations(state, row),
    addOperation: () => addOperation(state),
    removeOperation: (index: number) => removeOperation(state, index),
    submitOperations: () => submitOperations(state, t, getList),
  }
}

function createExecutionActions(
  state: SchedulingState,
  t: Translator,
  getList: () => Promise<void>,
  loadResources: () => Promise<void>,
) {
  return {
    runForwardSchedule: () => runSchedule(state, t, 'forward', getList, loadResources),
    runBackwardSchedule: () => runSchedule(state, t, 'backward', getList, loadResources),
    handleStart: (row: ScheduleOrder) => startScheduleOrder(t, row, getList),
    handleComplete: (row: ScheduleOrder) => completeScheduleOrder(t, row, getList),
    handleCancel: (row: ScheduleOrder) => cancelScheduleOrder(t, row, getList),
  }
}

function createResourceActions(state: SchedulingState, t: Translator, loadResources: () => Promise<void>) {
  return {
    handleCreateResource: () => openCreateResourceDialog(state),
    handleEditResource: (row: ScheduleResource) => openEditResourceDialog(state, row),
    handleDeleteResource: (row: ScheduleResource) => deleteScheduleResource(state, t, row, loadResources),
    submitResource: () => submitScheduleResource(state, t, loadResources),
  }
}

export function useSchedulingActions(state: SchedulingState, t: Translator, router: Router) {
  const listActions = createListActions(state, t, router)
  const operationActions = createOperationActions(state, t, listActions.getList)
  const executionActions = createExecutionActions(state, t, listActions.getList, listActions.loadResources)
  const resourceActions = createResourceActions(state, t, listActions.loadResources)
  return {
    ...listActions,
    ...operationActions,
    ...executionActions,
    ...resourceActions,
    getStatusType,
    getPriorityType,
    getOpStatusType: getOperationStatusType,
    getResourceStatusType,
    formatDateTime,
    formatDate,
  }
}
