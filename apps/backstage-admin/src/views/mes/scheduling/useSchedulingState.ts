import { computed, ref } from 'vue'
import type {
  OperationRequest,
  ResourceStatus,
  ResourceType,
  ScheduleOrder,
  ScheduleResource,
  ScheduleResult,
} from '@/apis/scheduling'

export type Translator = (key: string) => string

export interface ResourceForm {
  id?: number
  resourceCode: string
  resourceName: string
  resourceType: ResourceType
  workshopId: string
  capacityPerShift: number
  description: string
  status: ResourceStatus
}

const statusOptions = [
  { value: 'PENDING', label: 'mes.scheduling.statusPENDING' },
  { value: 'SCHEDULED', label: 'mes.scheduling.statusSCHEDULED' },
  { value: 'IN_PROGRESS', label: 'mes.scheduling.statusIN_PROGRESS' },
  { value: 'COMPLETED', label: 'mes.scheduling.statusCOMPLETED' },
  { value: 'DELAYED', label: 'mes.scheduling.statusDELAYED' },
  { value: 'CANCELLED', label: 'mes.scheduling.statusCANCELLED' },
]

export function createEmptyResourceForm(): ResourceForm {
  return {
    resourceCode: '',
    resourceName: '',
    resourceType: 'EQUIPMENT',
    workshopId: '',
    capacityPerShift: 0,
    description: '',
    status: 'AVAILABLE',
  }
}

function createListState() {
  const activeTab = ref('orders')
  const listLoading = ref(false)
  const resourceLoading = ref(false)
  const listQuery = ref({
    scheduleNo: '',
    status: '' as ScheduleOrder['status'] | '',
    workshopId: '',
    page: 1,
    pageSize: 10,
  })
  const orderList = ref<ScheduleOrder[]>([])
  const filteredOrders = computed(() => {
    const scheduleNo = listQuery.value.scheduleNo.trim().toLowerCase()
    return orderList.value.filter(order => !scheduleNo || order.scheduleNo.toLowerCase().includes(scheduleNo))
  })
  const total = computed(() => filteredOrders.value.length)
  const pagedOrderList = computed(() => {
    const start = (listQuery.value.page - 1) * listQuery.value.pageSize
    return filteredOrders.value.slice(start, start + listQuery.value.pageSize)
  })
  const overdueOrders = ref<ScheduleOrder[]>([])
  const resourceList = ref<ScheduleResource[]>([])
  return { activeTab, listLoading, resourceLoading, listQuery, orderList, filteredOrders, total, pagedOrderList, overdueOrders, resourceList }
}

function createExecutionState() {
  const lastResult = ref<ScheduleResult | null>(null)
  const schedulingForward = ref(false)
  const schedulingBackward = ref(false)
  const resultTitle = ref('')
  const resultType = ref<'success' | 'warning' | 'error'>('success')
  return { lastResult, schedulingForward, schedulingBackward, resultTitle, resultType }
}

function createOperationsDialogState() {
  const opsDialogVisible = ref(false)
  const opsForm = ref<{ operations: OperationRequest[]; orderId: number | null }>({ operations: [], orderId: null })
  const opsSubmitting = ref(false)
  return { opsDialogVisible, opsForm, opsSubmitting }
}

function createResourceDialogState() {
  const resourceDialogVisible = ref(false)
  const resourceForm = ref<ResourceForm>(createEmptyResourceForm())
  const resourceSubmitting = ref(false)
  return { resourceDialogVisible, resourceForm, resourceSubmitting }
}

function createOptions(t: Translator) {
  const resourceTypeOptions = computed(() => [
    { value: 'EQUIPMENT', label: t('mes.scheduling.resourceTypeEQUIPMENT') },
    { value: 'WORK_CENTER', label: t('mes.scheduling.resourceTypeWORK_CENTER') },
    { value: 'LABOR', label: t('mes.scheduling.resourceTypeLABOR') },
    { value: 'TOOL', label: t('mes.scheduling.resourceTypeTOOL') },
  ])
  const resourceStatusOptions = computed(() => [
    { value: 'AVAILABLE' as ResourceStatus, label: t('mes.scheduling.resourceStatusAVAILABLE') },
    { value: 'OCCUPIED' as ResourceStatus, label: t('mes.scheduling.resourceStatusOCCUPIED') },
    { value: 'MAINTENANCE' as ResourceStatus, label: t('mes.scheduling.resourceStatusMAINTENANCE') },
    { value: 'OFFLINE' as ResourceStatus, label: t('mes.scheduling.resourceStatusOFFLINE') },
  ])
  return { statusOptions, resourceTypeOptions, resourceStatusOptions }
}

export function useSchedulingState(t: Translator) {
  return {
    ...createListState(),
    ...createExecutionState(),
    ...createOperationsDialogState(),
    ...createResourceDialogState(),
    ...createOptions(t),
  }
}

export type SchedulingState = ReturnType<typeof useSchedulingState>
