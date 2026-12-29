import { ref, type Ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import {
  getResourceListAPI,
  createResourceAPI,
  updateResourceAPI,
  deleteResourceAPI,
  type ScheduleResource,
  type ResourceType,
  type ResourceStatus
} from '@/apis/scheduling'
import type { useI18n } from 'vue-i18n'

type Translate = ReturnType<typeof useI18n>['t']
type Disposed = Ref<boolean>

interface ScheduleResourceForm {
  id?: number
  resourceCode: string
  resourceName: string
  resourceType: ResourceType
  workshopId: string
  capacityPerShift: number
  description: string
  status: ResourceStatus
}

function createEmptyResourceForm(): ScheduleResourceForm {
  return {
    resourceCode: '', resourceName: '', resourceType: 'EQUIPMENT',
    workshopId: '', capacityPerShift: 0, description: '', status: 'AVAILABLE'
  }
}

function createScheduleResourceState() {
  return {
    resourceList: ref<ScheduleResource[]>([]),
    resourceLoading: ref(false),
    resourceDialogVisible: ref(false),
    resourceForm: ref<ScheduleResourceForm>(createEmptyResourceForm()),
    resourceSubmitting: ref(false)
  }
}

type ScheduleResourceState = ReturnType<typeof createScheduleResourceState>

async function loadScheduleResourceList(state: ScheduleResourceState, requestId: number, currentRequestId: () => number, disposed: Disposed, t: Translate) {
  if (disposed.value) return
  state.resourceLoading.value = true
  try {
    const response = await getResourceListAPI()
    if (!disposed.value && requestId === currentRequestId()) state.resourceList.value = response.data || []
  } catch (error: unknown) {
    if (!disposed.value && requestId === currentRequestId()) {
      console.error('Failed to load scheduling resources:', error)
      ElMessage.error(t('mes.scheduling.loadFailed'))
    }
  } finally {
    if (!disposed.value && requestId === currentRequestId()) state.resourceLoading.value = false
  }
}

function useScheduleResourceLoader(state: ScheduleResourceState, disposed: Disposed, t: Translate) {
  let requestId = 0
  const loadResources = () => loadScheduleResourceList(state, ++requestId, () => requestId, disposed, t)
  return { loadResources }
}

type ScheduleResourceLoader = ReturnType<typeof useScheduleResourceLoader>

function applyResourceForm(state: ScheduleResourceState, row: ScheduleResource) {
  state.resourceForm.value = {
    id: row.id,
    resourceCode: row.resourceCode,
    resourceName: row.resourceName,
    resourceType: row.resourceType,
    workshopId: row.workshopId,
    capacityPerShift: row.capacityPerShift || 0,
    description: row.description || '',
    status: row.status
  }
}

function validateResourceForm(state: ScheduleResourceState, t: Translate) {
  const form = state.resourceForm.value
  if (form.resourceCode && form.resourceName && form.workshopId) return true
  ElMessage.warning(form.workshopId ? t('mes.scheduling.resourceRequired') : t('mes.scheduling.workshopRequired'))
  return false
}

async function updateScheduleResource(state: ScheduleResourceState, t: Translate) {
  const form = state.resourceForm.value
  if (!form.id) throw new Error('Resource identifier is required')
  await updateResourceAPI(form.id, {
    resourceName: form.resourceName,
    capacityPerShift: form.capacityPerShift,
    status: form.status,
    description: form.description
  })
  ElMessage.success(t('mes.scheduling.updateResourceSuccess'))
}

async function createScheduleResource(state: ScheduleResourceState, t: Translate) {
  const form = state.resourceForm.value
  await createResourceAPI({
    resourceCode: form.resourceCode,
    resourceName: form.resourceName,
    resourceType: form.resourceType,
    workshopId: form.workshopId,
    capacityPerShift: form.capacityPerShift,
    description: form.description
  })
  ElMessage.success(t('mes.scheduling.createResourceSuccess'))
}

async function saveScheduleResource(state: ScheduleResourceState, t: Translate) {
  if (state.resourceForm.value.id) return updateScheduleResource(state, t)
  return createScheduleResource(state, t)
}

async function deleteScheduleResource(row: ScheduleResource, loader: ScheduleResourceLoader, disposed: Disposed, t: Translate) {
  if (!row.id) return
  try {
    await ElMessageBox.confirm(t('mes.scheduling.confirmDeleteResource'), t('common.warning'), {
      confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning'
    })
    await deleteResourceAPI(row.id)
    if (disposed.value) return
    ElMessage.success(t('common.deleteSuccess'))
    await loader.loadResources()
  } catch (error: unknown) {
    if (disposed.value || error === 'cancel' || error === 'close') return
    console.error('Failed to delete scheduling resource:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

async function submitScheduleResource(state: ScheduleResourceState, loader: ScheduleResourceLoader, disposed: Disposed, t: Translate) {
  if (!validateResourceForm(state, t)) return
  state.resourceSubmitting.value = true
  try {
    await saveScheduleResource(state, t)
    if (disposed.value) return
    state.resourceDialogVisible.value = false
    await loader.loadResources()
  } catch (error: unknown) {
    if (!disposed.value) {
      console.error('Failed to save scheduling resource:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  } finally {
    if (!disposed.value) state.resourceSubmitting.value = false
  }
}

function createResourceDialogActions(state: ScheduleResourceState) {
  return {
    handleCreateResource: () => {
      state.resourceForm.value = createEmptyResourceForm()
      state.resourceDialogVisible.value = true
    },
    handleEditResource: (row: ScheduleResource) => {
      applyResourceForm(state, row)
      state.resourceDialogVisible.value = true
    }
  }
}

function createResourceMutationActions(state: ScheduleResourceState, loader: ScheduleResourceLoader, disposed: Disposed, t: Translate) {
  return {
    handleDeleteResource: (row: ScheduleResource) => deleteScheduleResource(row, loader, disposed, t),
    submitResource: () => submitScheduleResource(state, loader, disposed, t)
  }
}

export function useScheduleResources(t: Translate, disposed: Disposed) {
  const state = createScheduleResourceState()
  const loader = useScheduleResourceLoader(state, disposed, t)
  return { ...state, ...loader, ...createResourceDialogActions(state), ...createResourceMutationActions(state, loader, disposed, t) }
}
