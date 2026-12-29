import { ref, type Ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import {
  getAllDepartments,
  getDepartmentTree,
  createDepartment,
  updateDepartment,
  deleteDepartment,
  type Department,
  type DepartmentCreateCommand,
  type DepartmentUpdateCommand
} from '@/apis/hrm'
import type { useI18n } from 'vue-i18n'

type Translate = ReturnType<typeof useI18n>['t']
type Disposed = Ref<boolean>

function createEmptyDepartment(): Department {
  return {
    id: undefined,
    departmentCode: '',
    departmentName: '',
    parentId: null,
    parentName: '',
    level: 1,
    leaderId: null,
    leaderName: '',
    phone: '',
    email: '',
    status: 1,
    sort: 0,
    remark: ''
  }
}

function createDepartmentState() {
  return {
    deptList: ref<Department[]>([]),
    deptTree: ref<Department[]>([]),
    deptLoading: ref(false),
    deptDialogVisible: ref(false),
    deptDialogLoading: ref(false),
    isDeptEdit: ref(false),
    deptFormData: ref<Department>(createEmptyDepartment())
  }
}

type DepartmentState = ReturnType<typeof createDepartmentState>

async function loadDepartmentList(state: DepartmentState, requestId: number, currentRequestId: () => number, disposed: Disposed, t: Translate) {
  state.deptLoading.value = true
  try {
    const response = await getAllDepartments()
    if (!disposed.value && requestId === currentRequestId()) state.deptList.value = response.data || []
  } catch (error: unknown) {
    if (!disposed.value && requestId === currentRequestId()) {
      console.error('Failed to load departments:', error)
      ElMessage.error(t('hrm.loadDepartmentsFailed'))
    }
  } finally {
    if (!disposed.value && requestId === currentRequestId()) state.deptLoading.value = false
  }
}

async function loadDepartmentTreeData(state: DepartmentState, requestId: number, currentRequestId: () => number, disposed: Disposed, t: Translate) {
  state.deptLoading.value = true
  try {
    const response = await getDepartmentTree()
    if (!disposed.value && requestId === currentRequestId()) state.deptTree.value = response.data || []
  } catch (error: unknown) {
    if (!disposed.value && requestId === currentRequestId()) {
      console.error('Failed to load department tree:', error)
      ElMessage.error(t('hrm.loadDepartmentTreeFailed'))
    }
  } finally {
    if (!disposed.value && requestId === currentRequestId()) state.deptLoading.value = false
  }
}

function useDepartmentLoaders(state: DepartmentState, disposed: Disposed, t: Translate) {
  let listRequestId = 0
  let treeRequestId = 0
  const loadDepartments = () => loadDepartmentList(state, ++listRequestId, () => listRequestId, disposed, t)
  const loadDepartmentTree = () => loadDepartmentTreeData(state, ++treeRequestId, () => treeRequestId, disposed, t)
  const refreshDepartments = async () => {
    await loadDepartments()
    await loadDepartmentTree()
  }
  return { loadDepartments, loadDepartmentTree, refreshDepartments }
}

type DepartmentLoaders = ReturnType<typeof useDepartmentLoaders>

function buildDepartmentUpdateCommand(state: DepartmentState, id: number): DepartmentUpdateCommand {
  const form = state.deptFormData.value
  return {
    id,
    departmentName: form.departmentName,
    parentId: form.parentId,
    level: form.level,
    leaderId: form.leaderId,
    leaderName: form.leaderName,
    phone: form.phone,
    email: form.email,
    status: form.status,
    sort: form.sort,
    remark: form.remark
  }
}

function buildDepartmentCreateCommand(state: DepartmentState): DepartmentCreateCommand {
  const form = state.deptFormData.value
  return {
    departmentCode: form.departmentCode,
    departmentName: form.departmentName,
    parentId: form.parentId,
    level: form.level,
    leaderId: form.leaderId,
    leaderName: form.leaderName,
    phone: form.phone,
    email: form.email,
    status: form.status,
    sort: form.sort,
    remark: form.remark
  }
}

async function deleteDepartmentAction(row: Department, state: DepartmentState, loaders: DepartmentLoaders, t: Translate) {
  if (!row.id) return
  try {
    await ElMessageBox.confirm(t('hrm.confirmDeleteDepartment'), t('common.confirm'), { type: 'warning' })
    await deleteDepartment(row.id)
    ElMessage.success(t('hrm.departmentDeleted'))
    await loaders.refreshDepartments()
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to delete department:', error)
    ElMessage.error(t('hrm.deleteDepartmentFailed'))
  }
}

async function submitDepartmentAction(state: DepartmentState, loaders: DepartmentLoaders, t: Translate) {
  if (state.isDeptEdit.value && state.deptFormData.value.id) {
    await updateDepartment(buildDepartmentUpdateCommand(state, state.deptFormData.value.id))
    ElMessage.success(t('hrm.departmentUpdated'))
  } else {
    await createDepartment(buildDepartmentCreateCommand(state))
    ElMessage.success(t('hrm.departmentCreated'))
  }
  state.deptDialogVisible.value = false
  await loaders.refreshDepartments()
}

async function handleSubmitDepartmentAction(state: DepartmentState, loaders: DepartmentLoaders, t: Translate) {
  state.deptDialogLoading.value = true
  try {
    await submitDepartmentAction(state, loaders, t)
  } catch (error: unknown) {
    console.error('Failed to save department:', error)
    ElMessage.error(state.isDeptEdit.value ? t('hrm.updateDepartmentFailed') : t('hrm.createDepartmentFailed'))
  } finally {
    state.deptDialogLoading.value = false
  }
}

function useDepartmentActions(state: DepartmentState, loaders: DepartmentLoaders, t: Translate) {
  const handleAddDepartment = () => {
    state.isDeptEdit.value = false
    state.deptFormData.value = createEmptyDepartment()
    state.deptDialogVisible.value = true
  }
  const handleEditDepartment = (row: Department) => {
    state.isDeptEdit.value = true
    state.deptFormData.value = { ...row }
    state.deptDialogVisible.value = true
  }
  const handleDeleteDepartment = (row: Department) => deleteDepartmentAction(row, state, loaders, t)
  const handleSubmitDepartment = () => handleSubmitDepartmentAction(state, loaders, t)
  return { handleAddDepartment, handleEditDepartment, handleDeleteDepartment, handleSubmitDepartment }
}

export function useHrmDepartments(t: Translate, disposed: Disposed) {
  const state = createDepartmentState()
  const loaders = useDepartmentLoaders(state, disposed, t)
  const actions = useDepartmentActions(state, loaders, t)
  return { ...state, ...loaders, ...actions }
}
