import { ref, onMounted, onBeforeUnmount, reactive } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import type { FormInstance } from 'element-plus'
import { useI18n } from 'vue-i18n'
import {
  getUserListAPI,
  getUserByIdAPI,
  updateUserAPI,
  updateUserStatusAPI,
  deleteUserAPI,
  deleteUsersBatchAPI,
  getUserStatisticsAPI,
  type User,
  type UserQueryParams,
  type UpdateUserParams,
  type UserStatistics
} from '@/apis/user'
import { DEFAULT_PAGE_SIZE } from '@/constants'

type Translate = ReturnType<typeof useI18n>['t']
type Disposed = ReturnType<typeof ref<boolean>>

function createUserManagementState() {
  return {
    loading: ref(false),
    statistics: ref<UserStatistics>({ totalUsers: 0, activeUsers: 0, vipUsers: 0 }),
    query: reactive<UserQueryParams>({ pageNum: 1, pageSize: DEFAULT_PAGE_SIZE, keyword: '', typeId: undefined, email: '' }),
    userList: ref<User[]>([]),
    userTotal: ref(0),
    selectedUsers: ref<User[]>([]),
    dialogVisible: ref(false),
    dialogTitle: ref(''),
    userForm: reactive<UpdateUserParams>({
      nickname: '', avatar: '', email: '', telephone: '', username: '',
      integration: 0, growth: 0, memberLevelId: undefined
    }),
    userFormRef: ref<FormInstance>(),
    editingId: ref<number | undefined>(),
    viewDialogVisible: ref(false),
    viewUser: ref<User | null>(null)
  }
}

type UserManagementState = ReturnType<typeof createUserManagementState>

async function loadUserStatistics(state: UserManagementState, requestId: number, currentRequestId: () => number, disposed: Disposed, t: Translate) {
  try {
    const response = await getUserStatisticsAPI()
    if (!disposed.value && requestId === currentRequestId()) state.statistics.value = response.data
  } catch (error: unknown) {
    if (!disposed.value && requestId === currentRequestId()) {
      console.error('Failed to load user statistics:', error)
      ElMessage.error(t('ums.userManagement.loadStatisticsFailed'))
    }
  }
}

async function loadUserList(state: UserManagementState, requestId: number, currentRequestId: () => number, disposed: Disposed, t: Translate) {
  if (disposed.value) return
  state.loading.value = true
  try {
    const response = await getUserListAPI({ ...state.query })
    if (!disposed.value && requestId === currentRequestId()) {
      state.userList.value = response.data.list
      state.userTotal.value = response.data.total
      state.selectedUsers.value = []
    }
  } catch (error: unknown) {
    if (!disposed.value && requestId === currentRequestId()) {
      console.error('Failed to load users:', error)
      ElMessage.error(t('ums.userManagement.loadListFailed'))
    }
  } finally {
    if (!disposed.value && requestId === currentRequestId()) state.loading.value = false
  }
}

function useUserManagementLoaders(state: UserManagementState, disposed: Disposed, t: Translate) {
  let statisticsRequestId = 0
  let listRequestId = 0
  const loadStatistics = () => loadUserStatistics(state, ++statisticsRequestId, () => statisticsRequestId, disposed, t)
  const getUserList = () => loadUserList(state, ++listRequestId, () => listRequestId, disposed, t)
  return { loadStatistics, getUserList }
}

type UserManagementLoaders = ReturnType<typeof useUserManagementLoaders>

function createUserListActions(state: UserManagementState, getUserList: () => Promise<void>) {
  return {
    handleSelectionChange: (rows: User[]) => { state.selectedUsers.value = rows },
    handleSearch: () => { state.query.pageNum = 1; return getUserList() },
    handleReset: () => {
      state.query.keyword = ''
      state.query.typeId = undefined
      state.query.email = ''
      state.query.pageNum = 1
      return getUserList()
    },
    handlePageChange: (page: number) => { state.query.pageNum = page; return getUserList() },
    handleSizeChange: (size: number) => {
      state.query.pageSize = size
      state.query.pageNum = 1
      return getUserList()
    }
  }
}

function createUserDisplayActions(t: Translate) {
  const getStatusTagType = (status: number): 'success' | 'info' | 'danger' | 'warning' => ({ 1: 'success', 0: 'danger' }[status] || 'info')
  const getStatusText = (status: number) => status === 1 ? t('ums.userManagement.active') : t('ums.userManagement.inactive')
  const getUserTypeText = (typeId: number) => ({
    1: t('ums.userManagement.user'), 2: t('ums.userManagement.vip'),
    3: t('ums.userManagement.partner'), 4: t('ums.userManagement.admin')
  }[typeId] || t('ums.userManagement.user'))
  return { getStatusTagType, getStatusText, getUserTypeText }
}

function fillUserForm(state: UserManagementState, user: User) {
  Object.assign(state.userForm, {
    nickname: user.nickname || '', avatar: user.avatar || '', email: user.email || '',
    telephone: user.telephone || '', username: user.username || '', integration: user.integration || 0,
    growth: user.growth || 0, memberLevelId: user.memberLevelId
  })
}

async function loadUserForEdit(state: UserManagementState, row: User, requestId: number, currentRequestId: () => number, disposed: Disposed, t: Translate) {
  state.dialogTitle.value = t('ums.userManagement.editUser')
  state.editingId.value = row.id
  try {
    const response = await getUserByIdAPI(row.id)
    if (!disposed.value && requestId === currentRequestId() && state.editingId.value === row.id) {
      fillUserForm(state, response.data)
      state.dialogVisible.value = true
    }
  } catch (error: unknown) {
    if (!disposed.value && requestId === currentRequestId()) {
      console.error('Failed to load user for editing:', error)
      ElMessage.error(t('ums.userManagement.loadDetailsFailed'))
    }
  }
}

async function loadUserForView(state: UserManagementState, row: User, requestId: number, currentRequestId: () => number, disposed: Disposed, t: Translate) {
  state.viewUser.value = null
  state.viewDialogVisible.value = true
  try {
    const response = await getUserByIdAPI(row.id)
    if (!disposed.value && requestId === currentRequestId()) state.viewUser.value = response.data
  } catch (error: unknown) {
    if (!disposed.value && requestId === currentRequestId()) {
      console.error('Failed to load user detail:', error)
      state.viewDialogVisible.value = false
      ElMessage.error(t('ums.userManagement.loadDetailsFailed'))
    }
  }
}

async function submitUserForm(state: UserManagementState, getUserList: () => Promise<void>, t: Translate) {
  if (state.editingId.value == null) return
  try {
    await updateUserAPI(state.editingId.value, state.userForm)
    ElMessage.success(t('ums.userManagement.updateSuccess'))
    state.dialogVisible.value = false
    await getUserList()
  } catch (error: unknown) {
    console.error('Failed to update user:', error)
    ElMessage.error(t('ums.userManagement.updateFailed'))
  }
}

function createUserDialogActions(state: UserManagementState, loaders: UserManagementLoaders, disposed: Disposed, t: Translate) {
  let detailRequestId = 0
  const handleEdit = (row: User) => loadUserForEdit(state, row, ++detailRequestId, () => detailRequestId, disposed, t)
  const handleView = (row: User) => loadUserForView(state, row, ++detailRequestId, () => detailRequestId, disposed, t)
  const handleSubmit = () => submitUserForm(state, loaders.getUserList, t)
  return {
    handleEdit,
    handleView,
    handleSubmit,
    fillUserForm: (user: User) => fillUserForm(state, user)
  }
}

async function confirmUserAction(message: string, title: string, confirmText: string, cancelText: string) {
  return ElMessageBox.confirm(message, title, {
    confirmButtonText: confirmText, cancelButtonText: cancelText, type: 'warning'
  })
}

async function changeUserStatus(row: User, getUserList: () => Promise<void>, t: Translate) {
  const newStatus = row.status === 1 ? 0 : 1
  try {
    await confirmUserAction(
      t('ums.userManagement.statusConfirm', { action: newStatus === 1 ? t('ums.userManagement.activate') : t('ums.userManagement.deactivate') }),
      t('ums.userManagement.confirm'), t('ums.userManagement.confirm'), t('ums.userManagement.cancel')
    )
    await updateUserStatusAPI(row.id, newStatus)
    ElMessage.success(t('ums.userManagement.statusUpdated'))
    await getUserList()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to update user status:', error)
      ElMessage.error(t('ums.userManagement.statusUpdateFailed'))
    }
  }
}

async function deleteUser(row: User, getUserList: () => Promise<void>, t: Translate) {
  try {
    await confirmUserAction(t('ums.userManagement.deleteConfirm'), t('ums.userManagement.warning'), t('ums.userManagement.delete'), t('ums.userManagement.cancel'))
    await deleteUserAPI(row.id)
    ElMessage.success(t('ums.userManagement.deleteSuccess'))
    await getUserList()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to delete user:', error)
      ElMessage.error(t('ums.userManagement.deleteFailed'))
    }
  }
}

function getSelectedUserIds(users: User[], t: Translate) {
  const ids = users.flatMap(user => Number.isSafeInteger(user.id) && user.id > 0 ? [user.id] : [])
  if (ids.length) return ids
  ElMessage.warning(t('ums.userManagement.selectAtLeastOneUser'))
  return null
}

async function batchDeleteUsers(state: UserManagementState, getUserList: () => Promise<void>, t: Translate, confirmBatchDelete: () => Promise<unknown>) {
  if (!state.selectedUsers.value.length) return ElMessage.warning(t('ums.userManagement.selectAtLeastOneUser'))
  try {
    await confirmBatchDelete()
    const ids = getSelectedUserIds(state.selectedUsers.value, t)
    if (!ids) return
    await deleteUsersBatchAPI(ids.join(','))
    ElMessage.success(t('ums.userManagement.batchDeleteSuccess'))
    await getUserList()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to batch delete users:', error)
      ElMessage.error(t('ums.userManagement.batchDeleteFailed'))
    }
  }
}

function createUserMutationActions(state: UserManagementState, getUserList: () => Promise<void>, t: Translate) {
  const confirmBatchDelete = () => ElMessageBox.confirm(
    t('ums.userManagement.batchDeleteConfirm', { count: state.selectedUsers.value.length }),
    t('ums.userManagement.warning'),
    { confirmButtonText: t('ums.userManagement.delete'), cancelButtonText: t('ums.userManagement.cancel'), type: 'warning' }
  )
  return {
    confirmBatchDelete,
    handleStatusChange: (row: User) => changeUserStatus(row, getUserList, t),
    handleDelete: (row: User) => deleteUser(row, getUserList, t),
    handleBatchDelete: () => batchDeleteUsers(state, getUserList, t, confirmBatchDelete)
  }
}

export const useUserManagement = () => {
  const { t } = useI18n()
  const disposed = ref(false)
  const state = createUserManagementState()
  const loaders = useUserManagementLoaders(state, disposed, t)
  const listActions = createUserListActions(state, loaders.getUserList)
  const dialogActions = createUserDialogActions(state, loaders, disposed, t)
  const mutationActions = createUserMutationActions(state, loaders.getUserList, t)
  const displayActions = createUserDisplayActions(t)
  onMounted(() => {
    void loaders.loadStatistics()
    void loaders.getUserList()
  })
  onBeforeUnmount(() => { disposed.value = true })
  return { ...state, ...loaders, ...listActions, ...dialogActions, ...mutationActions, ...displayActions }
}
