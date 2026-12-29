import { ref, onMounted, onBeforeUnmount, reactive } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import type { FormInstance } from 'element-plus'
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
import { t } from '@/locales'

export const useUserManagement = () => {
const loading = ref(false)
let disposed = false
let statisticsRequestId = 0
let listRequestId = 0
let detailRequestId = 0
const statistics = ref<UserStatistics>({
  totalUsers: 0,
  activeUsers: 0,
  vipUsers: 0
})


const query = reactive<UserQueryParams>({
  pageNum: 1,
  pageSize: DEFAULT_PAGE_SIZE,
  keyword: '',
  typeId: undefined,
  email: ''
})

const userList = ref<User[]>([])
const userTotal = ref(0)


const selectedUsers = ref<User[]>([])
const handleSelectionChange = (rows: User[]) => {
  selectedUsers.value = rows
}


const dialogVisible = ref(false)
const dialogTitle = ref('')
const userForm = reactive<UpdateUserParams>({
  nickname: '',
  avatar: '',
  email: '',
  telephone: '',
  username: '',
  integration: 0,
  growth: 0,
  memberLevelId: undefined
})
const userFormRef = ref<FormInstance>()
const editingId = ref<number | undefined>()


const viewDialogVisible = ref(false)
const viewUser = ref<User | null>(null)


const getStatusTagType = (status: number): 'success' | 'info' | 'danger' | 'warning' => {
  const map: Record<string, 'success' | 'info' | 'danger' | 'warning'> = {
    '1': 'success',
    '0': 'danger'
  }
  return map[String(status)] || 'info'
}

const getStatusText = (status: number): string => {
  return status === 1 ? t('ums.userManagement.active') : t('ums.userManagement.inactive')
}

const getUserTypeText = (typeId: number): string => {
  const typeMap: Record<number, string> = {
    1: t('ums.userManagement.user'),
    2: t('ums.userManagement.vip'),
    3: t('ums.userManagement.partner'),
    4: t('ums.userManagement.admin')
  }
  return typeMap[typeId] || t('ums.userManagement.user')
}


const loadStatistics = async () => {
  if (disposed) return
  const requestId = ++statisticsRequestId
  try {
    const res = await getUserStatisticsAPI()
    if (!disposed && requestId === statisticsRequestId) statistics.value = res.data
  } catch (error: unknown) {
    if (!disposed && requestId === statisticsRequestId) {
      console.error('Failed to load user statistics:', error)
      ElMessage.error(t('ums.userManagement.loadStatisticsFailed'))
    }
  }
}


const getUserList = async () => {
  if (disposed) return
  const requestId = ++listRequestId
  const params = { ...query }
  loading.value = true
  try {
    const res = await getUserListAPI(params)
    if (!disposed && requestId === listRequestId) {
      userList.value = res.data.list
      userTotal.value = res.data.total
      selectedUsers.value = []
    }
  } catch (error: unknown) {
    if (!disposed && requestId === listRequestId) {
      console.error('Failed to load users:', error)
      ElMessage.error(t('ums.userManagement.loadListFailed'))
    }
  } finally {
    if (!disposed && requestId === listRequestId) loading.value = false
  }
}


const handleSearch = () => {
  query.pageNum = 1
  getUserList()
}


const handleReset = () => {
  query.keyword = ''
  query.typeId = undefined
  query.email = ''
  query.pageNum = 1
  getUserList()
}


const fillUserForm = (user: User) => {
  Object.assign(userForm, {
    nickname: user.nickname || '',
    avatar: user.avatar || '',
    email: user.email || '',
    telephone: user.telephone || '',
    username: user.username || '',
    integration: user.integration || 0,
    growth: user.growth || 0,
    memberLevelId: user.memberLevelId
  })
}


const handleEdit = async (row: User) => {
  const requestId = ++detailRequestId
  dialogTitle.value = t('ums.userManagement.editUser')
  editingId.value = row.id
  try {
    const res = await getUserByIdAPI(row.id)
    if (!disposed && requestId === detailRequestId && editingId.value === row.id) {
      fillUserForm(res.data)
      dialogVisible.value = true
    }
  } catch (error: unknown) {
    if (!disposed && requestId === detailRequestId) {
      console.error('Failed to load user for editing:', error)
      ElMessage.error(t('ums.userManagement.loadDetailsFailed'))
    }
  }
}


const handleView = async (row: User) => {
  const requestId = ++detailRequestId
  viewUser.value = null
  viewDialogVisible.value = true
  try {
    const res = await getUserByIdAPI(row.id)
    if (!disposed && requestId === detailRequestId) viewUser.value = res.data
  } catch (error: unknown) {
    if (!disposed && requestId === detailRequestId) {
      console.error('Failed to load user detail:', error)
      viewDialogVisible.value = false
      ElMessage.error(t('ums.userManagement.loadDetailsFailed'))
    }
  }
}


const handleSubmit = async () => {
  if (editingId.value == null) return
  
  try {
    await updateUserAPI(editingId.value, userForm)
    ElMessage.success(t('ums.userManagement.updateSuccess'))
    dialogVisible.value = false
    await getUserList()
  } catch (error: unknown) {
    console.error('Failed to update user:', error)
    ElMessage.error(t('ums.userManagement.updateFailed'))
  }
}


const handleStatusChange = async (row: User) => {
  const newStatus = row.status === 1 ? 0 : 1
  try {
    await ElMessageBox.confirm(
      t('ums.userManagement.statusConfirm', { action: newStatus === 1 ? t('ums.userManagement.activate') : t('ums.userManagement.deactivate') }),
      t('ums.userManagement.confirm'),
      {
        confirmButtonText: t('ums.userManagement.confirm'),
        cancelButtonText: t('ums.userManagement.cancel'),
        type: 'warning'
      }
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


const handleDelete = async (row: User) => {
  try {
    await ElMessageBox.confirm(
      t('ums.userManagement.deleteConfirm'),
      t('ums.userManagement.warning'),
      {
        confirmButtonText: t('ums.userManagement.delete'),
        cancelButtonText: t('ums.userManagement.cancel'),
        type: 'warning'
      }
    )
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

const confirmBatchDelete = () => ElMessageBox.confirm(
  t('ums.userManagement.batchDeleteConfirm', { count: selectedUsers.value.length }),
  t('ums.userManagement.warning'),
  {
    confirmButtonText: t('ums.userManagement.delete'),
    cancelButtonText: t('ums.userManagement.cancel'),
    type: 'warning'
  }
)


const handleBatchDelete = async () => {
  if (selectedUsers.value.length === 0) {
    ElMessage.warning(t('ums.userManagement.selectAtLeastOneUser'))
    return
  }
  try {
    await confirmBatchDelete()
    const selectedIds = selectedUsers.value.flatMap(user =>
      Number.isSafeInteger(user.id) && user.id > 0 ? [user.id] : []
    )
    if (!selectedIds.length) {
      ElMessage.warning(t('ums.userManagement.selectAtLeastOneUser'))
      return
    }
    await deleteUsersBatchAPI(selectedIds.join(','))
    ElMessage.success(t('ums.userManagement.batchDeleteSuccess'))
    await getUserList()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to batch delete users:', error)
      ElMessage.error(t('ums.userManagement.batchDeleteFailed'))
    }
  }
}

const handlePageChange = (page: number) => {
  query.pageNum = page
  getUserList()
}


const handleSizeChange = (size: number) => {
  query.pageSize = size
  query.pageNum = 1
  getUserList()
}


onMounted(() => {
  loadStatistics()
  getUserList()
})

onBeforeUnmount(() => {
  disposed = true
  statisticsRequestId += 1
  listRequestId += 1
  detailRequestId += 1
})

  return {
    loading,
    statistics,
    query,
    userList,
    userTotal,
    selectedUsers,
    handleSelectionChange,
    dialogVisible,
    dialogTitle,
    userForm,
    userFormRef,
    editingId,
    viewDialogVisible,
    viewUser,
    getStatusTagType,
    getStatusText,
    getUserTypeText,
    loadStatistics,
    getUserList,
    handleSearch,
    handleReset,
    fillUserForm,
    handleEdit,
    handleView,
    handleSubmit,
    handleStatusChange,
    handleDelete,
    confirmBatchDelete,
    handleBatchDelete,
    handlePageChange,
    handleSizeChange
  }
}
