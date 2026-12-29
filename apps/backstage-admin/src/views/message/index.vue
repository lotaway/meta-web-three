<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, reactive, ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { useI18n } from 'vue-i18n'
import { Search, Plus, Delete, Refresh } from '@element-plus/icons-vue'
import {
  getNotificationListAPI,
  getNotificationStatisticsAPI,
  createNotificationAPI,
  deleteNotificationAPI,
  batchDeleteNotificationAPI,
  type Notification,
  type NotificationQueryParam
} from '@/apis/message'
import { DEFAULT_PAGE_SIZE, PAGE_SIZE_OPTIONS } from '@/constants'

const { t } = useI18n()

const isValidId = (id: unknown): id is number =>
  typeof id === 'number' && Number.isSafeInteger(id) && id > 0

const isDismissed = (error: unknown) => error === 'cancel' || error === 'close'

const loading = ref(false)
const dialogLoading = ref(false)
const actionLoading = ref(false)
const statistics = ref({ total: 0, unread: 0, read: 0 })
const query = reactive<NotificationQueryParam>({
  pageNum: 1,
  pageSize: DEFAULT_PAGE_SIZE,
  userId: undefined,
  title: '',
  type: '',
  readStatus: undefined,
  startDate: '',
  endDate: ''
})
const notificationList = ref<Notification[]>([])
const selectedNotifications = ref<Notification[]>([])
const notificationTotal = ref(0)
const dialogVisible = ref(false)
const dialogTitle = computed(() => t('notificationPage.createNotification'))
const notificationForm = reactive({
  userId: undefined as number | undefined,
  title: '',
  content: '',
  type: 'SYSTEM',
  relatedId: '',
  icon: '',
  imageUrl: ''
})
const typeOptions = computed(() => [
  { label: t('notificationPage.typeSystem'), value: 'SYSTEM' },
  { label: t('notificationPage.typeOrder'), value: 'ORDER' },
  { label: t('notificationPage.typePayment'), value: 'PAYMENT' },
  { label: t('notificationPage.typeShipping'), value: 'SHIPPING' },
  { label: t('notificationPage.typePromotion'), value: 'PROMOTION' },
  { label: t('notificationPage.typeSecurity'), value: 'SECURITY' }
])
const readStatusOptions = computed(() => [
  { label: t('notificationPage.unread'), value: 0 },
  { label: t('notificationPage.read'), value: 1 }
])

let disposed = false
let listRequestId = 0
let statisticsRequestId = 0

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
  statisticsRequestId += 1
})

const getReadStatusTagType = (status: number): 'success' | 'warning' =>
  status === 0 ? 'warning' : 'success'

const getReadStatusText = (status: number) =>
  status === 0 ? t('notificationPage.unread') : t('notificationPage.read')

const getTypeTagType = (type: string): 'success' | 'warning' | 'danger' | 'info' | 'primary' => {
  const map: Record<string, 'success' | 'warning' | 'danger' | 'info' | 'primary'> = {
    SYSTEM: 'info',
    ORDER: 'primary',
    PAYMENT: 'success',
    SHIPPING: 'warning',
    PROMOTION: 'danger',
    SECURITY: 'warning'
  }
  return map[type] || 'info'
}

const getStatistics = async () => {
  const requestId = ++statisticsRequestId
  try {
    const response = await getNotificationStatisticsAPI()
    if (disposed || requestId !== statisticsRequestId) return
    if (response.data) statistics.value = response.data
  } catch (error: unknown) {
    if (disposed || requestId !== statisticsRequestId) return
    console.error('Failed to load notification statistics:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const getList = async () => {
  const requestId = ++listRequestId
  const params = { ...query }
  loading.value = true
  try {
    const response = await getNotificationListAPI(params)
    if (disposed || requestId !== listRequestId) return
    notificationList.value = response.data?.list ?? []
    notificationTotal.value = response.data?.total ?? 0
    selectedNotifications.value = []
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load notification list:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    if (!disposed && requestId === listRequestId) loading.value = false
  }
}

const handleQuery = () => {
  query.pageNum = 1
  getList()
}

const handleReset = () => {
  Object.assign(query, {
    pageNum: 1,
    pageSize: DEFAULT_PAGE_SIZE,
    userId: undefined,
    title: '',
    type: '',
    readStatus: undefined,
    startDate: '',
    endDate: ''
  })
  getList()
}

const handlePageChange = (page: number) => {
  query.pageNum = page
  getList()
}

const handleSizeChange = (size: number) => {
  query.pageSize = size
  query.pageNum = 1
  getList()
}

const handleRefresh = () => Promise.all([getList(), getStatistics()])

const handleCreate = () => {
  notificationForm.userId = undefined
  notificationForm.title = ''
  notificationForm.content = ''
  notificationForm.type = 'SYSTEM'
  notificationForm.relatedId = ''
  notificationForm.icon = ''
  notificationForm.imageUrl = ''
  dialogVisible.value = true
}

const buildNotificationPayload = () => ({
  userId: notificationForm.userId,
  title: notificationForm.title.trim(),
  content: notificationForm.content.trim(),
  type: notificationForm.type,
  relatedId: notificationForm.relatedId.trim() || undefined,
  icon: notificationForm.icon.trim() || undefined,
  imageUrl: notificationForm.imageUrl.trim() || undefined
})

const validateNotificationForm = () => {
  const validUser = notificationForm.userId === undefined || isValidId(notificationForm.userId)
  const validContent = Boolean(notificationForm.title.trim() && notificationForm.content.trim())
  if (validUser && validContent) return true
  ElMessage.warning(t(validUser ? 'notificationPage.fillRequiredFields' : 'notificationPage.validUserId'))
  return false
}

const reportNotificationCreateFailure = (error: unknown) => {
  console.error('Failed to create notification:', error)
  ElMessage.error(t('message.operationFailed'))
}

const handleSubmit = async () => {
  if (dialogLoading.value || !validateNotificationForm()) return
  dialogLoading.value = true
  try {
    await createNotificationAPI(buildNotificationPayload())
    if (disposed) return
    dialogVisible.value = false
    ElMessage.success(t('message.operationSuccess'))
    await Promise.all([getList(), getStatistics()])
  } catch (error: unknown) {
    if (!disposed) reportNotificationCreateFailure(error)
  } finally {
    if (!disposed) dialogLoading.value = false
  }
}

const confirmDeleteNotification = () => ElMessageBox.confirm(
  t('notificationMessages.deleteConfirm'),
  t('common.confirm'),
  {
    confirmButtonText: t('common.confirm'),
    cancelButtonText: t('notificationPage.cancel'),
    type: 'warning'
  }
)

const handleDelete = async (row: Notification) => {
  if (!isValidId(row.id) || actionLoading.value) return
  actionLoading.value = true
  try {
    await confirmDeleteNotification()
    await deleteNotificationAPI(row.id)
    if (disposed) return
    ElMessage.success(t('message.operationSuccess'))
    await Promise.all([getList(), getStatistics()])
  } catch (error: unknown) {
    if (disposed || isDismissed(error)) return
    console.error('Failed to delete notification:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    if (!disposed) actionLoading.value = false
  }
}

const confirmBatchDelete = (count: number) => ElMessageBox.confirm(
  t('notificationMessages.batchDeleteConfirm', { count }),
  t('common.confirm'),
  {
    confirmButtonText: t('common.confirm'),
    cancelButtonText: t('notificationPage.cancel'),
    type: 'warning'
  }
)

const getSelectedNotificationIds = () =>
  selectedNotifications.value.flatMap(item => isValidId(item.id) ? [item.id] : [])

const reportBatchDeleteFailure = (error: unknown) => {
  console.error('Failed to batch delete notifications:', error)
  ElMessage.error(t('message.operationFailed'))
}

const handleBatchDelete = async () => {
  if (actionLoading.value) return
  const ids = getSelectedNotificationIds()
  if (!ids.length) return ElMessage.warning(t('notificationMessages.selectRequired'))
  actionLoading.value = true
  try {
    await confirmBatchDelete(ids.length)
    await batchDeleteNotificationAPI(ids)
    if (!disposed) await Promise.all([getList(), getStatistics()])
    if (!disposed) ElMessage.success(t('message.operationSuccess'))
  } catch (error: unknown) {
    if (!disposed && !isDismissed(error)) reportBatchDeleteFailure(error)
  } finally {
    if (!disposed) actionLoading.value = false
  }
}

const handleSelectionChange = (rows: Notification[]) => {
  selectedNotifications.value = rows
}

const formatDate = (date: string) => {
  if (!date) return '-'
  const parsed = new Date(date)
  return Number.isNaN(parsed.getTime()) ? '-' : parsed.toLocaleString()
}

onMounted(() => {
  getList()
  getStatistics()
})
</script>

<template>
  <div class="notification-container">
    <el-row :gutter="20" class="statistics-row">
      <el-col :xs="24" :sm="12" :md="8">
        <el-card shadow="hover" class="statistics-card">
          <div class="statistics-content">
            <div class="statistics-label">{{ t('notificationPage.totalNotifications') }}</div>
            <div class="statistics-value">{{ statistics.total }}</div>
          </div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="8">
        <el-card shadow="hover" class="statistics-card">
          <div class="statistics-content">
            <div class="statistics-label">{{ t('notificationPage.unread') }}</div>
            <div class="statistics-value warning">{{ statistics.unread }}</div>
          </div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="8">
        <el-card shadow="hover" class="statistics-card">
          <div class="statistics-content">
            <div class="statistics-label">{{ t('notificationPage.read') }}</div>
            <div class="statistics-value success">{{ statistics.read }}</div>
          </div>
        </el-card>
      </el-col>
    </el-row>

    <el-card shadow="never" class="query-card">
      <el-form :inline="true" :model="query" class="query-form">
        <el-form-item  :label="t('notificationPage.userId')">
          <el-input v-model.number="query.userId" :placeholder="t('notificationPage.userId')" clearable />
        </el-form-item>
        <el-form-item  :label="t('notificationPage.title')">
          <el-input v-model="query.title"  :placeholder="t('notificationPage.title')" clearable style="width: 150px" />
        </el-form-item>
        <el-form-item  :label="t('notificationPage.type')">
          <el-select v-model="query.type"  :placeholder="t('notificationPage.select')" clearable style="width: 150px">
            <el-option v-for="item in typeOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item  :label="t('notificationPage.readStatus')">
          <el-select v-model="query.readStatus"  :placeholder="t('notificationPage.select')" clearable style="width: 120px">
            <el-option v-for="item in readStatusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item  :label="t('notificationPage.dateRange')">
          <el-date-picker
            v-model="query.startDate"
            type="date"
             :placeholder="t('notificationPage.startDate')"
            value-format="YYYY-MM-DD"
            style="width: 150px"
          />
          <span style="margin: 0 10px">-</span>
          <el-date-picker
            v-model="query.endDate"
            type="date"
             :placeholder="t('notificationPage.endDate')"
            value-format="YYYY-MM-DD"
            style="width: 150px"
          />
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleQuery">{{ t('app.search') }}</el-button>
          <el-button :icon="Refresh" @click="handleReset">{{ t('notificationPage.reset') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <div class="action-bar">
      <el-button type="primary" :icon="Plus" @click="handleCreate">{{ t('notificationPage.createNotification') }}</el-button>
      <el-button type="danger" :icon="Delete" :loading="actionLoading" @click="handleBatchDelete">{{ t('notificationPage.batchDelete') }}</el-button>
      <el-button :icon="Refresh" @click="handleRefresh">{{ t('notificationPage.refresh') }}</el-button>
    </div>

    <el-card shadow="never" class="table-card">
      <el-table v-loading="loading" :data="notificationList" stripe style="width: 100%" @selection-change="handleSelectionChange">
        <el-table-column type="selection" width="55" />
        <el-table-column prop="id"  :label="t('notificationPage.id')" width="80" />
        <el-table-column prop="userId"  :label="t('notificationPage.userId')" width="100" />
        <el-table-column prop="title"  :label="t('notificationPage.title')" min-width="150" show-overflow-tooltip />
        <el-table-column prop="content"  :label="t('notificationPage.content')" min-width="200" show-overflow-tooltip />
        <el-table-column prop="type"  :label="t('notificationPage.type')" width="120">
          <template #default="{ row }">
            <el-tag :type="getTypeTagType(row.type)">{{ row.type }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="readStatus"  :label="t('notificationPage.status')" width="100">
          <template #default="{ row }">
            <el-tag :type="getReadStatusTagType(row.readStatus)">{{ getReadStatusText(row.readStatus) }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="createTime"  :label="t('notificationPage.createTime')" width="180">
          <template #default="{ row }">
            {{ formatDate(row.createTime) }}
          </template>
        </el-table-column>
        <el-table-column  :label="t('notificationPage.actions')" width="120" fixed="right">
          <template #default="{ row }">
            <el-button type="danger" link :loading="actionLoading" @click="handleDelete(row as Notification)">{{ t('notificationPage.delete') }}</el-button>
          </template>
        </el-table-column>
      </el-table>

      <div class="pagination-container">
        <el-pagination
          v-model:current-page="query.pageNum"
          v-model:page-size="query.pageSize"
          :page-sizes="PAGE_SIZE_OPTIONS"
          :total="notificationTotal"
          layout="total, sizes, prev, pager, next, jumper"
          @size-change="handleSizeChange"
          @current-change="handlePageChange"
        />
      </div>
    </el-card>

    <el-dialog v-model="dialogVisible" :title="dialogTitle" width="min(600px, calc(100vw - 32px))">
      <el-form :model="notificationForm" label-width="120px">
        <el-form-item :label="t('notificationPage.userId')">
          <el-input v-model.number="notificationForm.userId" :placeholder="t('notificationPage.enterUserId')" clearable />
        </el-form-item>
        <el-form-item  :label="t('notificationPage.title')" required>
          <el-input v-model="notificationForm.title"  :placeholder="t('notificationPage.enterTitle')" />
        </el-form-item>
        <el-form-item  :label="t('notificationPage.content')" required>
          <el-input v-model="notificationForm.content" type="textarea" :rows="4"  :placeholder="t('notificationPage.enterContent')" />
        </el-form-item>
        <el-form-item  :label="t('notificationPage.type')">
          <el-select v-model="notificationForm.type" style="width: 100%">
            <el-option v-for="item in typeOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item  :label="t('notificationPage.relatedId')">
          <el-input v-model="notificationForm.relatedId"  :placeholder="t('notificationPage.relatedIdPlaceholder')" />
        </el-form-item>
        <el-form-item  :label="t('notificationPage.icon')">
          <el-input v-model="notificationForm.icon"  :placeholder="t('notificationPage.iconPlaceholder')" />
        </el-form-item>
        <el-form-item  :label="t('notificationPage.imageUrl')">
          <el-input v-model="notificationForm.imageUrl"  :placeholder="t('notificationPage.imageUrlPlaceholder')" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="dialogVisible = false">{{ t('notificationPage.cancel') }}</el-button>
        <el-button type="primary" :loading="dialogLoading" @click="handleSubmit">{{ t('notificationPage.submit') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.notification-container {
  padding: 20px;
}

.statistics-row {
  margin-bottom: 20px;
}

.statistics-card {
  text-align: center;
}

.statistics-content {
  padding: 10px;
}

.statistics-label {
  font-size: 14px;
  color: #666;
  margin-bottom: 8px;
}

.statistics-value {
  font-size: 28px;
  font-weight: bold;
}

.statistics-value.warning {
  color: #e6a23c;
}

.statistics-value.success {
  color: #67c23a;
}

.query-card {
  margin-bottom: 20px;
}

.query-form :deep(.el-form-item) {
  margin-bottom: 0;
}

.action-bar {
  margin-bottom: 20px;
}

.action-bar .el-button {
  margin-right: 10px;
}

.table-card {
  margin-bottom: 20px;
}

.pagination-container {
  display: flex;
  justify-content: flex-end;
  margin-top: 20px;
}
</style>