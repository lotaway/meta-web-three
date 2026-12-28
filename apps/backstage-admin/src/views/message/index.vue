<script setup lang="ts">
import { ref, onMounted, reactive, computed } from 'vue'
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
import { DEFAULT_PAGE_SIZE, PAGE_SIZE_OPTIONS, MESSAGE_DURATION_SHORT } from '@/constants'
const { t } = useI18n()
const loading = ref(false)
const statistics = ref({
  total: 0,
  unread: 0,
  read: 0
})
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
const dialogTitle = ref('')
const notificationForm = reactive({
  userId: undefined as number | undefined,
  title: '',
  content: '',
  type: 'SYSTEM',
  relatedId: '',
  icon: '',
  imageUrl: ''
})
const notificationFormRef = ref()
const editingId = ref<number | undefined>()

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

const getReadStatusTagType = (status: number): 'success' | 'warning' | 'info' => {
  return status === 0 ? 'warning' : 'success'
}

const getReadStatusText = (status: number): string => {
  return status === 0 ? t('notificationPage.unread') : t('notificationPage.read')
}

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
  try {
    const res = await getNotificationStatisticsAPI()
    if (res.data) {
      statistics.value = res.data
    }
  } catch (error: unknown) {
    console.error('Failed to load statistics:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const getList = async () => {
  loading.value = true
  try {
    const res = await getNotificationListAPI(query)
    if (res.data) {
      notificationList.value = res.data.list || []
      selectedNotifications.value = []
      notificationTotal.value = res.data.total || 0
    }
  } catch (error: unknown) {
    console.error('Failed to load notification list:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    loading.value = false
  }
}

const handleQuery = () => {
  query.pageNum = 1
  getList()
}

const handleReset = () => {
  query.pageNum = 1
  query.userId = undefined
  query.title = ''
  query.type = ''
  query.readStatus = undefined
  query.startDate = ''
  query.endDate = ''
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

const handleRefresh = () => {
  getList()
  getStatistics()
}

const handleCreate = () => {
  dialogTitle.value = t('notificationPage.createNotification')
  editingId.value = undefined
  notificationForm.userId = undefined
  notificationForm.title = ''
  notificationForm.content = ''
  notificationForm.type = 'SYSTEM'
  notificationForm.relatedId = ''
  notificationForm.icon = ''
  notificationForm.imageUrl = ''
  dialogVisible.value = true
}

const handleEdit = (row: Notification) => {
  dialogTitle.value = t('app.edit') + ' Notification'
  editingId.value = row.id
  notificationForm.userId = row.userId
  notificationForm.title = row.title
  notificationForm.content = row.content
  notificationForm.type = row.type
  notificationForm.relatedId = row.relatedId || ''
  notificationForm.icon = row.icon || ''
  notificationForm.imageUrl = row.imageUrl || ''
  dialogVisible.value = true
}

const buildNotificationPayload = () => ({
  userId: notificationForm.userId,
  title: notificationForm.title,
  content: notificationForm.content,
  type: notificationForm.type,
  relatedId: notificationForm.relatedId || undefined,
  icon: notificationForm.icon || undefined,
  imageUrl: notificationForm.imageUrl || undefined
})

const handleSubmit = async () => {
  if (!notificationForm.title || !notificationForm.content) {
    ElMessage.warning('Please fill in required fields')
    return
  }

  try {
    await createNotificationAPI(buildNotificationPayload())
    ElMessage.success(t('message.operationSuccess'))
    dialogVisible.value = false
    getList()
    getStatistics()
  } catch (error) {
    console.error('Failed to create notification:', error)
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
  try {
    await confirmDeleteNotification()
    await deleteNotificationAPI(row.id)
    ElMessage.success(t('message.operationSuccess'))
    getList()
    getStatistics()
  } catch (error) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to delete notification:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  }
}

const confirmBatchDelete = async (count: number) => {
  await ElMessageBox.confirm(
    t('notificationMessages.batchDeleteConfirm', { count }),
    t('common.confirm'),
    { confirmButtonText: t('common.confirm'), cancelButtonText: t('notificationPage.cancel'), type: 'warning' }
  )
}

const handleBatchDelete = async () => {
  const selectedRows = selectedNotifications.value
  if (selectedRows.length === 0) {
    ElMessage.warning(t('notificationMessages.selectRequired'))
    return
  }

  try {
    await confirmBatchDelete(selectedRows.length)
    await batchDeleteNotificationAPI(selectedRows.map((item: Notification) => item.id))
    ElMessage.success(t('message.operationSuccess'))
    getList()
    getStatistics()
  } catch (error) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to batch delete notifications:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  }
}

const handleSelectionChange = (rows: Notification[]) => {
  selectedNotifications.value = rows
}

const formatDate = (date: string) => {
  if (!date) return '-'
  return new Date(date).toLocaleString()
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
          <el-input v-model="query.userId"  :placeholder="t('notificationPage.userId')" clearable style="width: 150px" />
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
      <el-button type="danger" :icon="Delete" @click="handleBatchDelete">{{ t('notificationPage.batchDelete') }}</el-button>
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
            <el-button type="danger" link @click="handleDelete(row as Notification)">{{ t('notificationPage.delete') }}</el-button>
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
      <el-form ref="notificationFormRef" :model="notificationForm" label-width="120px">
        <el-form-item  :label="t('notificationPage.userId')" required>
          <el-input v-model="notificationForm.userId"  :placeholder="t('notificationPage.enterUserId')" />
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
        <el-button type="primary" @click="handleSubmit">{{ t('notificationPage.submit') }}</el-button>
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