<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, reactive, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { ElMessage, ElMessageBox } from 'element-plus'
import type { FormRules } from 'element-plus'
import { Search, Plus, Refresh } from '@element-plus/icons-vue'
import {
  getGroupBuyActivityListAPI,
  getGroupBuyStatisticsAPI,
  createGroupBuyActivityAPI,
  updateGroupBuyActivityAPI,
  deleteGroupBuyActivityAPI,
  type GroupBuyActivity,
  type GroupBuyActivityQueryParams,
  type CreateGroupBuyActivityParams,
  type GroupBuyStatistics
} from '@/apis/groupBuying'
import { DEFAULT_PAGE_SIZE, PAGE_SIZE_OPTIONS } from '@/constants'

const { t } = useI18n()
const loading = ref(false)
const statisticsLoading = ref(false)
const dialogLoading = ref(false)
const actionLoadingId = ref<number | null>(null)
const activeTab = ref('activities')
const statistics = ref<GroupBuyStatistics>({
  totalActivities: 0,
  activeActivities: 0,
  totalTeams: 0,
  successTeams: 0,
  totalOrders: 0
})
const query = reactive<GroupBuyActivityQueryParams>({
  pageNum: 1,
  pageSize: DEFAULT_PAGE_SIZE,
  activityName: '',
  productId: undefined,
  status: undefined
})
const activityList = ref<GroupBuyActivity[]>([])
const activityTotal = ref(0)
const dialogVisible = ref(false)
const dialogTitle = ref('')
const activityForm = reactive<CreateGroupBuyActivityParams>({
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
const activityFormRef = ref()
const editingId = ref<number | null>(null)
const statusOptions = computed(() => [
  { label: t('groupBuying.statusActive'), value: 1 },
  { label: t('groupBuying.statusInactive'), value: 0 }
])
const activityRules = computed<FormRules>(() => ({
  activityName: [{ required: true, message: t('groupBuying.activityNameRequired'), trigger: 'blur' }],
  productId: [{ required: true, message: t('groupBuying.productIdRequired'), trigger: 'blur' }],
  productName: [{ required: true, message: t('groupBuying.productNameRequired'), trigger: 'blur' }],
  singlePrice: [{ required: true, message: t('groupBuying.singlePriceRequired'), trigger: 'blur' }],
  groupPrice: [{ required: true, message: t('groupBuying.groupPriceRequired'), trigger: 'blur' }],
  requiredQuantity: [{ required: true, message: t('groupBuying.requiredQuantityRequired'), trigger: 'blur' }],
  validityHours: [{ required: true, message: t('groupBuying.validityHoursRequired'), trigger: 'blur' }],
  startTime: [{ required: true, message: t('groupBuying.startTimeRequired'), trigger: 'change' }],
  endTime: [{ required: true, message: t('groupBuying.endTimeRequired'), trigger: 'change' }]
}))

let disposed = false
let listRequestId = 0
let statisticsRequestId = 0

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
  statisticsRequestId += 1
})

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

const loadStatistics = async () => {
  const requestId = ++statisticsRequestId
  statisticsLoading.value = true
  try {
    const response = await getGroupBuyStatisticsAPI()
    if (disposed || requestId !== statisticsRequestId) return
    statistics.value = response.data
  } catch (error: unknown) {
    if (disposed || requestId !== statisticsRequestId) return
    console.error('Failed to load group-buy statistics:', error)
    ElMessage.error(t('groupBuying.loadStatisticsFailed'))
  } finally {
    if (!disposed && requestId === statisticsRequestId) statisticsLoading.value = false
  }
}

const getActivityList = async () => {
  const requestId = ++listRequestId
  const params = { ...query }
  loading.value = true
  try {
    const response = await getGroupBuyActivityListAPI(params)
    if (disposed || requestId !== listRequestId) return
    activityList.value = response.data.list ?? []
    activityTotal.value = response.data.total ?? 0
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load group-buy activities:', error)
    ElMessage.error(t('groupBuying.loadActivitiesFailed'))
  } finally {
    if (!disposed && requestId === listRequestId) loading.value = false
  }
}

const handleSearch = () => {
  query.pageNum = 1
  getActivityList()
}

const handleReset = () => {
  query.activityName = ''
  query.productId = undefined
  query.status = undefined
  query.pageNum = 1
  getActivityList()
}

const handlePageChange = (page: number) => {
  query.pageNum = page
  getActivityList()
}

const handleSizeChange = (size: number) => {
  query.pageNum = 1
  query.pageSize = size
  getActivityList()
}

const resetActivityForm = () => {
  Object.assign(activityForm, {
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

const handleAdd = () => {
  dialogTitle.value = t('groupBuying.addActivity')
  editingId.value = null
  resetActivityForm()
  dialogVisible.value = true
}

const handleEdit = (row: GroupBuyActivity) => {
  if (!isValidId(row.id)) {
    ElMessage.warning(t('groupBuying.invalidActivityId'))
    return
  }
  dialogTitle.value = t('groupBuying.editActivity')
  editingId.value = row.id
  Object.assign(activityForm, {
    activityName: row.activityName,
    productId: row.productId,
    productName: row.productName,
    singlePrice: row.singlePrice,
    groupPrice: row.groupPrice,
    requiredQuantity: row.requiredQuantity,
    validityHours: row.validityHours,
    startTime: parseLocalDateTime(row.startTime),
    endTime: parseLocalDateTime(row.endTime),
    status: row.status
  })
  dialogVisible.value = true
}

const validateActivityForm = () => {
  if (!activityForm.activityName.trim() || !activityForm.productName.trim()) {
    ElMessage.warning(t('groupBuying.fillRequiredFields'))
    return false
  }
  if (!isValidId(activityForm.productId)) {
    ElMessage.warning(t('groupBuying.invalidProductId'))
    return false
  }
  if (
    !Number.isFinite(activityForm.singlePrice) ||
    activityForm.singlePrice <= 0 ||
    !Number.isFinite(activityForm.groupPrice) ||
    activityForm.groupPrice <= 0 ||
    activityForm.groupPrice >= activityForm.singlePrice
  ) {
    ElMessage.warning(t('groupBuying.invalidPriceRange'))
    return false
  }
  if (!Number.isSafeInteger(activityForm.requiredQuantity) || activityForm.requiredQuantity < 2 || activityForm.requiredQuantity > 100) {
    ElMessage.warning(t('groupBuying.invalidRequiredQuantity'))
    return false
  }
  if (!Number.isSafeInteger(activityForm.validityHours) || activityForm.validityHours < 1 || activityForm.validityHours > 168) {
    ElMessage.warning(t('groupBuying.invalidValidityHours'))
    return false
  }
  const startTime = new Date(activityForm.startTime).getTime()
  const endTime = new Date(activityForm.endTime).getTime()
  if (!Number.isFinite(startTime) || !Number.isFinite(endTime) || endTime <= startTime) {
    ElMessage.warning(t('groupBuying.invalidTimeRange'))
    return false
  }
  return true
}

const buildActivityPayload = (): CreateGroupBuyActivityParams => ({
  ...activityForm,
  activityName: activityForm.activityName.trim(),
  productName: activityForm.productName.trim()
})

const saveActivity = async (data: CreateGroupBuyActivityParams) => {
  if (editingId.value !== null) {
    if (!isValidId(editingId.value)) throw new Error('Invalid group-buy activity ID')
    await updateGroupBuyActivityAPI(editingId.value, data)
    return t('groupBuying.updateSuccess')
  }
  await createGroupBuyActivityAPI(data)
  return t('groupBuying.createSuccess')
}

const handleSubmit = async () => {
  if (dialogLoading.value || !activityFormRef.value) return
  try {
    await activityFormRef.value.validate()
  } catch {
    return
  }
  if (!validateActivityForm()) return
  dialogLoading.value = true
  try {
    const successMessage = await saveActivity(buildActivityPayload())
    if (disposed) return
    ElMessage.success(successMessage)
    dialogVisible.value = false
    await Promise.all([getActivityList(), loadStatistics()])
  } catch (error: unknown) {
    if (disposed) return
    console.error('Failed to save group-buy activity:', error)
    ElMessage.error(t('groupBuying.saveFailed'))
  } finally {
    if (!disposed) dialogLoading.value = false
  }
}

const handleDelete = async (row: GroupBuyActivity) => {
  if (!isValidId(row.id) || actionLoadingId.value !== null) {
    if (!isValidId(row.id)) ElMessage.warning(t('groupBuying.invalidActivityId'))
    return
  }
  const activityId = row.id
  actionLoadingId.value = activityId
  try {
    await ElMessageBox.confirm(t('groupBuying.confirmDelete'), t('common.warning'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await deleteGroupBuyActivityAPI(activityId)
    if (disposed) return
    ElMessage.success(t('groupBuying.deleteSuccess'))
    await Promise.all([getActivityList(), loadStatistics()])
  } catch (error: unknown) {
    if (disposed || isDismissed(error)) return
    console.error('Failed to delete group-buy activity:', error)
    ElMessage.error(t('groupBuying.deleteFailed'))
  } finally {
    if (!disposed) actionLoadingId.value = null
  }
}

const handleRefresh = () => Promise.all([getActivityList(), loadStatistics()])

const handleTabChange = (tab: string | number) => {
  activeTab.value = String(tab)
}

const getStatusTagType = (status: number): 'success' | 'info' | 'danger' | 'warning' =>
  status === 1 ? 'success' : 'info'

const getStatusText = (status: number) =>
  statusOptions.value.find(item => item.value === status)?.label ?? t('groupBuying.statusUnknown')

onMounted(() => {
  getActivityList()
  loadStatistics()
})
</script>


<template>
  <div class="group-buying-container">

    <el-row :gutter="20" class="statistics-row" v-loading="statisticsLoading">
      <el-col :xs="24" :sm="12" :md="5" :span="5">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-value">{{ statistics.totalActivities }}</div>
          <div class="stat-label">{{ t('groupBuying.totalActivities') }}</div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="5" :span="5">
        <el-card shadow="hover" class="stat-card active">
          <div class="stat-value">{{ statistics.activeActivities }}</div>
          <div class="stat-label">{{ t('groupBuying.activeActivities') }}</div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="5" :span="5">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-value">{{ statistics.totalTeams }}</div>
          <div class="stat-label">{{ t('groupBuying.totalTeams') }}</div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="5" :span="5">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-value">{{ statistics.successTeams }}</div>
          <div class="stat-label">{{ t('groupBuying.successTeams') }}</div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="4" :span="4">
        <el-card shadow="hover" class="stat-card">
          <div class="stat-value">{{ statistics.totalOrders }}</div>
          <div class="stat-label">{{ t('groupBuying.totalOrders') }}</div>
        </el-card>
      </el-col>
    </el-row>

    <el-tabs v-model="activeTab" @tab-change="handleTabChange">
      <el-tab-pane :label="t('groupBuying.activities')" name="activities">

        <el-card class="search-card">
          <el-form :inline="true" :model="query">
            <el-form-item :label="t('groupBuying.activityName')">
              <el-input v-model="query.activityName" :placeholder="t('groupBuying.activityNamePlaceholder')" clearable />
            </el-form-item>
            <el-form-item :label="t('groupBuying.status')">
              <el-select v-model="query.status" :placeholder="t('groupBuying.statusPlaceholder')" clearable>
                <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
              </el-select>
            </el-form-item>
            <el-form-item>
              <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('common.search') }}</el-button>
              <el-button :icon="Refresh" @click="handleReset">{{ t('common.reset') }}</el-button>
            </el-form-item>
          </el-form>
        </el-card>

        <el-card class="table-card">
          <div class="table-header">
            <el-button type="primary" :icon="Plus" @click="handleAdd">{{ t('common.add') }}</el-button>
            <el-button :icon="Refresh" @click="handleRefresh">{{ t('common.refresh') }}</el-button>
          </div>
          <el-table v-loading="loading" :data="activityList" stripe>
            <el-table-column prop="id" :label="t('groupBuying.id')" width="80" />
            <el-table-column prop="activityName" :label="t('groupBuying.activityName')" min-width="150" />
            <el-table-column prop="productName" :label="t('groupBuying.productName')" min-width="120" />
            <el-table-column prop="singlePrice" :label="t('groupBuying.singlePrice')" width="100">
              <template #default="{ row }">
                ¥{{ row.singlePrice }}
              </template>
            </el-table-column>
            <el-table-column prop="groupPrice" :label="t('groupBuying.groupPrice')" width="100">
              <template #default="{ row }">
                ¥{{ row.groupPrice }}
              </template>
            </el-table-column>
            <el-table-column prop="requiredQuantity" :label="t('groupBuying.requiredQuantity')" width="120" />
            <el-table-column prop="currentQuantity" :label="t('groupBuying.currentQuantity')" width="120" />
            <el-table-column prop="status" :label="t('groupBuying.status')" width="100">
              <template #default="{ row }">
                <el-tag :type="getStatusTagType(row.status)">
                  {{ getStatusText(row.status) }}
                </el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="startTime" :label="t('groupBuying.startTime')" width="160">
              <template #default="{ row }">
                {{ row.startTime ? row.startTime.replace('T', ' ') : '-' }}
              </template>
            </el-table-column>
            <el-table-column prop="endTime" :label="t('groupBuying.endTime')" width="160">
              <template #default="{ row }">
                {{ row.endTime ? row.endTime.replace('T', ' ') : '-' }}
              </template>
            </el-table-column>
            <el-table-column :label="t('common.actions')" width="150" fixed="right">
              <template #default="{ row }">
                <el-button link type="primary" size="small" :disabled="actionLoadingId !== null" @click="handleEdit(row as GroupBuyActivity)">{{ t('common.edit') }}</el-button>
                <el-button link type="danger" size="small" :loading="actionLoadingId === row.id" @click="handleDelete(row as GroupBuyActivity)">{{ t('common.delete') }}</el-button>
              </template>
            </el-table-column>
          </el-table>
          <el-pagination
            v-model:current-page="query.pageNum"
            v-model:page-size="query.pageSize"
            :page-sizes="PAGE_SIZE_OPTIONS"
            :total="activityTotal"
            layout="total, sizes, prev, pager, next, jumper"
            @size-change="handleSizeChange"
            @current-change="handlePageChange"
            class="pagination"
          />
        </el-card>
      </el-tab-pane>

      <el-tab-pane :label="t('groupBuying.teams')" name="teams">
        <el-card>
          <el-empty :description="t('groupBuying.comingSoon')" />
        </el-card>
      </el-tab-pane>

      <el-tab-pane :label="t('groupBuying.orders')" name="orders">
        <el-card>
          <el-empty :description="t('groupBuying.comingSoon')" />
        </el-card>
      </el-tab-pane>
    </el-tabs>

    <el-dialog v-model="dialogVisible" :title="dialogTitle" v-loading="dialogLoading" width="min(600px, calc(100vw - 32px))">
      <el-form ref="activityFormRef" :model="activityForm" label-width="140px" :rules="activityRules">
        <el-form-item :label="t('groupBuying.activityName')" prop="activityName">
          <el-input v-model="activityForm.activityName" :placeholder="t('groupBuying.activityNamePlaceholder')" />
        </el-form-item>
        <el-form-item :label="t('groupBuying.productId')" prop="productId">
          <el-input-number v-model="activityForm.productId" :min="1" :precision="0" />
        </el-form-item>
        <el-form-item :label="t('groupBuying.productName')" prop="productName">
          <el-input v-model="activityForm.productName" :placeholder="t('groupBuying.productNamePlaceholder')" />
        </el-form-item>
        <el-form-item :label="t('groupBuying.singlePrice')" prop="singlePrice">
          <el-input-number v-model="activityForm.singlePrice" :min="0" :precision="2" />
        </el-form-item>
        <el-form-item :label="t('groupBuying.groupPrice')" prop="groupPrice">
          <el-input-number v-model="activityForm.groupPrice" :min="0" :precision="2" />
        </el-form-item>
        <el-form-item :label="t('groupBuying.requiredQuantity')" prop="requiredQuantity">
          <el-input-number v-model="activityForm.requiredQuantity" :min="2" :max="100" :precision="0" />
        </el-form-item>
        <el-form-item :label="t('groupBuying.validityHours')" prop="validityHours">
          <el-input-number v-model="activityForm.validityHours" :min="1" :max="168" :precision="0" />
        </el-form-item>
        <el-form-item :label="t('groupBuying.startTime')" prop="startTime">
          <el-date-picker v-model="activityForm.startTime" type="datetime" value-format="YYYY-MM-DDTHH:mm:ss" :placeholder="t('groupBuying.startTimePlaceholder')" />
        </el-form-item>
        <el-form-item :label="t('groupBuying.endTime')" prop="endTime">
          <el-date-picker v-model="activityForm.endTime" type="datetime" value-format="YYYY-MM-DDTHH:mm:ss" :placeholder="t('groupBuying.endTimePlaceholder')" />
        </el-form-item>
        <el-form-item :label="t('groupBuying.status')" prop="status">
          <el-select v-model="activityForm.status">
            <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="dialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" :loading="dialogLoading" @click="handleSubmit">{{ t('common.submit') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.group-buying-container {
  padding: 20px;
}

.statistics-row {
  margin-bottom: 20px;
}

.stat-card {
  text-align: center;
}

.stat-card.active {
  border-top: 3px solid #67c23a;
}

.stat-value {
  font-size: 28px;
  font-weight: bold;
  color: #303133;
}

.stat-label {
  font-size: 14px;
  color: #909399;
  margin-top: 5px;
}

.search-card {
  margin-bottom: 20px;
}

.table-card {
  margin-bottom: 20px;
}

.table-header {
  display: flex;
  justify-content: space-between;
  margin-bottom: 16px;
}

.pagination {
  margin-top: 20px;
  justify-content: flex-end;
}
</style>
