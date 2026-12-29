<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount, reactive } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { useI18n } from 'vue-i18n'
import { Search, Refresh, Delete } from '@element-plus/icons-vue'
import {
  getUserStorageListAPI,
  deleteUserStorageAPI,
  getMediaStatisticsAPI,
  type UserStorage,
  type UserStorageQueryParam,
  type MediaStatistics,
} from '@/apis/media'
import { DEFAULT_PAGE_SIZE, PAGE_SIZE_OPTIONS } from '@/constants'

const { t } = useI18n()
const loading = ref(false)
const list = ref<UserStorage[]>([])
const total = ref(0)
const statistics = ref<MediaStatistics | null>(null)
let disposed = false
let statisticsRequestId = 0
let listRequestId = 0

const query = reactive<UserStorageQueryParam>({
  pageNum: 1,
  pageSize: DEFAULT_PAGE_SIZE,
})

const loadStatistics = async () => {
  if (disposed) return
  const requestId = ++statisticsRequestId
  try {
    const res = await getMediaStatisticsAPI()
    if (!disposed && requestId === statisticsRequestId) statistics.value = res.data
  } catch (error: unknown) {
    if (!disposed && requestId === statisticsRequestId) {
      console.error('[loadStatistics]', error)
      ElMessage.error(t('message.operationFailed'))
    }
  }
}

const getList = async () => {
  if (disposed) return
  const requestId = ++listRequestId
  const params = { ...query }
  loading.value = true
  try {
    const res = await getUserStorageListAPI(params)
    if (!disposed && requestId === listRequestId) {
      list.value = res.data.list
      total.value = res.data.total
    }
  } catch (error: unknown) {
    if (!disposed && requestId === listRequestId) {
      console.error('[getList]', error)
      ElMessage.error(t('message.operationFailed'))
    }
  } finally {
    if (!disposed && requestId === listRequestId) loading.value = false
  }
}

onMounted(() => { getList(); loadStatistics() })

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
  statisticsRequestId += 1
})

const handleSearch = () => { query.pageNum = 1; getList() }
const handleReset = () => { query.userId = undefined; query.pageNum = 1; getList() }

const handleDelete = async (row: UserStorage) => {
  if (!Number.isSafeInteger(row.id) || row.id <= 0) {
    ElMessage.error(t('message.operationFailed'))
    return
  }
  try {
    await ElMessageBox.confirm(t('mediaPage.deleteConfirm'), t('common.confirm'), {
      confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning',
    })
    await deleteUserStorageAPI(row.id)
    ElMessage.success(t('message.operationSuccess'))
    await Promise.all([getList(), loadStatistics()])
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('[handleDelete]', error)
      ElMessage.error(t('message.operationFailed'))
    }
  }
}

const formatBytes = (bytes: number): string => {
  if (!Number.isFinite(bytes) || bytes < 0) return '—'
  if (bytes === 0) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB']
  let i = 0
  let val = bytes
  while (val >= 1024 && i < units.length - 1) { val /= 1024; i++ }
  return `${val.toFixed(2)} ${units[i]}`
}
</script>

<template>
  <div class="media-container">
    <el-row :gutter="20" class="stat-row">
      <el-col :xs="24" :sm="12" :md="6">
        <el-card shadow="hover">
          <div class="stat-value">{{ statistics ? statistics.totalUsers : '—' }}</div>
          <div class="stat-label">{{ t('mediaPage.totalUsers') }}</div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="6">
        <el-card shadow="hover">
          <div class="stat-value">{{ statistics ? formatBytes(statistics.totalUsed) : '-' }}</div>
          <div class="stat-label">{{ t('mediaPage.totalStorageUsed') }}</div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="6">
        <el-card shadow="hover">
          <div class="stat-value">{{ statistics ? formatBytes(statistics.averageUsed) : '-' }}</div>
          <div class="stat-label">{{ t('mediaPage.averagePerUser') }}</div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="6">
        <el-card shadow="hover">
          <div class="stat-value">{{ statistics ? formatBytes(statistics.maxUsed) : '-' }}</div>
          <div class="stat-label">{{ t('mediaPage.maxUsed') }}</div>
        </el-card>
      </el-col>
    </el-row>

    <el-card class="search-card">
      <el-form :inline="true" :model="query">
        <el-form-item  :label="t('mediaPage.userId')">
          <el-input-number v-model="query.userId" :min="1" :clearable="true" style="width: 150px" />
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('mediaPage.search') }}</el-button>
          <el-button :icon="Refresh" @click="handleReset">{{ t('mediaPage.reset') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <el-table v-loading="loading" :data="list" border stripe>
        <el-table-column prop="id"  :label="t('mediaPage.id')" width="70" />
        <el-table-column prop="userId"  :label="t('mediaPage.userId')" width="90" />
        <el-table-column  :label="t('mediaPage.storageUsed')" min-width="150">
          <template #default="{ row }">{{ formatBytes(row.totalUsed) }}</template>
        </el-table-column>
        <el-table-column prop="createdAt"  :label="t('mediaPage.created')" width="170">
          <template #default="{ row }">{{ row.createdAt || '-' }}</template>
        </el-table-column>
        <el-table-column prop="updatedAt"  :label="t('mediaPage.updated')" width="170">
          <template #default="{ row }">{{ row.updatedAt || '-' }}</template>
        </el-table-column>
        <el-table-column  :label="t('mediaPage.actions')" width="100" fixed="right">
          <template #default="{ row }">
            <el-button link type="danger" size="small" :icon="Delete" @click="handleDelete(row as UserStorage)">{{ t('mediaPage.delete') }}</el-button>
          </template>
        </el-table-column>
      </el-table>
      <el-pagination
        v-model:current-page="query.pageNum"
        v-model:page-size="query.pageSize"
        :page-sizes="PAGE_SIZE_OPTIONS"
        :total="total"
        layout="total, sizes, prev, pager, next, jumper"
        @size-change="getList"
        @current-change="getList"
        class="pagination"
      />
    </el-card>
  </div>
</template>

<style scoped>
.media-container { padding: 20px; }
.stat-row { margin-bottom: 20px; }
.stat-value { font-size: 24px; font-weight: bold; color: #303133; text-align: center; }
.stat-label { font-size: 13px; color: #909399; text-align: center; margin-top: 8px; }
.search-card { margin-bottom: 20px; }
.table-card { margin-bottom: 20px; }
.pagination { margin-top: 20px; justify-content: flex-end; }
</style>
