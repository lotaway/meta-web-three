<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount, computed } from 'vue'
import { useI18n } from 'vue-i18n'
import { ElMessage } from 'element-plus'
import { Search } from '@element-plus/icons-vue'
import {
  getLogisticsListAPI,
  updateLogisticsStatusAPI,
  type LogisticsOrder,
  type LogisticsQueryParam
} from '@/apis/logistics'
import { formatDateTime } from '@/utils/datetime'

const { t } = useI18n()

let disposed = false
let listRequestId = 0
const updatingTrackingNo = ref<string | null>(null)

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
})

const listQuery = ref<LogisticsQueryParam>({
  pageNum: 1,
  pageSize: 10
})

const list = ref<LogisticsOrder[]>([])
const listLoading = ref(true)
const total = ref(0)

const statusOptions = computed(() => [
  { label: t('logisticsMessages.statusCreated'), value: 'CREATED' },
  { label: t('logisticsMessages.statusPickedUp'), value: 'PICKED_UP' },
  { label: t('logisticsMessages.statusInTransit'), value: 'IN_TRANSIT' },
  { label: t('logisticsMessages.statusOutForDelivery'), value: 'OUT_FOR_DELIVERY' },
  { label: t('logisticsMessages.statusDelivered'), value: 'DELIVERED' },
  { label: t('logisticsMessages.statusException'), value: 'EXCEPTION' }
])

const getList = async () => {
  const requestId = ++listRequestId
  listLoading.value = true
  try {
    const response = await getLogisticsListAPI({ ...listQuery.value })
    if (disposed || requestId !== listRequestId) return
    list.value = response.data.records || []
    total.value = response.data.total || 0
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load logistics orders:', error)
    ElMessage.error(t('logisticsMessages.loadFailed'))
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}

onMounted(() => {
  getList()
})

const handleSearch = () => {
  listQuery.value.pageNum = 1
  getList()
}

const handleReset = () => {
  listQuery.value = {
    pageNum: 1,
    pageSize: 10
  }
  getList()
}

const handleUpdateStatus = async (row: LogisticsOrder, status: string) => {
  if (!row.trackingNo || updatingTrackingNo.value) return
  updatingTrackingNo.value = row.trackingNo
  try {
    await updateLogisticsStatusAPI(row.trackingNo, status)
    if (disposed) return
    ElMessage.success(t('logisticsMessages.statusUpdated'))
    await getList()
  } catch (error: unknown) {
    if (disposed) return
    console.error('Failed to update logistics status:', error)
    ElMessage.error(t('logisticsMessages.updateStatusFailed'))
  } finally {
    if (!disposed) updatingTrackingNo.value = null
  }
}

const getStatusLabel = (status: string) =>
  statusOptions.value.find(option => option.value === status)?.label || t('logisticsMessages.statusUnknown')

const handlePageChange = (pageNum: number) => {
  listQuery.value.pageNum = pageNum
  getList()
}

const handlePageSizeChange = (pageSize: number) => {
  listQuery.value.pageSize = pageSize
  listQuery.value.pageNum = 1
  getList()
}

type StatusTagType = 'primary' | 'success' | 'warning' | 'danger' | 'info'

const getStatusType = (status: string): StatusTagType => {
  const statusMap: Record<string, StatusTagType> = {
    CREATED: 'warning',
    PICKED_UP: 'primary',
    IN_TRANSIT: 'primary',
    OUT_FOR_DELIVERY: 'warning',
    DELIVERED: 'success',
    EXCEPTION: 'danger'
  }
  return statusMap[status] || 'info'
}
</script>

<template>
  <div class="logistics-container">
    <el-card class="search-card">
      <el-form :inline="true" :model="listQuery" class="search-form">
        <el-form-item  :label="t('logisticsMessages.trackingNo')">
          <el-input v-model="listQuery.trackingNo"  :placeholder="t('logisticsMessages.trackingNoPlaceholder')" clearable />
        </el-form-item>
        <el-form-item  :label="t('logisticsMessages.orderNo')">
          <el-input v-model="listQuery.orderNo"  :placeholder="t('logisticsMessages.orderNoPlaceholder')" clearable />
        </el-form-item>
        <el-form-item  :label="t('logisticsMessages.status')">
          <el-select v-model="listQuery.status"  :placeholder="t('logisticsMessages.selectStatus')" clearable>
            <el-option
              v-for="item in statusOptions"
              :key="item.value"
              :label="item.label"
              :value="item.value"
            />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('common.search') }}</el-button>
          <el-button @click="handleReset">{{ t('common.reset') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <el-table v-loading="listLoading" :data="list" border stripe>
        <el-table-column  :label="t('logisticsMessages.trackingNo')" prop="trackingNo" min-width="140" />
        <el-table-column  :label="t('logisticsMessages.orderNo')" prop="orderNo" min-width="120" />
        <el-table-column  :label="t('logisticsMessages.carrier')" prop="carrierName" min-width="100" />
        <el-table-column  :label="t('logisticsMessages.status')" min-width="100">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status)">
              {{ getStatusLabel(row.status) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column  :label="t('logisticsMessages.sender')" min-width="120">
          <template #default="{ row }">
            <div>{{ row.senderName }}</div>
            <div class="text-xs text-gray-500">{{ row.senderPhone }}</div>
          </template>
        </el-table-column>
        <el-table-column  :label="t('logisticsMessages.receiver')" min-width="120">
          <template #default="{ row }">
            <div>{{ row.receiverName }}</div>
            <div class="text-xs text-gray-500">{{ row.receiverPhone }}</div>
          </template>
        </el-table-column>
        <el-table-column  :label="t('logisticsMessages.freight')" prop="freight" min-width="100">
          <template #default="{ row }">
            {{ row.freight !== undefined ? `${row.freight.toFixed(2)}` : '-' }}
          </template>
        </el-table-column>
        <el-table-column  :label="t('logisticsMessages.createdAt')" min-width="160">
          <template #default="{ row }">
            {{ row.createdAt ? formatDateTime(row.createdAt) : '-' }}
          </template>
        </el-table-column>
        <el-table-column  :label="t('common.actions')" width="180" fixed="right">
          <template #default="{ row }">
            <el-button
              v-if="row.status === 'CREATED'"
              type="primary"
              size="small"
              :loading="updatingTrackingNo === row.trackingNo"
              @click="handleUpdateStatus(row as LogisticsOrder, 'PICKED_UP')"
            >
              {{ t('logisticsMessages.pickUp') }}
            </el-button>
            <el-button
              v-if="row.status === 'PICKED_UP'"
              type="primary"
              size="small"
              :loading="updatingTrackingNo === row.trackingNo"
              @click="handleUpdateStatus(row as LogisticsOrder, 'IN_TRANSIT')"
            >
              {{ t('logisticsMessages.inTransit') }}
            </el-button>
            <el-button
              v-if="row.status === 'IN_TRANSIT'"
              type="primary"
              size="small"
              :loading="updatingTrackingNo === row.trackingNo"
              @click="handleUpdateStatus(row as LogisticsOrder, 'OUT_FOR_DELIVERY')"
            >
              {{ t('logisticsMessages.outForDelivery') }}
            </el-button>
            <el-button
              v-if="row.status === 'OUT_FOR_DELIVERY'"
              type="success"
              size="small"
              :loading="updatingTrackingNo === row.trackingNo"
              @click="handleUpdateStatus(row as LogisticsOrder, 'DELIVERED')"
            >
              {{ t('logisticsMessages.delivered') }}
            </el-button>
            <el-button
              v-if="['CREATED', 'PICKED_UP', 'IN_TRANSIT', 'OUT_FOR_DELIVERY'].includes(row.status)"
              type="danger"
              size="small"
              :loading="updatingTrackingNo === row.trackingNo"
              @click="handleUpdateStatus(row as LogisticsOrder, 'EXCEPTION')"
            >
              {{ t('logisticsMessages.exception') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>
      <el-pagination
        v-model:current-page="listQuery.pageNum"
        v-model:page-size="listQuery.pageSize"
        :page-sizes="[10, 20, 50, 100]"
        :total="total"
        layout="total, sizes, prev, pager, next, jumper"
        @current-change="handlePageChange"
        @size-change="handlePageSizeChange"
      />
    </el-card>
  </div>
</template>

<style scoped>
.logistics-container {
  padding: 20px;
}

.search-card {
  margin-bottom: 20px;
}

.search-form {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}

.table-card {
  min-height: 400px;
}

.text-xs {
  font-size: 12px;
}

.text-gray-500 {
  color: #999;
}
</style>