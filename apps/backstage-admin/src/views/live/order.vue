<script setup lang="ts">
import { ref, onBeforeUnmount, onMounted } from 'vue'
import { useI18n } from 'vue-i18n'
import { ElMessage } from 'element-plus'
import { Search } from '@element-plus/icons-vue'
import {
  getLiveRoomListAPI,
  getLiveOrdersByRoomAPI,
  type LiveRoom,
  type LiveOrder
} from '@/apis/live'

const { t } = useI18n()

const roomId = ref<number | undefined>()
const rooms = ref<LiveRoom[]>([])
const orders = ref<LiveOrder[]>([])
const loading = ref(false)

let disposed = false
let roomsRequestId = 0
let ordersRequestId = 0

onBeforeUnmount(() => {
  disposed = true
  roomsRequestId += 1
  ordersRequestId += 1
})

const isValidRoomId = (id: number | undefined): id is number =>
  typeof id === 'number' && Number.isSafeInteger(id) && id > 0

const getRooms = async () => {
  const requestId = ++roomsRequestId
  try {
    const response = await getLiveRoomListAPI({ pageNum: 1, pageSize: 100 })
    if (disposed || requestId !== roomsRequestId) return
    rooms.value = (response.data.data || []).filter(room => isValidRoomId(room.id))
  } catch (error: unknown) {
    if (disposed || requestId !== roomsRequestId) return
    console.error('Failed to load live rooms:', error)
    ElMessage.error(t('liveMessages.loadRoomsFailed'))
  }
}

const handleSearch = async () => {
  if (!isValidRoomId(roomId.value)) {
    ElMessage.warning(t('liveMessages.selectRoom'))
    return
  }
  const requestId = ++ordersRequestId
  loading.value = true
  try {
    const response = await getLiveOrdersByRoomAPI(roomId.value)
    if (disposed || requestId !== ordersRequestId) return
    orders.value = response.data || []
  } catch (error: unknown) {
    if (disposed || requestId !== ordersRequestId) return
    console.error('Failed to load live orders:', error)
    ElMessage.error(t('liveMessages.loadOrdersFailed'))
  } finally {
    if (!disposed && requestId === ordersRequestId) loading.value = false
  }
}

const getStatusType = (status: string): 'success' | 'warning' | 'info' | 'danger' | undefined => {
  const map: Record<string, 'success' | 'warning' | 'info' | 'danger'> = {
    'PENDING': 'warning',
    'PAID': 'success',
    'SHIPPED': 'info',
    'COMPLETED': 'success',
    'CANCELLED': 'danger'
  }
  return map[status]
}

const formatTime = (time: string | undefined) => {
  if (!time) return '-'
  return time.replace('T', ' ').substring(0, 19)
}

onMounted(() => {
  getRooms()
})
</script>

<template>
  <div class="order-container">
    <el-card class="search-card">
      <el-form :inline="true" class="search-form">
        <el-form-item  :label="t('liveMessages.room')">
          <el-select v-model="roomId"  :placeholder="t('liveMessages.selectRoom')" @change="handleSearch">
            <el-option v-for="room in rooms" :key="room.id || 0" :label="room.roomName" :value="room.id || 0" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('liveMessages.search') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <el-table v-loading="loading" :data="orders" border stripe>
        <el-table-column prop="id"  :label="t('liveMessages.orderId')" width="100" />
        <el-table-column prop="productId"  :label="t('liveMessages.productId')" width="100" />
        <el-table-column prop="productName"  :label="t('liveMessages.productName')" min-width="150" />
        <el-table-column prop="userId"  :label="t('liveMessages.userId')" width="100" />
        <el-table-column prop="userName"  :label="t('liveMessages.username')" width="120" />
        <el-table-column prop="quantity"  :label="t('liveMessages.quantity')" width="80" />
        <el-table-column prop="totalAmount"  :label="t('liveMessages.amount')" width="100">
          <template #default="{ row }">
            ${{ (row.totalAmount / 100).toFixed(2) }}
          </template>
        </el-table-column>
        <el-table-column prop="status"  :label="t('liveMessages.status')" width="100">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status || '')">{{ row.status }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="createdAt"  :label="t('liveMessages.created')" width="180">
          <template #default="{ row }">
            {{ formatTime(row.createdAt) }}
          </template>
        </el-table-column>
      </el-table>
    </el-card>
  </div>
</template>

<style scoped>
.order-container {
  padding: 20px;
}

.search-card {
  margin-bottom: 20px;
}
</style>