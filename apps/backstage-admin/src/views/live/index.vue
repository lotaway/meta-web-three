<script setup lang="ts">
import { ref, onBeforeUnmount, onMounted, computed } from 'vue'
import { useI18n } from 'vue-i18n'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Search, Plus, View, VideoPause } from '@element-plus/icons-vue'
import {
  getLiveRoomListAPI,
  getLiveRoomByIdAPI,
  createAndStartLiveRoomAPI,
  endLiveRoomAPI,
  type LiveRoom,
  type LiveQueryParam
} from '@/apis/live'
import { formatDateTime } from '@/utils/datetime'

const { t } = useI18n()

const listQuery = ref<LiveQueryParam>({
  pageNum: 1,
  pageSize: 10
})

const list = ref<LiveRoom[]>([])
const listLoading = ref(true)
const total = ref(0)

let disposed = false
let listRequestId = 0
let detailRequestId = 0

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
  detailRequestId += 1
})

const dialogVisible = ref(false)
const dialogLoading = ref(false)
const viewMode = ref(false)

const formData = ref<LiveRoom>({
  id: undefined,
  anchorId: 0,
  anchorName: '',
  roomName: '',
  coverImage: '',
  description: '',
  status: 1,
  viewerCount: 0,
  startTime: '',
  endTime: ''
})

const statusOptions = computed(() => [
  { label: t('liveMessages.statusLive'), value: 1 },
  { label: t('liveMessages.statusEnded'), value: 2 }
])

const getList = async () => {
  const requestId = ++listRequestId
  listLoading.value = true
  try {
    const response = await getLiveRoomListAPI(listQuery.value)
    if (disposed || requestId !== listRequestId) return
    list.value = response.data.data || []
    total.value = response.data.total || 0
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load live rooms:', error)
    ElMessage.error(t('liveMessages.loadRoomsFailed'))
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

const handleAdd = () => {
  detailRequestId += 1
  dialogLoading.value = false
  viewMode.value = false
  formData.value = {
    id: undefined,
    anchorId: 0,
    anchorName: '',
    roomName: '',
    coverImage: '',
    description: '',
    status: 1,
    viewerCount: 0,
    startTime: '',
    endTime: ''
  }
  dialogVisible.value = true
}

const handleView = async (row: LiveRoom) => {
  if (typeof row.id !== 'number' || !Number.isSafeInteger(row.id) || row.id <= 0) return
  const requestId = ++detailRequestId
  formData.value = row
  viewMode.value = true
  dialogVisible.value = true
  dialogLoading.value = true
  try {
    const response = await getLiveRoomByIdAPI(row.id)
    if (disposed || requestId !== detailRequestId) return
    formData.value = response.data || row
  } catch (error: unknown) {
    if (disposed || requestId !== detailRequestId) return
    console.error('Failed to load live room details:', error)
    ElMessage.error(t('liveMessages.loadRoomDetailsFailed'))
  } finally {
    if (!disposed && requestId === detailRequestId) dialogLoading.value = false
  }
}

const confirmRoomAction = (message: string) => ElMessageBox.confirm(message, t('liveMessages.confirm'), {
  confirmButtonText: t('common.confirm'),
  cancelButtonText: t('common.cancel'),
  type: 'warning'
})

const validateRoomForm = () => {
  if (!Number.isSafeInteger(formData.value.anchorId) || formData.value.anchorId <= 0) {
    ElMessage.warning(t('liveMessages.validAnchorId'))
    return false
  }
  if (!formData.value.roomName.trim()) {
    ElMessage.warning(t('liveMessages.roomNameRequired'))
    return false
  }
  return true
}

const buildRoomPayload = () => ({
  anchorId: formData.value.anchorId,
  roomName: formData.value.roomName.trim(),
  coverImage: formData.value.coverImage?.trim() || undefined,
  description: formData.value.description?.trim() || undefined
})

const handleSubmit = async () => {
  if (dialogLoading.value || !validateRoomForm()) return
  dialogLoading.value = true
  try {
    await createAndStartLiveRoomAPI(buildRoomPayload())
    if (disposed) return
    ElMessage.success(t('liveMessages.startRoomSuccess'))
    dialogVisible.value = false
    await getList()
  } catch (error: unknown) {
    if (disposed) return
    console.error('Failed to create and start live room:', error)
    ElMessage.error(t('liveMessages.startRoomFailed'))
  } finally {
    if (!disposed) dialogLoading.value = false
  }
}

const handleEndLive = async (row: LiveRoom) => {
  if (typeof row.id !== 'number' || !Number.isSafeInteger(row.id) || row.id <= 0 || row.status !== 1) return
  try {
    await confirmRoomAction(t('liveMessages.endRoomConfirm', { roomName: row.roomName }))
    await endLiveRoomAPI(row.id)
    if (disposed) return
    ElMessage.success(t('liveMessages.endRoomSuccess'))
    await getList()
  } catch (error: unknown) {
    if (disposed || error === 'cancel' || error === 'close') return
    console.error('Failed to end live room:', error)
    ElMessage.error(t('liveMessages.endRoomFailed'))
  }
}

const getStatusType = (status: number): 'success' | 'warning' | 'info' | 'danger' | undefined => {
  const map: Record<number, 'success' | 'warning' | 'info' | 'danger'> = {
    1: 'success',
    2: 'warning'
  }
  return map[status]
}

const formatStatus = (status: number) =>
  statusOptions.value.find(item => item.value === status)?.label || t('liveMessages.unknownStatus')

const formatTime = (time: string | undefined) => {
  if (!time) return '-'
  return formatDateTime(time)
}
</script>

<template>
  <div class="live-room-container">
    <el-card class="search-card">
      <el-form :inline="true" :model="listQuery" class="search-form">
        <el-form-item  :label="t('liveMessages.status')">
          <el-select v-model="listQuery.status"  :placeholder="t('liveMessages.selectStatus')" clearable>
            <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item  :label="t('liveMessages.roomName')">
          <el-input v-model="listQuery.roomName"  :placeholder="t('liveMessages.enterRoomName')" clearable />
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('liveMessages.search') }}</el-button>
          <el-button @click="handleReset">{{ t('liveMessages.reset') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <div class="toolbar">
        <el-button type="primary" :icon="Plus" @click="handleAdd">{{ t('liveMessages.addRoom') }}</el-button>
      </div>

      <el-table v-loading="listLoading" :data="list" border stripe>
        <el-table-column prop="id"  :label="t('liveMessages.id')" width="80" />
        <el-table-column prop="roomName"  :label="t('liveMessages.roomName')" min-width="150" />
        <el-table-column prop="anchorId"  :label="t('liveMessages.anchorId')" width="120" />
        <el-table-column prop="viewerCount"  :label="t('liveMessages.viewers')" width="100" />
        <el-table-column prop="status"  :label="t('liveMessages.status')" width="100">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status)">{{ formatStatus(row.status) }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="startTime"  :label="t('liveMessages.startTime')" width="180">
          <template #default="{ row }">
            {{ formatTime(row.startTime) }}
          </template>
        </el-table-column>
        <el-table-column prop="endTime"  :label="t('liveMessages.endTime')" width="180">
          <template #default="{ row }">
            {{ formatTime(row.endTime) }}
          </template>
        </el-table-column>
        <el-table-column prop="createTime"  :label="t('liveMessages.created')" width="180">
          <template #default="{ row }">
            {{ formatTime(row.createdAt) }}
          </template>
        </el-table-column>
        <el-table-column  :label="t('liveMessages.actions')" width="200" fixed="right">
          <template #default="{ row }">
            <el-button link type="primary" size="small" @click="handleView(row as LiveRoom)">{{ t('liveMessages.view') }}</el-button>
            <el-button v-if="row.status === 1" link type="warning" size="small" :icon="VideoPause" @click="handleEndLive(row as LiveRoom)">{{ t('liveMessages.end') }}</el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>

    <el-dialog
      v-model="dialogVisible"
      :title="viewMode ? t('liveMessages.roomDetails') : t('liveMessages.addRoom')"
      width="min(600px, calc(100vw - 32px))"
      :close-on-click-modal="false"
    >
      <el-form v-loading="dialogLoading" :model="formData" label-width="120px">
        <el-row :gutter="20">
          <el-col :xs="24" :md="12">
            <el-form-item  :label="t('liveMessages.roomName')">
              <el-input v-model="formData.roomName" :disabled="viewMode" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :md="12">
            <el-form-item  :label="t('liveMessages.anchorId')">
              <el-input-number v-model="formData.anchorId" :min="1" :disabled="viewMode" style="width: 100%" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :xs="24" :md="12">
            <el-form-item  :label="t('liveMessages.coverImage')">
              <el-input v-model="formData.coverImage" :disabled="viewMode" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :md="12">
            <el-form-item v-if="viewMode" :label="t('liveMessages.status')">
              <el-tag :type="getStatusType(formData.status)">{{ formatStatus(formData.status) }}</el-tag>
            </el-form-item>
          </el-col>
        </el-row>
        <el-form-item  :label="t('liveMessages.description')">
          <el-input v-model="formData.description" type="textarea" :rows="3" :disabled="viewMode" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="dialogVisible = false">{{ t('common.close') }}</el-button>
        <el-button v-if="!viewMode" type="primary" :loading="dialogLoading" @click="handleSubmit">
          {{ t('liveMessages.addAndStartRoom') }}
        </el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.live-room-container {
  padding: 20px;
}

.search-card {
  margin-bottom: 20px;
}

.table-card .toolbar {
  margin-bottom: 15px;
}
</style>