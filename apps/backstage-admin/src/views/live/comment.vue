<script setup lang="ts">
import { ref, onBeforeUnmount, onMounted } from 'vue'
import { useI18n } from 'vue-i18n'
import { ElMessage } from 'element-plus'
import { Search } from '@element-plus/icons-vue'
import {
  getLiveRoomListAPI,
  getLiveCommentsByRoomAPI,
  postCommentAPI,
  type LiveRoom,
  type LiveComment
} from '@/apis/live'

const { t } = useI18n()

const roomId = ref<number | undefined>()
const rooms = ref<LiveRoom[]>([])
const comments = ref<LiveComment[]>([])
const loading = ref(false)

const dialogVisible = ref(false)
const dialogLoading = ref(false)

let disposed = false
let roomsRequestId = 0
let commentsRequestId = 0

onBeforeUnmount(() => {
  disposed = true
  roomsRequestId += 1
  commentsRequestId += 1
})

const isValidRoomId = (id: number | undefined): id is number =>
  typeof id === 'number' && Number.isSafeInteger(id) && id > 0

const formData = ref({
  roomId: 0,
  userId: 0,
  userName: '',
  content: ''
})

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
  const requestId = ++commentsRequestId
  loading.value = true
  try {
    const response = await getLiveCommentsByRoomAPI(roomId.value)
    if (disposed || requestId !== commentsRequestId) return
    comments.value = response.data || []
  } catch (error: unknown) {
    if (disposed || requestId !== commentsRequestId) return
    console.error('Failed to load live comments:', error)
    ElMessage.error(t('liveMessages.loadCommentsFailed'))
  } finally {
    if (!disposed && requestId === commentsRequestId) loading.value = false
  }
}

const handleAdd = () => {
  if (!isValidRoomId(roomId.value)) {
    ElMessage.warning(t('liveMessages.selectRoom'))
    return
  }
  formData.value = {
    roomId: roomId.value,
    userId: 0,
    userName: '',
    content: ''
  }
  dialogVisible.value = true
}

const validateComment = () => {
  if (!Number.isSafeInteger(formData.value.userId) || formData.value.userId <= 0) {
    ElMessage.warning(t('liveMessages.validUserId'))
    return false
  }
  if (!formData.value.userName.trim()) {
    ElMessage.warning(t('liveMessages.usernameRequired'))
    return false
  }
  if (!formData.value.content.trim()) {
    ElMessage.warning(t('liveMessages.contentRequired'))
    return false
  }
  return true
}

const handleSubmit = async () => {
  if (dialogLoading.value || !validateComment()) return
  dialogLoading.value = true
  try {
    await postCommentAPI(formData.value)
    if (disposed) return
    ElMessage.success(t('liveMessages.postCommentSuccess'))
    dialogVisible.value = false
    await handleSearch()
  } catch (error: unknown) {
    if (disposed) return
    console.error('Failed to post live comment:', error)
    ElMessage.error(t('liveMessages.postCommentFailed'))
  } finally {
    if (!disposed) dialogLoading.value = false
  }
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
  <div class="comment-container">
    <el-card class="search-card">
      <el-form :inline="true" class="search-form">
        <el-form-item  :label="t('liveMessages.room')">
          <el-select v-model="roomId"  :placeholder="t('liveMessages.selectRoom')" @change="handleSearch">
            <el-option v-for="room in rooms" :key="room.id || 0" :label="room.roomName" :value="room.id || 0" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('liveMessages.search') }}</el-button>
          <el-button type="success" :disabled="!isValidRoomId(roomId)" @click="handleAdd">{{ t('liveMessages.postComment') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <el-table v-loading="loading" :data="comments" border stripe>
        <el-table-column prop="id"  :label="t('liveMessages.id')" width="80" />
        <el-table-column prop="userId"  :label="t('liveMessages.userId')" width="100" />
        <el-table-column prop="userName"  :label="t('liveMessages.username')" width="120" />
        <el-table-column prop="content"  :label="t('liveMessages.content')" min-width="300" show-overflow-tooltip />
        <el-table-column prop="createdAt"  :label="t('liveMessages.time')" width="180">
          <template #default="{ row }">
            {{ formatTime(row.createdAt) }}
          </template>
        </el-table-column>
      </el-table>
    </el-card>

    <el-dialog v-model="dialogVisible"  :title="t('liveMessages.postComment')" width="min(500px, calc(100vw - 32px))" :close-on-click-modal="false">
      <el-form v-loading="dialogLoading" :model="formData" label-width="100px">
        <el-form-item  :label="t('liveMessages.roomId')">
          <el-input v-model="formData.roomId" disabled />
        </el-form-item>
        <el-form-item  :label="t('liveMessages.userId')">
          <el-input-number v-model="formData.userId" :min="1" style="width: 100%" />
        </el-form-item>
        <el-form-item  :label="t('liveMessages.username')">
          <el-input v-model="formData.userName" />
        </el-form-item>
        <el-form-item  :label="t('liveMessages.content')">
          <el-input v-model="formData.content" type="textarea" :rows="3" />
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
.comment-container {
  padding: 20px;
}

.search-card {
  margin-bottom: 20px;
}
</style>