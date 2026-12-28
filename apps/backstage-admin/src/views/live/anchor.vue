<script setup lang="ts">
import { ref, onBeforeUnmount, onMounted } from 'vue'
import { useI18n } from 'vue-i18n'
import { ElMessage } from 'element-plus'
import { Search, Plus } from '@element-plus/icons-vue'
import {
  getAnchorListAPI,
  createAnchorAPI,
  type Anchor,
  type AnchorQueryParam
} from '@/apis/live'

const { t } = useI18n()

const listQuery = ref<AnchorQueryParam>({
  pageNum: 1,
  pageSize: 10
})

const list = ref<Anchor[]>([])
const listLoading = ref(true)
const total = ref(0)

let disposed = false
let listRequestId = 0

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
})

const dialogVisible = ref(false)
const dialogLoading = ref(false)

const formData = ref({
  userId: 0,
  anchorName: '',
  avatar: '',
  description: ''
})

const getList = async () => {
  const requestId = ++listRequestId
  listLoading.value = true
  try {
    const response = await getAnchorListAPI(listQuery.value)
    if (disposed || requestId !== listRequestId) return
    list.value = response.data.data || []
    total.value = response.data.total || 0
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load live anchors:', error)
    ElMessage.error(t('liveMessages.loadAnchorsFailed'))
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

const handlePageChange = (page: number) => {
  listQuery.value.pageNum = page
  getList()
}

const handlePageSizeChange = (pageSize: number) => {
  listQuery.value.pageSize = pageSize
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
  formData.value = {
    userId: 0,
    anchorName: '',
    avatar: '',
    description: ''
  }
  dialogVisible.value = true
}

const validateAnchorForm = () => {
  if (!Number.isSafeInteger(formData.value.userId) || formData.value.userId <= 0) {
    ElMessage.warning(t('liveMessages.validUserId'))
    return false
  }
  if (!formData.value.anchorName.trim()) {
    ElMessage.warning(t('liveMessages.anchorNameRequired'))
    return false
  }
  return true
}

const buildAnchorPayload = () => ({
  userId: formData.value.userId,
  anchorName: formData.value.anchorName.trim(),
  avatar: formData.value.avatar.trim() || undefined,
  description: formData.value.description.trim() || undefined
})

const handleSubmit = async () => {
  if (dialogLoading.value || !validateAnchorForm()) return
  dialogLoading.value = true
  try {
    await createAnchorAPI(buildAnchorPayload())
    if (disposed) return
    ElMessage.success(t('liveMessages.createAnchorSuccess'))
    dialogVisible.value = false
    await getList()
  } catch (error: unknown) {
    if (disposed) return
    console.error('Failed to create live anchor:', error)
    ElMessage.error(t('liveMessages.createAnchorFailed'))
  } finally {
    if (!disposed) dialogLoading.value = false
  }
}

const formatTime = (time: string | undefined) => {
  if (!time) return '-'
  return time.replace('T', ' ').substring(0, 19)
}
</script>

<template>
  <div class="anchor-container">
    <el-card class="search-card">
      <el-form :inline="true" :model="listQuery" class="search-form">
        <el-form-item :label="t('liveMessages.anchorName')">
          <el-input v-model="listQuery.anchorName" :placeholder="t('liveMessages.enterAnchorName')" clearable />
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('liveMessages.search') }}</el-button>
          <el-button @click="handleReset">{{ t('liveMessages.reset') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <div class="toolbar">
        <el-button type="primary" :icon="Plus" @click="handleAdd">{{ t('liveMessages.addAnchor') }}</el-button>
      </div>

      <el-table v-loading="listLoading" :data="list" border stripe>
        <el-table-column prop="id" :label="t('liveMessages.id')" width="80" />
        <el-table-column prop="userId" :label="t('liveMessages.userId')" width="100" />
        <el-table-column prop="anchorName" :label="t('liveMessages.anchorName')" min-width="150" />
        <el-table-column prop="avatar" :label="t('liveMessages.avatar')" width="80">
          <template #default="{ row }">
            <el-avatar v-if="row.avatar" :src="row.avatar" :size="40" />
            <el-avatar v-else :size="40">{{ row.anchorName?.charAt(0) }}</el-avatar>
          </template>
        </el-table-column>
        <el-table-column prop="followerCount" :label="t('liveMessages.followers')" width="100" />
        <el-table-column prop="description" :label="t('liveMessages.description')" min-width="200" show-overflow-tooltip />
        <el-table-column prop="createdAt" :label="t('liveMessages.created')" width="180">
          <template #default="{ row }">
            {{ formatTime(row.createdAt) }}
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

    <el-dialog v-model="dialogVisible" :title="t('liveMessages.addAnchor')" width="min(500px, calc(100vw - 32px))" :close-on-click-modal="false">
      <el-form v-loading="dialogLoading" :model="formData" label-width="120px">
        <el-form-item :label="t('liveMessages.userId')">
          <el-input-number v-model="formData.userId" :min="1" style="width: 100%" />
        </el-form-item>
        <el-form-item :label="t('liveMessages.anchorName')">
          <el-input v-model="formData.anchorName" />
        </el-form-item>
        <el-form-item :label="t('liveMessages.avatar')">
          <el-input v-model="formData.avatar" :placeholder="t('liveMessages.imageUrl')" />
        </el-form-item>
        <el-form-item :label="t('liveMessages.description')">
          <el-input v-model="formData.description" type="textarea" :rows="3" />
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
.anchor-container {
  padding: 20px;
}

.search-card {
  margin-bottom: 20px;
}

.table-card .toolbar {
  margin-bottom: 15px;
}

.table-card :deep(.el-pagination) {
  justify-content: flex-end;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 16px;
}
</style>