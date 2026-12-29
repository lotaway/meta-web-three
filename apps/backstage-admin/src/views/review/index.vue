<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount, computed } from 'vue'
import { useI18n } from 'vue-i18n'
import { ElMessage, ElMessageBox } from 'element-plus'
import { getErrorMessage } from '@/utils/errorBoundary'
import { Search, View, Check, Close, ChatLineRound } from '@element-plus/icons-vue'
import {
  getReviewListAPI,
  getReviewByIdAPI,
  approveReviewAPI,
  rejectReviewAPI,
  replyReviewAPI,
  type Review,
  type ReviewQueryParam
} from '@/apis/review'

const { t } = useI18n()

const listQuery = ref<ReviewQueryParam>({
  pageNum: 1,
  pageSize: 10
})

const list = ref<Review[]>([])
const listLoading = ref(true)
const total = ref(0)
let disposed = false
let listRequestId = 0
let detailRequestId = 0

const viewDialogVisible = ref(false)
const replyDialogVisible = ref(false)
const viewLoading = ref(false)
const replyLoading = ref(false)
const currentReview = ref<Review>({})

const statusOptions = computed(() => [
  { value: 0, label: t('reviewMessages.statusPending') },
  { value: 1, label: t('reviewMessages.statusApproved') },
  { value: 2, label: t('reviewMessages.statusRejected') },
])

const getStatusLabel = (status: number) => {
  switch (status) {
    case 0: return t('reviewMessages.statusPending')
    case 1: return t('reviewMessages.statusApproved')
    case 2: return t('reviewMessages.statusRejected')
    default: return t('reviewMessages.statusUnknown')
  }
}

const getStatusType = (status: number) => {
  switch (status) {
    case 0: return 'warning'
    case 1: return 'success'
    case 2: return 'danger'
    default: return 'info'
  }
}

const fetchList = async () => {
  if (disposed) return
  const requestId = ++listRequestId
  const params = { ...listQuery.value }
  listLoading.value = true
  try {
    const response = await getReviewListAPI(params)
    if (!disposed && requestId === listRequestId) {
      list.value = response.data.records || []
      total.value = response.data.total || 0
    }
  } catch (error: unknown) {
    if (!disposed && requestId === listRequestId) {
      console.error('Failed to load reviews:', error)
      ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
    }
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}

const handleSearch = () => {
  listQuery.value.pageNum = 1
  fetchList()
}

const handleReset = () => {
  listQuery.value = {
    pageNum: 1,
    pageSize: 10
  }
  fetchList()
}

const handleView = async (row: Review) => {
  if (!row.id || !Number.isSafeInteger(row.id) || row.id <= 0) return
  const requestId = ++detailRequestId
  viewLoading.value = true
  viewDialogVisible.value = true
  try {
    const response = await getReviewByIdAPI(row.id)
    if (!disposed && requestId === detailRequestId) currentReview.value = response.data || {}
  } catch (error: unknown) {
    if (!disposed && requestId === detailRequestId) {
      console.error('Failed to load review detail:', error)
      viewDialogVisible.value = false
      ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
    }
  } finally {
    if (!disposed && requestId === detailRequestId) viewLoading.value = false
  }
}

const handleApprove = async (row: Review) => {
  try {
    if (!row.id || !Number.isSafeInteger(row.id) || row.id <= 0) return
    await ElMessageBox.confirm(t('reviewMessages.approveConfirm'), t('common.confirm'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning',
    })
    await approveReviewAPI(row.id)
    ElMessage.success(t('message.operationSuccess'))
    fetchList()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to approve review:', error)
      ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
    }
  }
}

const handleReject = async (row: Review) => {
  try {
    if (!row.id || !Number.isSafeInteger(row.id) || row.id <= 0) return
    await ElMessageBox.confirm(t('reviewMessages.rejectConfirm'), t('common.confirm'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning',
    })
    await rejectReviewAPI(row.id)
    ElMessage.success(t('message.operationSuccess'))
    fetchList()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to reject review:', error)
      ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
    }
  }
}

const replyContent = ref('')

const handleReply = (row: Review) => {
  if (!row.id || !Number.isSafeInteger(row.id) || row.id <= 0) return
  currentReview.value = { ...row }
  replyContent.value = row.replyContent || ''
  replyDialogVisible.value = true
}

const getValidReviewReplyId = () => {
  const reviewId = currentReview.value.id
  return typeof reviewId === 'number' && Number.isSafeInteger(reviewId) && reviewId > 0 ? reviewId : null
}

const reportReviewReplyFailure = (error: unknown) => {
  console.error('Failed to reply to review:', error)
  ElMessage.error(getErrorMessage(error, t('message.operationFailed')))
}

const submitReply = async () => {
  if (replyLoading.value) return
  if (!replyContent.value.trim()) return ElMessage.warning(t('reviewMessages.replyRequired'))
  const reviewId = getValidReviewReplyId()
  if (reviewId === null) return
  replyLoading.value = true
  try {
    await replyReviewAPI({ reviewId, content: replyContent.value.trim() })
    if (disposed) return
    ElMessage.success(t('message.operationSuccess'))
    replyDialogVisible.value = false
    fetchList()
  } catch (error: unknown) {
    if (!disposed) reportReviewReplyFailure(error)
  } finally {
    if (!disposed) replyLoading.value = false
  }
}

const handleSizeChange = (val: number) => {
  listQuery.value.pageSize = val
  listQuery.value.pageNum = 1
  fetchList()
}

const handleCurrentChange = (val: number) => {
  listQuery.value.pageNum = val
  fetchList()
}

const formatDate = (dateStr?: string) => {
  if (!dateStr) return '-'
  const date = new Date(dateStr)
  return date.toLocaleString()
}

const renderRating = (rating: number) => {
  return '★'.repeat(rating) + '☆'.repeat(5 - rating)
}

onMounted(() => {
  fetchList()
})

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
  detailRequestId += 1
})
</script>

<template>
  <div class="review-container">
    <el-card class="filter-card">
      <el-form :inline="true" :model="listQuery" class="filter-form">
        <el-form-item :label="t('reviewMessages.status')">
          <el-select v-model="listQuery.status"  :placeholder="t('reviewMessages.allStatuses')" clearable style="width: 150px">
            <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('reviewMessages.productId')">
          <el-input-number v-model="listQuery.productId" :min="1" :placeholder="t('reviewMessages.productId')" clearable style="width: 150px" />
        </el-form-item>
        <el-form-item :label="t('reviewMessages.storeId')">
          <el-input-number v-model="listQuery.storeId" :min="1" :placeholder="t('reviewMessages.storeId')" clearable style="width: 150px" />
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('common.search') }}</el-button>
          <el-button @click="handleReset">{{ t('common.reset') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <el-table v-loading="listLoading" :data="list" stripe>
        <el-table-column prop="id" :label="t('common.id')" width="80" />
        <el-table-column prop="productId" :label="t('reviewMessages.productId')" width="100" />
        <el-table-column prop="userNickname" :label="t('reviewMessages.user')" width="120" />
        <el-table-column :label="t('reviewMessages.rating')" width="120">
          <template #default="{ row }">
            <span class="rating">{{ renderRating(row.rating || 0) }}</span>
          </template>
        </el-table-column>
        <el-table-column prop="content" :label="t('reviewMessages.content')" min-width="200" show-overflow-tooltip />
        <el-table-column prop="likeCount" :label="t('reviewMessages.likes')" width="80" />
        <el-table-column prop="replyCount" :label="t('reviewMessages.replies')" width="80" />
        <el-table-column :label="t('reviewMessages.status')" width="100">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status || 0)">
              {{ getStatusLabel(row.status || 0) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column :label="t('reviewMessages.createTime')" width="160">
          <template #default="{ row }">
            {{ formatDate(row.createTime) }}
          </template>
        </el-table-column>
        <el-table-column :label="t('common.actions')" width="200" fixed="right">
          <template #default="{ row }">
            <el-button link type="primary" :icon="View" @click="handleView(row)">{{ t('common.view') }}</el-button>
            <el-button link type="success" :icon="Check" @click="handleApprove(row)" v-if="row.status === 0">{{ t('reviewMessages.approve') }}</el-button>
            <el-button link type="danger" :icon="Close" @click="handleReject(row)" v-if="row.status === 0">{{ t('reviewMessages.reject') }}</el-button>
            <el-button link type="warning" :icon="ChatLineRound" @click="handleReply(row)">{{ t('reviewMessages.reply') }}</el-button>
          </template>
        </el-table-column>
      </el-table>

      <el-pagination
        v-model:current-page="listQuery.pageNum"
        v-model:page-size="listQuery.pageSize"
        :page-sizes="[10, 20, 50, 100]"
        :total="total"
        layout="total, sizes, prev, pager, next, jumper"
        @size-change="handleSizeChange"
        @current-change="handleCurrentChange"
        style="margin-top: 20px"
      />
    </el-card>

    <el-dialog v-model="viewDialogVisible"  :title="t('reviewMessages.details')" width="min(600px, calc(100vw - 32px))">
      <div v-loading="viewLoading">
        <el-descriptions :column="2" border>
          <el-descriptions-item  :label="t('common.id')">{{ currentReview.id }}</el-descriptions-item>
          <el-descriptions-item  :label="t('reviewMessages.productId')">{{ currentReview.productId }}</el-descriptions-item>
          <el-descriptions-item  :label="t('reviewMessages.user')">{{ currentReview.userNickname }}</el-descriptions-item>
          <el-descriptions-item  :label="t('reviewMessages.store')">{{ currentReview.storeName }}</el-descriptions-item>
          <el-descriptions-item  :label="t('reviewMessages.rating')" :span="2">
            <span class="rating">{{ renderRating(currentReview.rating || 0) }}</span>
          </el-descriptions-item>
          <el-descriptions-item  :label="t('reviewMessages.content')" :span="2">{{ currentReview.content }}</el-descriptions-item>
          <el-descriptions-item  :label="t('reviewMessages.images')" :span="2">{{ currentReview.images || '-' }}</el-descriptions-item>
          <el-descriptions-item  :label="t('reviewMessages.likes')">{{ currentReview.likeCount }}</el-descriptions-item>
          <el-descriptions-item  :label="t('reviewMessages.replies')">{{ currentReview.replyCount }}</el-descriptions-item>
          <el-descriptions-item  :label="t('reviewMessages.status')">
            <el-tag :type="getStatusType(currentReview.status || 0)">
              {{ getStatusLabel(currentReview.status || 0) }}
            </el-tag>
          </el-descriptions-item>
          <el-descriptions-item  :label="t('reviewMessages.createTime')">{{ formatDate(currentReview.createTime) }}</el-descriptions-item>
          <el-descriptions-item  :label="t('reviewMessages.reply')" :span="2">{{ currentReview.replyContent || '-' }}</el-descriptions-item>
        </el-descriptions>
      </div>
    </el-dialog>

    <el-dialog v-model="replyDialogVisible"  :title="t('reviewMessages.replyTitle')" width="min(500px, calc(100vw - 32px))">
      <el-form label-width="100px">
        <el-form-item  :label="t('reviewMessages.user')">
          <span>{{ currentReview.userNickname }}</span>
        </el-form-item>
        <el-form-item  :label="t('reviewMessages.originalContent')">
          <div class="original-content">{{ currentReview.content }}</div>
        </el-form-item>
        <el-form-item  :label="t('reviewMessages.replyContent')">
          <el-input
            v-model="replyContent"
            type="textarea"
            :rows="4"
             :placeholder="t('reviewMessages.replyPlaceholder')"
          />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="replyDialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" :loading="replyLoading" @click="submitReply">{{ t('common.submit') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.review-container {
  padding: 20px;
}

.filter-card {
  margin-bottom: 20px;
}

.filter-form {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}

.rating {
  color: #f7ba2a;
  letter-spacing: 2px;
}

.original-content {
  padding: 10px;
  background: #f5f7fa;
  border-radius: 4px;
  max-height: 100px;
  overflow-y: auto;
}

.table-card {
  margin-bottom: 20px;
}
</style>