<script setup lang="ts">
import { ref, onMounted, reactive, computed, type Ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Search, Refresh } from '@element-plus/icons-vue'
import type { TabPaneName } from 'element-plus'
import {
  getCollectionListAPI,
  getHistoryListAPI,
  getAttentionListAPI,
  getCommentListAPI,
  getUserActionStatisticsAPI,
  deleteCollectionAPI,
  deleteHistoryAPI,
  deleteAttentionAPI,
  updateCommentStatusAPI,
  deleteCommentAPI,
  type ProductCollection,
  type ReadHistory,
  type BrandAttention,
  type ProductComment,
  type UserActionQueryParam,
  type UserActionStatistics
} from '@/apis/userAction'
import { DEFAULT_PAGE_SIZE, PAGE_SIZE_OPTIONS } from '@/constants'
import { t } from '@/locales'

const loading = ref(false)
const activeTab = ref('collection')
const statistics = ref<UserActionStatistics>({
  totalCollections: 0,
  totalHistories: 0,
  totalAttentions: 0,
  totalComments: 0,
  visibleComments: 0
})

const query = reactive<UserActionQueryParam>({
  pageNum: 1,
  pageSize: DEFAULT_PAGE_SIZE,
  userId: undefined,
  productId: undefined,
  productName: undefined,
  brandId: undefined,
  brandName: undefined,
  showStatus: undefined,
  star: undefined
})

const collectionList = ref<ProductCollection[]>([])
const historyList = ref<ReadHistory[]>([])
const attentionList = ref<BrandAttention[]>([])
const commentList = ref<ProductComment[]>([])
const total = ref(0)

const showStatusOptions = computed(() => [
  { label: t('userAction.hidden'), value: 0 },
  { label: t('userAction.visible'), value: 1 }
])

const starOptions = computed(() => [
  { label: t('userAction.starCount', { count: 1 }), value: 1 },
  { label: t('userAction.starCount', { count: 2 }), value: 2 },
  { label: t('userAction.starCount', { count: 3 }), value: 3 },
  { label: t('userAction.starCount', { count: 4 }), value: 4 },
  { label: t('userAction.starCount', { count: 5 }), value: 5 }
])

const getStarTagType = (star: number): 'info' | 'warning' | 'danger' | 'success' | 'primary' => {
  const map: Record<number, 'info' | 'warning' | 'danger' | 'success' | 'primary'> = {
    1: 'info',
    2: 'warning',
    3: 'primary',
    4: 'success',
    5: 'danger'
  }
  return map[star] || 'info'
}

const getShowStatusTagType = (status: number): 'success' | 'info' => {
  return status === 1 ? 'success' : 'info'
}

const getShowStatusText = (status: number): string => {
  return status === 1 ? t('userAction.visible') : t('userAction.hidden')
}

const applyListResult = <T>(data: { list?: T[]; total?: number } | undefined, target: Ref<T[]>) => {
  if (!data) return
  target.value = data.list || []
  total.value = data.total || 0
}

const loadActiveActionList = async () => {
  switch (activeTab.value) {
    case 'collection':
      applyListResult((await getCollectionListAPI(query)).data, collectionList)
      break
    case 'history':
      applyListResult((await getHistoryListAPI(query)).data, historyList)
      break
    case 'attention':
      applyListResult((await getAttentionListAPI(query)).data, attentionList)
      break
    case 'comment':
      applyListResult((await getCommentListAPI(query)).data, commentList)
      break
  }
}

const getList = async () => {
  loading.value = true
  try {
    await loadActiveActionList()
  } catch (error) {
    console.error('Failed to load list:', error)
    ElMessage.error(t('userAction.loadListFailed'))
  } finally {
    loading.value = false
  }
}

const getStatistics = async () => {
  try {
    const res = await getUserActionStatisticsAPI()
    if (res.data) {
      statistics.value = res.data
    }
  } catch (error) {
    console.error('Failed to load statistics:', error)
    ElMessage.error(t('userAction.loadStatisticsFailed'))
  }
}

const handleSearch = () => {
  query.pageNum = 1
  getList()
}

const handleReset = () => {
  query.pageNum = 1
  query.userId = undefined
  query.productId = undefined
  query.productName = undefined
  query.brandId = undefined
  query.brandName = undefined
  query.showStatus = undefined
  query.star = undefined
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

const handleTabChange = (name: TabPaneName) => {
  activeTab.value = String(name)
  query.pageNum = 1
  getList()
}

type UserActionType = 'collection' | 'history' | 'attention' | 'comment'

const deleteByType: Record<UserActionType, (id: number) => Promise<unknown>> = {
  collection: deleteCollectionAPI,
  history: deleteHistoryAPI,
  attention: deleteAttentionAPI,
  comment: deleteCommentAPI,
}

const confirmDelete = async () => {
  await ElMessageBox.confirm(t('userAction.confirmDeleteMessage'), t('userAction.confirmDeleteTitle'), {
    confirmButtonText: t('common.confirm'),
    cancelButtonText: t('common.cancel'),
    type: 'warning'
  })
}

const handleDelete = async (row: { id: number }, type: UserActionType) => {
  try {
    await confirmDelete()
    await deleteByType[type](row.id)
    ElMessage.success(t('userAction.deleteSuccess'))
    getList()
    getStatistics()
  } catch (error) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to delete:', error)
      ElMessage.error(t('userAction.deleteFailed'))
    }
  }
}

const handleUpdateStatus = async (row: ProductComment, status: number) => {
  try {
    await updateCommentStatusAPI(row.id, status)
    ElMessage.success(t('userAction.statusUpdated'))
    getList()
    getStatistics()
  } catch (error) {
    console.error('Failed to update status:', error)
    ElMessage.error(t('userAction.statusUpdateFailed'))
  }
}

onMounted(() => {
  getList()
  getStatistics()
})
</script>

<template>
  <div class="user-action-container">
    <el-card class="statistics-card">
      <el-row :gutter="20">
        <el-col :xs="12" :sm="8" :md="4">
          <div class="stat-item">
            <div class="stat-value">{{ statistics.totalCollections }}</div>
            <div class="stat-label">{{ t('userAction.collections') }}</div>
          </div>
        </el-col>
        <el-col :xs="12" :sm="8" :md="4">
          <div class="stat-item stat-histories">
            <div class="stat-value">{{ statistics.totalHistories }}</div>
            <div class="stat-label">{{ t('userAction.histories') }}</div>
          </div>
        </el-col>
        <el-col :xs="12" :sm="8" :md="4">
          <div class="stat-item stat-attentions">
            <div class="stat-value">{{ statistics.totalAttentions }}</div>
            <div class="stat-label">{{ t('userAction.brandAttentions') }}</div>
          </div>
        </el-col>
        <el-col :xs="12" :sm="8" :md="4">
          <div class="stat-item stat-comments">
            <div class="stat-value">{{ statistics.totalComments }}</div>
            <div class="stat-label">{{ t('userAction.totalComments') }}</div>
          </div>
        </el-col>
        <el-col :xs="12" :sm="8" :md="4">
          <div class="stat-item stat-visible">
            <div class="stat-value">{{ statistics.visibleComments }}</div>
            <div class="stat-label">{{ t('userAction.visibleComments') }}</div>
          </div>
        </el-col>
      </el-row>
    </el-card>

    <el-card class="filter-card">
      <el-form :inline="true" :model="query" class="filter-form">
        <el-form-item :label="t('userAction.userId')">
          <el-input v-model="query.userId" :placeholder="t('userAction.userId')" clearable style="width: 120px" type="number" />
        </el-form-item>
        <el-form-item v-if="activeTab === 'collection' || activeTab === 'history' || activeTab === 'comment'" :label="t('userAction.productName')">
          <el-input v-model="query.productName" :placeholder="t('userAction.productName')" clearable style="width: 150px" />
        </el-form-item>
        <el-form-item v-if="activeTab === 'attention'" :label="t('userAction.brandName')">
          <el-input v-model="query.brandName" :placeholder="t('userAction.brandName')" clearable style="width: 150px" />
        </el-form-item>
        <el-form-item v-if="activeTab === 'comment'" :label="t('userAction.status')">
          <el-select v-model="query.showStatus" :placeholder="t('userAction.selectStatus')" clearable style="width: 120px">
            <el-option v-for="item in showStatusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item v-if="activeTab === 'comment'" :label="t('userAction.star')">
          <el-select v-model="query.star" :placeholder="t('userAction.selectStar')" clearable style="width: 120px">
            <el-option v-for="item in starOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('common.search') }}</el-button>
          <el-button :icon="Refresh" @click="handleReset">{{ t('common.reset') }}</el-button>
          <el-button :icon="Refresh" @click="handleRefresh">{{ t('common.refresh') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <el-tabs v-model="activeTab" @tab-change="handleTabChange">
        <el-tab-pane :label="t('userAction.collections')" name="collection">
          <el-table v-loading="loading" :data="collectionList" border style="width: 100%">
            <el-table-column prop="id" :label="t('common.id')" width="80" />
            <el-table-column prop="userId" :label="t('userAction.userId')" width="100" />
            <el-table-column prop="productId" :label="t('userAction.productId')" width="100" />
            <el-table-column prop="productName" :label="t('userAction.productName')" min-width="150" />
            <el-table-column prop="productPic" :label="t('userAction.productPic')" width="100">
              <template #default="{ row }">
                <el-image v-if="row.productPic" :src="row.productPic" style="width: 50px; height: 50px" fit="cover" />
              </template>
            </el-table-column>
            <el-table-column prop="createTime" :label="t('userAction.createTime')" width="170" />
            <el-table-column :label="t('common.actions')" width="100" fixed="right">
              <template #default="{ row }">
                <el-button type="danger" link @click="handleDelete(row, 'collection')">{{ t('common.delete') }}</el-button>
              </template>
            </el-table-column>
          </el-table>
        </el-tab-pane>

        <el-tab-pane :label="t('userAction.histories')" name="history">
          <el-table v-loading="loading" :data="historyList" border style="width: 100%">
            <el-table-column prop="id" :label="t('common.id')" width="80" />
            <el-table-column prop="userId" :label="t('userAction.userId')" width="100" />
            <el-table-column prop="productId" :label="t('userAction.productId')" width="100" />
            <el-table-column prop="productName" :label="t('userAction.productName')" min-width="150" />
            <el-table-column prop="productPic" :label="t('userAction.productPic')" width="100">
              <template #default="{ row }">
                <el-image v-if="row.productPic" :src="row.productPic" style="width: 50px; height: 50px" fit="cover" />
              </template>
            </el-table-column>
            <el-table-column prop="createTime" :label="t('userAction.createTime')" width="170" />
            <el-table-column :label="t('common.actions')" width="100" fixed="right">
              <template #default="{ row }">
                <el-button type="danger" link @click="handleDelete(row, 'history')">{{ t('common.delete') }}</el-button>
              </template>
            </el-table-column>
          </el-table>
        </el-tab-pane>

        <el-tab-pane :label="t('userAction.brandAttentions')" name="attention">
          <el-table v-loading="loading" :data="attentionList" border style="width: 100%">
            <el-table-column prop="id" :label="t('common.id')" width="80" />
            <el-table-column prop="userId" :label="t('userAction.userId')" width="100" />
            <el-table-column prop="brandId" :label="t('userAction.brandId')" width="100" />
            <el-table-column prop="brandName" :label="t('userAction.brandName')" min-width="150" />
            <el-table-column prop="brandLogo" :label="t('userAction.brandLogo')" width="100">
              <template #default="{ row }">
                <el-image v-if="row.brandLogo" :src="row.brandLogo" style="width: 50px; height: 50px" fit="cover" />
              </template>
            </el-table-column>
            <el-table-column prop="createTime" :label="t('userAction.createTime')" width="170" />
            <el-table-column :label="t('common.actions')" width="100" fixed="right">
              <template #default="{ row }">
                <el-button type="danger" link @click="handleDelete(row, 'attention')">{{ t('common.delete') }}</el-button>
              </template>
            </el-table-column>
          </el-table>
        </el-tab-pane>

        <el-tab-pane :label="t('userAction.comments')" name="comment">
          <el-table v-loading="loading" :data="commentList" border style="width: 100%">
            <el-table-column prop="id" :label="t('common.id')" width="80" />
            <el-table-column prop="userId" :label="t('userAction.userId')" width="100" />
            <el-table-column prop="memberNickName" :label="t('userAction.nickname')" width="120" />
            <el-table-column prop="productName" :label="t('userAction.productName')" min-width="120" />
            <el-table-column prop="star" :label="t('userAction.star')" width="80">
              <template #default="{ row }">
                <el-tag :type="getStarTagType(row.star)">{{ row.star }}</el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="content" :label="t('userAction.content')" min-width="150" show-overflow-tooltip />
            <el-table-column prop="showStatus" :label="t('userAction.status')" width="100">
              <template #default="{ row }">
                <el-tag :type="getShowStatusTagType(row.showStatus)">{{ getShowStatusText(row.showStatus) }}</el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="createTime" :label="t('userAction.createTime')" width="170" />
            <el-table-column :label="t('common.actions')" width="150" fixed="right">
              <template #default="{ row }">
                <el-button v-if="row.showStatus === 0" type="success" link @click="handleUpdateStatus(row as ProductComment, 1)">{{ t('userAction.show') }}</el-button>
                <el-button v-if="row.showStatus === 1" type="info" link @click="handleUpdateStatus(row as ProductComment, 0)">{{ t('userAction.hide') }}</el-button>
                <el-button type="danger" link @click="handleDelete(row, 'comment')">{{ t('common.delete') }}</el-button>
              </template>
            </el-table-column>
          </el-table>
        </el-tab-pane>
      </el-tabs>

      <div class="pagination-container">
        <el-pagination
          v-model:current-page="query.pageNum"
          v-model:page-size="query.pageSize"
          :page-sizes="PAGE_SIZE_OPTIONS"
          :total="total"
          layout="total, sizes, prev, pager, next, jumper"
          @size-change="handleSizeChange"
          @current-change="handlePageChange"
        />
      </div>
    </el-card>
  </div>
</template>

<style scoped>
.user-action-container {
  padding: 20px;
}

@media (max-width: 768px) {
  .user-action-container {
    padding: 12px;
  }
}

.statistics-card {
  margin-bottom: 20px;
}

.stat-item {
  text-align: center;
  padding: 10px;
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

.stat-histories .stat-value {
  color: #409eff;
}

.stat-attentions .stat-value {
  color: #e6a23c;
}

.stat-comments .stat-value {
  color: #f56c6c;
}

.stat-visible .stat-value {
  color: #67c23a;
}

.filter-card {
  margin-bottom: 20px;
}

.filter-form {
  margin-bottom: 0;
}

.table-card {
  min-height: 400px;
}

.pagination-container {
  margin-top: 20px;
  display: flex;
  justify-content: flex-end;
  flex-wrap: wrap;
}
</style>