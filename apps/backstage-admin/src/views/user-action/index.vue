<script setup lang="ts">
import { ref, onMounted, reactive, type Ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { {{ t('common.search') }}, {{ t('common.refresh') }}, {{ t('common.delete') }}, View } from '@element-plus/icons-vue'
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
  updateComment{{ t('userAction.status') }}API,
  deleteCommentAPI,
  batch{{ t('common.delete') }}{{ t('userAction.collections') }}API,
  batch{{ t('common.delete') }}{{ t('userAction.histories') }}API,
  batch{{ t('common.delete') }}AttentionsAPI,
  batch{{ t('common.delete') }}{{ t('userAction.comments') }}API,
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
  total{{ t('userAction.collections') }}: 0,
  total{{ t('userAction.histories') }}: 0,
  totalAttentions: 0,
  total{{ t('userAction.comments') }}: 0,
  visible{{ t('userAction.comments') }}: 0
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

const showStatusOptions = [
  { label: t('userAction.hidden'), value: 0 },
  { label: t('userAction.visible'), value: 1 }
]

const starOptions = [
  { label: t('userAction.starCount', { count: 1 }), value: 1 },
  { label: t('userAction.starCount', { count: 2 }), value: 2 },
  { label: t('userAction.starCount', { count: 3 }), value: 3 },
  { label: t('userAction.starCount', { count: 4 }), value: 4 },
  { label: t('userAction.starCount', { count: 5 }), value: 5 }
]

const get{{ t('userAction.star') }}TagType = (star: number): 'info' | 'warning' | 'danger' | 'success' | 'primary' => {
  const map: Record<number, 'info' | 'warning' | 'danger' | 'success' | 'primary'> = {
    1: 'info',
    2: 'warning',
    3: 'primary',
    4: 'success',
    5: 'danger'
  }
  return map[star] || 'info'
}

const get{{ t('userAction.show') }}StatusTagType = (status: number): 'success' | 'info' => {
  return status === 1 ? 'success' : 'info'
}

const get{{ t('userAction.show') }}StatusText = (status: number): string => {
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

const handle{{ t('common.search') }} = () => {
  query.pageNum = 1
  getList()
}

const handle{{ t('common.reset') }} = () => {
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

const handle{{ t('common.refresh') }} = () => {
  getList()
  getStatistics()
}

const handleTabChange = (name: TabPaneName) => {
  activeTab.value = String(name)
  query.pageNum = 1
  getList()
}

const deleteByType: Record<string, (id: number) => Promise<unknown>> = {
  collection: deleteCollectionAPI,
  history: deleteHistoryAPI,
  attention: deleteAttentionAPI,
  comment: deleteCommentAPI,
}

const confirm{{ t('common.delete') }} = async () => {
  await ElMessageBox.confirm(t('userAction.confirm{{ t('common.delete') }}Message'), t('userAction.confirm{{ t('common.delete') }}Title'), {
    confirmButtonText: t('common.confirm'),
    cancelButtonText: t('common.cancel'),
    type: 'warning'
  })
}

const handle{{ t('common.delete') }} = async (row: { id: number }, type: keyof typeof deleteByType) => {
  try {
    await confirm{{ t('common.delete') }}()
    await deleteByType[type]?.(row.id)
    ElMessage.success(t('userAction.deleteSuccess'))
    getList()
    getStatistics()
  } catch (error) {
    if (error !== 'cancel') {
      console.error('Failed to delete:', error)
      ElMessage.error(t('userAction.deleteFailed'))
    }
  }
}

const handleUpdate{{ t('userAction.status') }} = async (row: ProductComment, status: number) => {
  try {
    await updateComment{{ t('userAction.status') }}API(row.id, status)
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
        <el-col :span="4">
          <div class="stat-item">
            <div class="stat-value">{{ statistics.total{{ t('userAction.collections') }} }}</div>
            <div class="stat-label">{{ t('userAction.collections') }}</div>
          </div>
        </el-col>
        <el-col :span="4">
          <div class="stat-item stat-histories">
            <div class="stat-value">{{ statistics.total{{ t('userAction.histories') }} }}</div>
            <div class="stat-label">{{ t('userAction.histories') }}</div>
          </div>
        </el-col>
        <el-col :span="4">
          <div class="stat-item stat-attentions">
            <div class="stat-value">{{ statistics.totalAttentions }}</div>
            <div class="stat-label">Brand attentions</div>
          </div>
        </el-col>
        <el-col :span="4">
          <div class="stat-item stat-comments">
            <div class="stat-value">{{ statistics.total{{ t('userAction.comments') }} }}</div>
            <div class="stat-label">Total {{ t('userAction.comments') }}</div>
          </div>
        </el-col>
        <el-col :span="4">
          <div class="stat-item stat-visible">
            <div class="stat-value">{{ statistics.visible{{ t('userAction.comments') }} }}</div>
            <div class="stat-label">Visible {{ t('userAction.comments') }}</div>
          </div>
        </el-col>
      </el-row>
    </el-card>

    <el-card class="filter-card">
      <el-form :inline="true" :model="query" class="filter-form">
        <el-form-item label="{{ t('userAction.userId') }}">
          <el-input v-model="query.userId" placeholder="{{ t('userAction.userId') }}" clearable style="width: 120px" type="number" />
        </el-form-item>
        <el-form-item v-if="activeTab === 'collection' || activeTab === 'history' || activeTab === 'comment'" label="{{ t('userAction.productName') }}">
          <el-input v-model="query.productName" placeholder="{{ t('userAction.productName') }}" clearable style="width: 150px" />
        </el-form-item>
        <el-form-item v-if="activeTab === 'attention'" label="{{ t('userAction.brandName') }}">
          <el-input v-model="query.brandName" placeholder="{{ t('userAction.brandName') }}" clearable style="width: 150px" />
        </el-form-item>
        <el-form-item v-if="activeTab === 'comment'" label="{{ t('userAction.status') }}">
          <el-select v-model="query.showStatus" placeholder="{{ t('userAction.select{{ t('userAction.status') }}') }}" clearable style="width: 120px">
            <el-option v-for="item in showStatusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item v-if="activeTab === 'comment'" label="{{ t('userAction.star') }}">
          <el-select v-model="query.star" placeholder="{{ t('userAction.select{{ t('userAction.star') }}') }}" clearable style="width: 120px">
            <el-option v-for="item in starOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="{{ t('common.search') }}" @click="handle{{ t('common.search') }}">{{ t('common.search') }}</el-button>
          <el-button :icon="{{ t('common.refresh') }}" @click="handle{{ t('common.reset') }}">{{ t('common.reset') }}</el-button>
          <el-button :icon="{{ t('common.refresh') }}" @click="handle{{ t('common.refresh') }}">{{ t('common.refresh') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <el-tabs v-model="activeTab" @tab-change="handleTabChange">
        <el-tab-pane label="{{ t('userAction.collections') }}" name="collection">
          <el-table v-loading="loading" :data="collectionList" border style="width: 100%">
            <el-table-column prop="id" label="ID" width="80" />
            <el-table-column prop="userId" label="{{ t('userAction.userId') }}" width="100" />
            <el-table-column prop="productId" label="{{ t('userAction.productId') }}" width="100" />
            <el-table-column prop="productName" label="{{ t('userAction.productName') }}" min-width="150" />
            <el-table-column prop="productPic" label="{{ t('userAction.productPic') }}" width="100">
              <template #default="{ row }">
                <el-image v-if="row.productPic" :src="row.productPic" style="width: 50px; height: 50px" fit="cover" />
              </template>
            </el-table-column>
            <el-table-column prop="createTime" label="{{ t('userAction.createTime') }}" width="170" />
            <el-table-column label="{{ t('common.actions') }}" width="100" fixed="right">
              <template #default="{ row }">
                <el-button type="danger" link @click="handle{{ t('common.delete') }}(row, 'collection')">{{ t('common.delete') }}</el-button>
              </template>
            </el-table-column>
          </el-table>
        </el-tab-pane>

        <el-tab-pane label="{{ t('userAction.histories') }}" name="history">
          <el-table v-loading="loading" :data="historyList" border style="width: 100%">
            <el-table-column prop="id" label="ID" width="80" />
            <el-table-column prop="userId" label="{{ t('userAction.userId') }}" width="100" />
            <el-table-column prop="productId" label="{{ t('userAction.productId') }}" width="100" />
            <el-table-column prop="productName" label="{{ t('userAction.productName') }}" min-width="150" />
            <el-table-column prop="productPic" label="{{ t('userAction.productPic') }}" width="100">
              <template #default="{ row }">
                <el-image v-if="row.productPic" :src="row.productPic" style="width: 50px; height: 50px" fit="cover" />
              </template>
            </el-table-column>
            <el-table-column prop="createTime" label="{{ t('userAction.createTime') }}" width="170" />
            <el-table-column label="{{ t('common.actions') }}" width="100" fixed="right">
              <template #default="{ row }">
                <el-button type="danger" link @click="handle{{ t('common.delete') }}(row, 'history')">{{ t('common.delete') }}</el-button>
              </template>
            </el-table-column>
          </el-table>
        </el-tab-pane>

        <el-tab-pane label="{{ t('userAction.brandAttentions') }}" name="attention">
          <el-table v-loading="loading" :data="attentionList" border style="width: 100%">
            <el-table-column prop="id" label="ID" width="80" />
            <el-table-column prop="userId" label="{{ t('userAction.userId') }}" width="100" />
            <el-table-column prop="brandId" label="{{ t('userAction.brandId') }}" width="100" />
            <el-table-column prop="brandName" label="{{ t('userAction.brandName') }}" min-width="150" />
            <el-table-column prop="brandLogo" label="{{ t('userAction.brandLogo') }}" width="100">
              <template #default="{ row }">
                <el-image v-if="row.brandLogo" :src="row.brandLogo" style="width: 50px; height: 50px" fit="cover" />
              </template>
            </el-table-column>
            <el-table-column prop="createTime" label="{{ t('userAction.createTime') }}" width="170" />
            <el-table-column label="{{ t('common.actions') }}" width="100" fixed="right">
              <template #default="{ row }">
                <el-button type="danger" link @click="handle{{ t('common.delete') }}(row, 'attention')">{{ t('common.delete') }}</el-button>
              </template>
            </el-table-column>
          </el-table>
        </el-tab-pane>

        <el-tab-pane label="{{ t('userAction.comments') }}" name="comment">
          <el-table v-loading="loading" :data="commentList" border style="width: 100%">
            <el-table-column prop="id" label="ID" width="80" />
            <el-table-column prop="userId" label="{{ t('userAction.userId') }}" width="100" />
            <el-table-column prop="memberNickName" label="{{ t('userAction.nickname') }}" width="120" />
            <el-table-column prop="productName" label="{{ t('userAction.productName') }}" min-width="120" />
            <el-table-column prop="star" label="{{ t('userAction.star') }}" width="80">
              <template #default="{ row }">
                <el-tag :type="get{{ t('userAction.star') }}TagType(row.star)">{{ row.star }}</el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="content" label="{{ t('userAction.content') }}" min-width="150" show-overflow-tooltip />
            <el-table-column prop="showStatus" label="{{ t('userAction.status') }}" width="100">
              <template #default="{ row }">
                <el-tag :type="get{{ t('userAction.show') }}StatusTagType(row.showStatus)">{{ get{{ t('userAction.show') }}StatusText(row.showStatus) }}</el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="createTime" label="{{ t('userAction.createTime') }}" width="170" />
            <el-table-column label="{{ t('common.actions') }}" width="150" fixed="right">
              <template #default="{ row }">
                <el-button v-if="row.showStatus === 0" type="success" link @click="handleUpdate{{ t('userAction.status') }}(row as ProductComment, 1)">{{ t('userAction.show') }}</el-button>
                <el-button v-if="row.showStatus === 1" type="info" link @click="handleUpdate{{ t('userAction.status') }}(row as ProductComment, 0)">{{ t('userAction.hide') }}</el-button>
                <el-button type="danger" link @click="handle{{ t('common.delete') }}(row, 'comment')">{{ t('common.delete') }}</el-button>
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
}
</style>