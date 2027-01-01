<script setup lang="ts">
import { ref, computed, onMounted, onBeforeUnmount } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Search, Tickets } from '@element-plus/icons-vue'
import { formatDateTime } from '@/utils/datetime'
import { getReturnApplyListAPI, returnApplyDeleteByIdsAPI } from '@/apis/returnApply'
import type { OmsOrderReturnApply, ReturnApplyQueryParam } from '@/types/returnApply'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()
const router = useRouter()

const listQuery = ref<ReturnApplyQueryParam>({ pageNum: 1, pageSize: 10 })
const statusOptions = computed(() => [
  { label: t('returnApplyList.statusPending'), value: 0 },
  { label: t('returnApplyList.statusReturning'), value: 1 },
  { label: t('returnApplyList.statusCompleted'), value: 2 },
  { label: t('returnApplyList.statusRejected'), value: 3 }
])
const operateOptions = computed(() => [
  { label: t('returnApplyList.batchDelete'), value: 1 }
])
const list = ref<OmsOrderReturnApply[]>([])
const total = ref(0)
const listLoading = ref(false)
const deleteLoading = ref(false)
const multipleSelection = ref<OmsOrderReturnApply[]>([])
const operateType = ref<number | undefined>()
let disposed = false
let listRequestId = 0

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
})

const applyReturnApplyList = (response: Awaited<ReturnType<typeof getReturnApplyListAPI>>['data']) => {
  list.value = response.records || []
  total.value = response.total || 0
}

const normalizeReturnApplyPage = () => {
  const lastPage = Math.max(1, Math.ceil(total.value / listQuery.value.pageSize))
  if (listQuery.value.pageNum <= lastPage) return false
  listQuery.value.pageNum = lastPage
  return true
}

const getList = async () => {
  const requestId = ++listRequestId
  listLoading.value = true
  try {
    const response = await getReturnApplyListAPI({ ...listQuery.value })
    if (disposed || requestId !== listRequestId) return
    applyReturnApplyList(response.data)
    if (normalizeReturnApplyPage()) await getList()
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load return applications:', error)
    ElMessage.error(t('returnApplyList.loadFailed'))
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}

onMounted(getList)

const formatStatus = (status: number) =>
  statusOptions.value.find(item => item.value === status)?.label || t('returnApplyList.statusUnknown')

const formatReturnAmount = (row: OmsOrderReturnApply) =>
  row.productRealPrice * row.productCount

const handleSelectionChange = (selection: OmsOrderReturnApply[]) => {
  multipleSelection.value = selection
}

const handleResetSearch = () => {
  listQuery.value = { pageNum: 1, pageSize: 10 }
  getList()
}

const handleSearchList = () => {
  listQuery.value.pageNum = 1
  getList()
}

const handleViewDetail = (row: OmsOrderReturnApply) => {
  if (!Number.isSafeInteger(row.id) || row.id <= 0) return
  router.push({ path: '/oms/returnApplyDetail', query: { id: row.id } })
}

const getSelectedReturnApplyIds = () => {
  const ids = multipleSelection.value.map(item => item.id)
  if (ids.length && ids.every(id => Number.isSafeInteger(id) && id > 0)) return ids
  ElMessage.warning(t('returnApplyList.selectApplications'))
  return null
}

const deleteReturnApplyByIds = async (ids: number[]) => {
  await ElMessageBox.confirm(t('dialog.confirmDelete'), t('dialog.title'), {
    confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning'
  })
  await returnApplyDeleteByIdsAPI({ ids: ids.join(',') })
}

const batchDeleteReturnApply = async () => {
  if (deleteLoading.value) return
  const ids = getSelectedReturnApplyIds()
  if (!ids) return
  deleteLoading.value = true
  try {
    await deleteReturnApplyByIds(ids)
    if (disposed) return
    multipleSelection.value = []
    ElMessage.success(t('returnApplyList.deleteSuccess'))
    await getList()
  } catch (error: unknown) {
    if (disposed || error === 'cancel' || error === 'close') return
    console.error('Failed to delete return applications:', error)
    ElMessage.error(t('returnApplyList.deleteFailed'))
  } finally {
    if (!disposed) deleteLoading.value = false
  }
}

const handleBatchOperate = async () => {
  if (operateType.value === 1) await batchDeleteReturnApply()
}

const handleSizeChange = (pageSize: number) => {
  listQuery.value.pageNum = 1
  listQuery.value.pageSize = pageSize
  getList()
}

const handleCurrentChange = (pageNum: number) => {
  listQuery.value.pageNum = pageNum
  getList()
}
</script>

<template>
  <div class="app-container">
    <el-card class="filter-container" shadow="never">
      <div>
        <el-icon class="el-icon-middle">
          <Search />
        </el-icon>
        <span>{{ t('role.page.filterSearch') }}</span>
        <el-button style="float:right" type="primary" @click="handleSearchList">
          {{ t('role.page.querySearch') }}
        </el-button>
        <el-button style="float:right;margin-right: 15px" @click="handleResetSearch">
          {{ t('common.reset') }}
        </el-button>
      </div>
      <div style="margin-top: 20px">
        <el-form :inline="true" :model="listQuery" label-width="140px">
          <el-form-item :label="t('oms.serviceNo')">
            <el-input-number v-model="listQuery.id" :min="1" class="input-width" :placeholder="t('oms.serviceNo')" clearable />
          </el-form-item>
          <el-form-item :label="t('returnApplyList.orderId')">
            <el-input-number v-model="listQuery.orderId" :min="1" class="input-width" :placeholder="t('returnApplyList.orderId')" clearable />
          </el-form-item>
          <el-form-item :label="t('returnApplyList.orderSn')">
            <el-input v-model="listQuery.orderSn" class="input-width" :placeholder="t('returnApplyList.orderSn')" clearable />
          </el-form-item>
          <el-form-item :label="t('oms.processStatus')">
            <el-select v-model="listQuery.status" :placeholder="t('product.all')" clearable class="input-width">
              <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
            </el-select>
          </el-form-item>
        </el-form>
      </div>
    </el-card>
    <el-card class="operate-container" shadow="never">
      <el-icon class="el-icon-middle">
        <Tickets />
      </el-icon>
      <span>{{ t('role.page.dataList') }}</span>
    </el-card>
    <div class="table-container">
      <el-table :data="list" style="width: 100%" @selection-change="handleSelectionChange" v-loading="listLoading" border>
        <el-table-column type="selection" width="60" align="center" />
        <el-table-column :label="t('oms.serviceNo')" width="180" align="center">
          <template #default="{ row }">{{ row.id }}</template>
        </el-table-column>
        <el-table-column :label="t('returnApplyList.applyTime')" width="180" align="center">
          <template #default="{ row }">{{ formatDateTime(row.createTime) }}</template>
        </el-table-column>
        <el-table-column :label="t('returnApplyList.userAccount')" align="center">
          <template #default="{ row }">{{ row.memberUsername }}</template>
        </el-table-column>
        <el-table-column :label="t('returnApplyList.refundAmount')" width="180" align="center">
          <template #default="{ row }">￥{{ formatReturnAmount(row as OmsOrderReturnApply) }}</template>
        </el-table-column>
        <el-table-column :label="t('returnApplyList.applicationStatus')" width="180" align="center">
          <template #default="{ row }">{{ formatStatus(row.status) }}</template>
        </el-table-column>
        <el-table-column :label="t('returnApplyList.handleTime')" width="180" align="center">
          <template #default="{ row }">{{ formatDateTime(row.handleTime) }}</template>
        </el-table-column>
        <el-table-column :label="t('common.actions')" width="180" align="center">
          <template #default="{ row }">
            <el-button size="small" @click="handleViewDetail(row as OmsOrderReturnApply)">{{ t('oms.viewDetail') }}</el-button>
          </template>
        </el-table-column>
      </el-table>
    </div>
    <div class="batch-operate-container">
      <el-select v-model="operateType" :placeholder="t('returnApplyList.batchOperation')">
        <el-option v-for="item in operateOptions" :key="item.value" :label="item.label" :value="item.value" />
      </el-select>
      <el-button style="margin-left: 20px" class="search-button" @click="handleBatchOperate" :loading="deleteLoading" type="primary">
        {{ t('common.confirm') }}
      </el-button>
    </div>
    <div class="pagination-container">
      <el-pagination
        background
        @size-change="handleSizeChange"
        @current-change="handleCurrentChange"
        layout="total, sizes, prev, pager, next, jumper"
        v-model:current-page="listQuery.pageNum"
        :page-size="listQuery.pageSize"
        :page-sizes="[5, 10, 15]"
        :total="total"
      />
    </div>
  </div>
</template>

<style scoped>
.input-width {
  width: 203px
}
</style>
