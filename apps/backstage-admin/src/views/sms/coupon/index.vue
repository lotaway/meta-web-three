<script setup lang="ts">
import { computed, ref, onMounted, onBeforeUnmount } from 'vue'
import { useRouter } from 'vue-router'
import { Search, Tickets } from '@element-plus/icons-vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { getCouponListAPI, couponDeleteByIdAPI } from '@/apis/coupon'
import { formatDate } from '@/utils/datetime'
import type { CouponQueryParam, SmsCoupon } from '@/types/coupon'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

const router = useRouter()

const listQuery = ref<CouponQueryParam>({ pageNum: 1, pageSize: 10 })
const typeOptions = computed(() => [
  { label: t('promotion.couponType0'), value: 0 },
  { label: t('promotion.couponType1'), value: 1 },
  { label: t('promotion.couponType2'), value: 2 },
  { label: t('promotion.couponType3'), value: 3 }
])
const platformOptions = computed(() => [
  { label: t('promotion.platformAll'), value: 0 },
  { label: t('promotion.platformMobile'), value: 1 },
  { label: t('promotion.platformPC'), value: 2 }
])
const list = ref<SmsCoupon[]>([])
const total = ref<number>(0)
const listLoading = ref<boolean>(false)
const multipleSelection = ref<SmsCoupon[]>([])
let listRequestId = 0
let disposed = false

const getList = async () => {
  if (disposed) return
  const requestId = ++listRequestId
  const query = { ...listQuery.value }
  listLoading.value = true
  try {
    const response = await getCouponListAPI(query)
    if (disposed || requestId !== listRequestId) return
    list.value = response.data.list
    total.value = response.data.total
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load coupon list:', error)
    ElMessage.error(t('promotion.loadFailed'))
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}

onMounted(() => {
  getList()
})

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
})

const handleResetSearch = () => {
  listQuery.value = { pageNum: 1, pageSize: 10 }
  getList()
}

const handleSearchList = () => {
  listQuery.value.pageNum = 1
  getList()
}

const handleSelectionChange = (val: SmsCoupon[]) => {
  multipleSelection.value = val
}

const handleSizeChange = (val: number) => {
  listQuery.value.pageNum = 1
  listQuery.value.pageSize = val
  getList()
}

const handleCurrentChange = (val: number) => {
  listQuery.value.pageNum = val
  getList()
}

const handleAdd = () => {
  router.push({ path: '/sms/addCoupon' })
}

const handleView = (index: number, row: SmsCoupon) => {
  if (typeof row.id !== 'number' || !Number.isSafeInteger(row.id) || row.id <= 0) {
    ElMessage.error(t('message.operationFailed'))
    return
  }
  router.push({ path: '/sms/couponHistory', query: { id: row.id } })
}

const handleUpdate = (index: number, row: SmsCoupon) => {
  if (typeof row.id !== 'number' || !Number.isSafeInteger(row.id) || row.id <= 0) {
    ElMessage.error(t('message.operationFailed'))
    return
  }
  router.push({ path: '/sms/updateCoupon', query: { id: row.id } })
}

const confirmCouponDelete = async () => {
  await ElMessageBox.confirm(t('dialog.confirmDelete'), t('dialog.title'), {
    confirmButtonText: t('common.confirm'),
    cancelButtonText: t('common.cancel'),
    type: 'warning'
  })
}

const handleDelete = async (index: number, row: SmsCoupon) => {
  const couponId = row.id
  if (typeof couponId !== 'number' || !Number.isSafeInteger(couponId) || couponId <= 0) {
    ElMessage.error(t('message.operationFailed'))
    return
  }
  try {
    await confirmCouponDelete()
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to confirm coupon deletion:', error)
    ElMessage.error(t('promotion.deleteFailed'))
    return
  }
  try {
    await couponDeleteByIdAPI(couponId)
    await getList()
    ElMessage.success(t('promotion.deleteSuccess'))
  } catch (error: unknown) {
    console.error('Failed to delete coupon:', error)
    ElMessage.error(t('promotion.deleteFailed'))
  }
}

const formatType = (type: number) => {
  const findItem = typeOptions.value.find(item => item.value === type)
  return findItem?.label
}

const formatUseType = (useType: number) => {
  if (useType === 0) return t('promotion.useTypeAll')
  if (useType === 1) return t('promotion.useTypeCategory')
  if (useType === 2) return t('promotion.useTypeProduct')
  return t('common.unknown')
}

const formatPlatform = (platform: number) => platformOptions.value.find(item => item.value === platform)?.label ?? t('common.unknown')

const formatStatus = (endTime: string) => {
  const now = new Date().getTime()
  const endDate = new Date(endTime)
  if (endDate.getTime() > now) {
    return t('promotion.notExpired')
  } else {
    return t('promotion.expired')
  }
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
        <el-button style="float:right" type="primary" @click="handleSearchList()">
          {{ t('role.page.querySearch') }}
        </el-button>
        <el-button style="float:right;margin-right: 15px" @click="handleResetSearch()">
          {{ t('common.reset') }}
        </el-button>
      </div>
      <div style="margin-top: 15px">
        <el-form :inline="true" :model="listQuery" label-width="140px">
          <el-form-item :label="t('promotion.couponName')">
            <el-input v-model="listQuery.name" class="input-width" :placeholder="t('promotion.couponName')"></el-input>
          </el-form-item>
          <el-form-item :label="t('promotion.couponType')">
            <el-select v-model="listQuery.type" :placeholder="t('product.all')" clearable class="input-width">
              <el-option v-for="item in typeOptions" :key="item.value" :label="item.label" :value="item.value">
              </el-option>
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
      <el-button class="btn-add" @click="handleAdd()">{{ t('common.add') }}</el-button>
    </el-card>
    <div class="table-container">
      <el-table ref="couponTable" :data="list" style="width: 100%;" @selection-change="handleSelectionChange"
        v-loading="listLoading" border>
        <el-table-column type="selection" width="60" align="center"></el-table-column>
        <el-table-column :label="t('common.id')" width="100" align="center">
          <template #default="scope">{{ scope.row.id }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.couponName')" align="center">
          <template #default="scope">{{ scope.row.name }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.couponType')" width="100" align="center">
          <template #default="scope">{{ formatType(scope.row.type) }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.applicableProducts')" width="100" align="center">
          <template #default="scope">{{ formatUseType(scope.row.useType) }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.minPoint')" width="140" align="center">
          <template #default="scope">{{ t('promotion.spend') }}{{ scope.row.minPoint }}{{ t('promotion.yuanOff') }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.faceValue')" width="100" align="center">
          <template #default="scope">{{ scope.row.amount }}{{ t('promotion.yuan') }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.platform')" width="100" align="center">
          <template #default="scope">{{ formatPlatform(scope.row.platform) }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.validity')" width="180" align="center">
          <template #default="scope">{{ formatDate(scope.row.startTime) }}{{ t('common.to') }}{{ formatDate(scope.row.endTime)
          }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.status')" width="100" align="center">
          <template #default="scope">{{ formatStatus(scope.row.endTime) }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.actions')" width="180" align="center">
          <template #default="scope">
            <el-button size="small" type="primary" link @click="handleView(scope.$index, scope.row as SmsCoupon)">{{ t('product.view') }}</el-button>
            <el-button size="small" type="primary" link @click="handleUpdate(scope.$index, scope.row as SmsCoupon)">
              {{ t('common.edit') }}</el-button>
            <el-button size="small" type="primary" link @click="handleDelete(scope.$index, scope.row as SmsCoupon)">{{ t('common.delete') }}</el-button>
          </template>
        </el-table-column>
      </el-table>
    </div>
    <div class="pagination-container">
      <el-pagination background @size-change="handleSizeChange" @current-change="handleCurrentChange"
        layout="total, sizes,prev, pager, next,jumper" v-model:current-page="listQuery.pageNum"
        :page-size="listQuery.pageSize" :page-sizes="[5, 10, 15]" :total="total">
      </el-pagination>
    </div>
  </div>
</template>

<style scoped>
.input-width {
  width: 203px;
}
</style>
