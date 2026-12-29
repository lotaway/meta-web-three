<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRoute } from 'vue-router'
import { ElMessage } from 'element-plus'
import { formatDate, formatDateTime } from '@/utils/datetime'
import { Search } from '@element-plus/icons-vue'
import { getCouponByIdAPI, getCouponHistoryListAPI } from '@/apis/coupon'
import type { CouponHistoryQueryParam, SmsCoupon, SmsCouponHistory } from '@/types/coupon'

const { t } = useI18n()
const route = useRoute()
const coupon = ref<SmsCoupon>({} as SmsCoupon)
const listQuery = ref<CouponHistoryQueryParam>({ pageNum: 1, pageSize: 10 })
const list = ref<SmsCouponHistory[]>([])
const total = ref(0)
const listLoading = ref(false)
const useTypeOptions = computed(() => [
  { label: t('couponHistory.useStatusUnused'), value: 0 },
  { label: t('couponHistory.useStatusUsed'), value: 1 },
  { label: t('couponHistory.useStatusExpired'), value: 2 }
])

const getList = async () => {
  listLoading.value = true
  try {
    const response = await getCouponHistoryListAPI(listQuery.value)
    list.value = response.data.list
    total.value = response.data.total
  } catch (error: unknown) {
    console.error('Failed to load coupon history:', error)
    ElMessage.error(t('couponHistory.loadFailed'))
  } finally {
    listLoading.value = false
  }
}

const loadCouponHistory = async () => {
  const couponId = Number(route.query.id)
  if (!Number.isSafeInteger(couponId) || couponId <= 0) {
    ElMessage.error(t('couponHistory.invalidCouponId'))
    return
  }
  try {
    const response = await getCouponByIdAPI(couponId)
    coupon.value = response.data
    listQuery.value.couponId = couponId
    await getList()
  } catch (error: unknown) {
    console.error('Failed to load coupon details:', error)
    ElMessage.error(t('couponHistory.loadFailed'))
  }
}

const handleResetSearch = () => {
  listQuery.value = {
    pageNum: 1,
    pageSize: 10,
    couponId: Number(route.query.id)
  }
  void getList()
}

const handleSearchList = async () => {
  listQuery.value.pageNum = 1
  await getList()
}

const handleSizeChange = (value: number) => {
  listQuery.value.pageNum = 1
  listQuery.value.pageSize = value
  void getList()
}

const handleCurrentChange = (value: number) => {
  listQuery.value.pageNum = value
  void getList()
}

const formatType = (type: number) => {
  const labels: Record<number, string> = {
    0: t('couponHistory.couponTypeAll'),
    1: t('couponHistory.couponTypeMember'),
    2: t('couponHistory.couponTypeShopping'),
    3: t('couponHistory.couponTypeRegister')
  }
  return labels[type] ?? t('couponHistory.unknown')
}

const formatUseType = (useType: number) => {
  const labels: Record<number, string> = {
    0: t('couponHistory.useTypeAll'),
    1: t('couponHistory.useTypeCategory'),
    2: t('couponHistory.useTypeProduct')
  }
  return labels[useType] ?? t('couponHistory.unknown')
}

const formatStatus = (endTime: string | number | Date | null | undefined) => {
  if (!endTime) return t('couponHistory.unknown')
  const endTimeDate = new Date(endTime).getTime()
  if (!Number.isFinite(endTimeDate)) return t('couponHistory.unknown')
  return endTimeDate > Date.now()
    ? t('couponHistory.statusNotExpired')
    : t('couponHistory.statusExpired')
}

const formatGetType = (type: number) => {
  if (type === 1) return t('couponHistory.getTypeMember')
  if (type === 0) return t('couponHistory.getTypeAdmin')
  return t('couponHistory.unknown')
}

const formatCouponHistoryUseType = (useType: number) => {
  const labels: Record<number, string> = {
    0: t('couponHistory.useStatusUnused'),
    1: t('couponHistory.useStatusUsed'),
    2: t('couponHistory.useStatusExpired')
  }
  return labels[useType] ?? t('couponHistory.unknown')
}

onMounted(() => {
  void loadCouponHistory()
})
</script>

<template>
  <div class="app-container">
    <div class="table-layout">
      <el-row>
        <el-col :xs="12" :sm="8" :span="4" class="table-cell-title">{{ t('couponHistory.couponName') }}</el-col>
        <el-col :xs="12" :sm="8" :span="4" class="table-cell-title">{{ t('promotion.couponType') }}</el-col>
        <el-col :xs="12" :sm="8" :span="4" class="table-cell-title">{{ t('promotion.applicableProducts') }}</el-col>
        <el-col :xs="12" :sm="8" :span="4" class="table-cell-title">{{ t('promotion.minPoint') }}</el-col>
        <el-col :xs="12" :sm="8" :span="4" class="table-cell-title">{{ t('promotion.faceValue') }}</el-col>
        <el-col :xs="12" :sm="8" :span="4" class="table-cell-title">{{ t('common.status') }}</el-col>
      </el-row>
      <el-row>
        <el-col :xs="12" :sm="8" :span="4" class="table-cell">{{ coupon.name }}</el-col>
        <el-col :xs="12" :sm="8" :span="4" class="table-cell">{{ formatType(coupon.type) }}</el-col>
        <el-col :xs="12" :sm="8" :span="4" class="table-cell">{{ formatUseType(coupon.useType) }}</el-col>
        <el-col :xs="12" :sm="8" :span="4" class="table-cell">{{ t('promotion.spend') }}{{ coupon.minPoint }}{{ t('promotion.yuanOff') }}</el-col>
        <el-col :xs="12" :sm="8" :span="4" class="table-cell">{{ coupon.amount }}{{ t('promotion.yuan') }}</el-col>
        <el-col :xs="12" :sm="8" :span="4" class="table-cell">{{ formatStatus(coupon.endTime) }}</el-col>
      </el-row>
      <el-row>
        <el-col :xs="12" :sm="8" :span="4" class="table-cell-title">{{ t('promotion.validity') }}</el-col>
        <el-col :xs="12" :sm="8" :span="4" class="table-cell-title">{{ t('promotion.totalIssuePlain') }}</el-col>
        <el-col :xs="12" :sm="8" :span="4" class="table-cell-title">{{ t('promotion.claimed') }}</el-col>
        <el-col :xs="12" :sm="8" :span="4" class="table-cell-title">{{ t('promotion.unclaimed') }}</el-col>
        <el-col :xs="12" :sm="8" :span="4" class="table-cell-title">{{ t('promotion.used') }}</el-col>
        <el-col :xs="12" :sm="8" :span="4" class="table-cell-title">{{ t('promotion.unused') }}</el-col>
      </el-row>
      <el-row>
        <el-col :xs="12" :sm="8" :span="4" class="table-cell" style="font-size: 13px">
          {{ formatDate(coupon.startTime) }} {{ t('common.to') }} {{ formatDate(coupon.endTime) }}
        </el-col>
        <el-col :xs="12" :sm="8" :span="4" class="table-cell">{{ coupon.publishCount }}</el-col>
        <el-col :xs="12" :sm="8" :span="4" class="table-cell">{{ coupon.receiveCount }}</el-col>
        <el-col :xs="12" :sm="8" :span="4" class="table-cell">{{ (coupon.publishCount ?? 0) - (coupon.receiveCount ?? 0) }}</el-col>
        <el-col :xs="12" :sm="8" :span="4" class="table-cell">{{ coupon.useCount }}</el-col>
        <el-col :xs="12" :sm="8" :span="4" class="table-cell">{{ (coupon.publishCount ?? 0) - (coupon.useCount ?? 0) }}</el-col>
      </el-row>
    </div>
    <el-card class="filter-container" shadow="never">
      <div>
        <el-icon class="el-icon-middle">
          <Search />
        </el-icon>
        <span>{{ t('couponHistory.searchTitle') }}</span>
        <el-button style="float:right" type="primary" @click="handleSearchList()">
          {{ t('couponHistory.search') }}
        </el-button>
        <el-button style="float:right;margin-right: 15px" @click="handleResetSearch()">
          {{ t('common.reset') }}
        </el-button>
      </div>
      <div style="margin-top: 15px">
        <el-form :inline="true" :model="listQuery" label-width="140px">
          <el-form-item :label="t('promotion.useStatus')">
            <el-select v-model="listQuery.useStatus" :placeholder="t('product.all')" clearable style="width: 150px;">
              <el-option v-for="item in useTypeOptions" :key="item.value" :label="item.label" :value="item.value">
              </el-option>
            </el-select>
          </el-form-item>
          <el-form-item :label="t('oms.order.list.orderSn')">
            <el-input v-model="listQuery.orderSn" class="input-width" :placeholder="t('oms.order.list.orderSn')"></el-input>
          </el-form-item>
        </el-form>
      </div>
    </el-card>
    <div class="table-container">
      <el-table ref="couponHistoryTable" :data="list" style="width: 100%;" v-loading="listLoading" border>
        <el-table-column :label="t('promotion.promoCode')" width="160" align="center">
          <template #default="scope">{{ scope.row.couponCode }}</template>
        </el-table-column>
        <el-table-column :label="t('couponHistory.member')" width="140" align="center">
          <template #default="scope">{{ scope.row.memberNickname }}</template>
        </el-table-column>
        <el-table-column :label="t('couponHistory.getMethod')" width="100" align="center">
          <template #default="scope">{{ formatGetType(scope.row.getType) }}</template>
        </el-table-column>
        <el-table-column :label="t('couponHistory.receivedAt')" width="160" align="center">
          <template #default="scope">{{ formatDateTime(scope.row.createTime) }}</template>
        </el-table-column>
        <el-table-column :label="t('couponHistory.currentStatus')" width="140" align="center">
          <template #default="scope">{{ formatCouponHistoryUseType(scope.row.useStatus) }}</template>
        </el-table-column>
        <el-table-column :label="t('couponHistory.usedAt')" width="160" align="center">
          <template #default="scope">{{ formatDateTime(scope.row.useTime) }}</template>
        </el-table-column>
        <el-table-column :label="t('couponHistory.orderNo')" align="center">
          <template #default="scope">{{ scope.row.orderSn || t('couponHistory.notAvailable') }}</template>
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
.app-container {
  width: 80%;
  margin: 20px auto;
}

.filter-container {
  margin-top: 20px;
}

.table-layout {
  margin-top: 20px;
  border-left: 1px solid #DCDFE6;
  border-top: 1px solid #DCDFE6;
}

.table-cell {
  height: 60px;
  line-height: 40px;
  border-right: 1px solid #DCDFE6;
  border-bottom: 1px solid #DCDFE6;
  padding: 10px;
  font-size: 14px;
  color: #606266;
  text-align: center;
  overflow: hidden;
}

.table-cell-title {
  border-right: 1px solid #DCDFE6;
  border-bottom: 1px solid #DCDFE6;
  padding: 10px;
  background: #F2F6FC;
  text-align: center;
  font-size: 14px;
  color: #303133;
}
</style>
