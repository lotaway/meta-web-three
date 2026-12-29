<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount, computed } from 'vue'
import { useI18n } from 'vue-i18n'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Search, Plus, Check, Close } from '@element-plus/icons-vue'
import {
  getProcurementListAPI,
  createProcurementOrderAPI,
  approveProcurementOrderAPI,
  rejectProcurementOrderAPI,
  type ProcurementOrder,
  type ProcurementQueryParam
} from '@/apis/procurement'
import { formatDateTime } from '@/utils/datetime'

const { t } = useI18n()

let disposed = false
let listRequestId = 0
const processingOrderNo = ref<string | null>(null)

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
})

const listQuery = ref<ProcurementQueryParam>({
  pageNum: 1,
  pageSize: 10
})

const list = ref<ProcurementOrder[]>([])
const listLoading = ref(true)
const total = ref(0)

const dialogVisible = ref(false)
const dialogLoading = ref(false)

const formData = ref<ProcurementOrder>({
  orderNo: '',
  supplierCode: '',
  warehouseId: undefined,
  purchaseType: '',
  status: 'PENDING',
  totalAmount: 0,
  currency: 'CNY',
  paymentTerms: '',
  deliveryTerms: '',
  remark: ''
})

const statusOptions = computed(() => [
  { label: t('procurementMessages.statusPending'), value: 'PENDING' },
  { label: t('procurementMessages.statusApproved'), value: 'APPROVED' },
  { label: t('procurementMessages.statusRejected'), value: 'REJECTED' },
  { label: t('procurementMessages.statusCompleted'), value: 'COMPLETED' },
  { label: t('procurementMessages.statusCancelled'), value: 'CANCELLED' }
])

const purchaseTypeOptions = computed(() => [
  { label: t('procurementMessages.typeStandard'), value: 'STANDARD' },
  { label: t('procurementMessages.typeUrgent'), value: 'URGENT' },
  { label: t('procurementMessages.typeContract'), value: 'CONTRACT' }
])

const currencyOptions = [
  { label: 'CNY', value: 'CNY' },
  { label: 'USD', value: 'USD' },
  { label: 'EUR', value: 'EUR' }
]

const getList = async () => {
  const requestId = ++listRequestId
  listLoading.value = true
  try {
    const response = await getProcurementListAPI({ ...listQuery.value })
    if (disposed || requestId !== listRequestId) return
    list.value = response.data.records || []
    total.value = response.data.total || 0
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load procurement orders:', error)
    ElMessage.error(t('procurementMessages.loadFailed'))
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
  formData.value = {
    orderNo: '',
    supplierCode: '',
      warehouseId: undefined,
      purchaseType: 'STANDARD',
    status: 'PENDING',
    totalAmount: 0,
    currency: 'CNY',
    paymentTerms: '',
    deliveryTerms: '',
    remark: ''
  }
  dialogVisible.value = true
}

const validateProcurementForm = () => {
  const form = formData.value
  if (!form.supplierCode.trim()) {
    ElMessage.warning(t('procurementMessages.supplierCodeRequired'))
    return false
  }
  if (!Number.isSafeInteger(form.warehouseId) || !form.warehouseId || form.warehouseId <= 0) {
    ElMessage.warning(t('procurementMessages.validWarehouseId'))
    return false
  }
  if (!form.purchaseType || !Number.isFinite(form.totalAmount) || form.totalAmount <= 0) {
    ElMessage.warning(t('procurementMessages.validAmountAndType'))
    return false
  }
  return true
}

const buildProcurementOrder = () => ({
  ...formData.value,
  supplierCode: formData.value.supplierCode.trim(),
  orderNo: formData.value.orderNo.trim()
})

const handleSubmit = async () => {
  if (dialogLoading.value || !validateProcurementForm()) return
  dialogLoading.value = true
  try {
    await createProcurementOrderAPI(buildProcurementOrder())
    if (disposed) return
    ElMessage.success(t('procurementMessages.createSuccess'))
    dialogVisible.value = false
    await getList()
  } catch (error: unknown) {
    if (disposed) return
    console.error('Failed to create procurement order:', error)
    ElMessage.error(t('procurementMessages.createFailed'))
  } finally {
    if (!disposed) dialogLoading.value = false
  }
}

const confirmProcurementApproval = (orderNo: string) => ElMessageBox.confirm(
  t('procurementMessages.approveConfirm', { orderNo }),
  t('common.confirm'),
  { confirmButtonText: t('procurementMessages.approve'), cancelButtonText: t('common.cancel'), type: 'warning' }
).then(() => approveProcurementOrderAPI(orderNo))

const promptProcurementRejection = async (orderNo: string) => {
  const { value: reason } = await ElMessageBox.prompt(t('procurementMessages.rejectPrompt'), t('procurementMessages.rejectTitle'), {
    confirmButtonText: t('procurementMessages.reject'),
    cancelButtonText: t('common.cancel'),
    inputValidator: value => Boolean(value.trim()) || t('procurementMessages.reasonRequired')
  })
  return rejectProcurementOrderAPI(orderNo, reason.trim())
}

const runProcurementAction = async (orderNo: string, action: () => Promise<unknown>, successMessage: string, failureMessage: string) => {
  if (processingOrderNo.value) return
  processingOrderNo.value = orderNo
  try {
    await action()
    if (disposed) return
    ElMessage.success(successMessage)
    await getList()
  } catch (error: unknown) {
    if (disposed || error === 'cancel' || error === 'close') return
    console.error('Failed to process procurement order:', error)
    ElMessage.error(failureMessage)
  } finally {
    if (!disposed) processingOrderNo.value = null
  }
}

const handleApprove = (row: ProcurementOrder) => {
  const orderNo = row.orderNo
  if (!orderNo) return
  return runProcurementAction(orderNo, () => confirmProcurementApproval(orderNo), t('procurementMessages.approveSuccess'), t('procurementMessages.approveFailed'))
}

const handleReject = (row: ProcurementOrder) => {
  const orderNo = row.orderNo
  if (!orderNo) return
  return runProcurementAction(orderNo, () => promptProcurementRejection(orderNo), t('procurementMessages.rejectSuccess'), t('procurementMessages.rejectFailed'))
}



const getStatusLabel = (status: string) => {
  const option = statusOptions.value.find(s => s.value === status)
  return option?.label || status
}

type StatusTagType = 'primary' | 'success' | 'warning' | 'danger' | 'info'

const getStatusType = (status: string): StatusTagType => {
  const statusMap: Record<string, StatusTagType> = {
    PENDING: 'warning',
    APPROVED: 'success',
    REJECTED: 'danger',
    COMPLETED: 'primary',
    CANCELLED: 'info'
  }
  return statusMap[status] || 'info'
}

const formatAmount = (amount?: number, currency?: string) => {
  if (amount === undefined || amount === null) return '-'
  return currency ? `${currency} ${amount.toFixed(2)}` : amount.toFixed(2)
}

const handlePageChange = (pageNum: number) => {
  listQuery.value.pageNum = pageNum
  getList()
}

const handlePageSizeChange = (pageSize: number) => {
  listQuery.value.pageSize = pageSize
  listQuery.value.pageNum = 1
  getList()
}

const purchaseTypeLabel = (type?: string) =>
  purchaseTypeOptions.value.find(option => option.value === type)?.label || t('procurementMessages.typeUnknown')
</script>

<template>
  <div class="procurement-container">
    <el-card class="search-card">
      <el-form :inline="true" :model="listQuery" class="search-form">
        <el-form-item  :label="t('procurementMessages.orderNo')">
          <el-input v-model="listQuery.orderNo"  :placeholder="t('procurementMessages.orderNoPlaceholder')" clearable />
        </el-form-item>
        <el-form-item  :label="t('procurementMessages.supplierCode')">
          <el-input v-model="listQuery.supplierCode"  :placeholder="t('procurementMessages.supplierCodePlaceholder')" clearable />
        </el-form-item>
        <el-form-item  :label="t('procurementMessages.status')">
          <el-select v-model="listQuery.status"  :placeholder="t('procurementMessages.selectStatus')" clearable>
            <el-option
              v-for="item in statusOptions"
              :key="item.value"
              :label="item.label"
              :value="item.value"
            />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('common.search') }}</el-button>
          <el-button @click="handleReset">{{ t('common.reset') }}</el-button>
          <el-button type="success" :icon="Plus" @click="handleAdd">{{ t('procurementMessages.createOrder') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <el-table v-loading="listLoading" :data="list" border stripe>
        <el-table-column  :label="t('procurementMessages.orderNo')" prop="orderNo" min-width="140" />
        <el-table-column  :label="t('procurementMessages.supplierCode')" prop="supplierCode" min-width="150" />
        <el-table-column  :label="t('procurementMessages.warehouseId')" prop="warehouseId" min-width="120" />
        <el-table-column  :label="t('procurementMessages.purchaseType')" prop="purchaseType" min-width="120">
          <template #default="{ row }">
            {{ purchaseTypeLabel(row.purchaseType) }}
          </template>
        </el-table-column>
        <el-table-column  :label="t('procurementMessages.status')" min-width="100">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status)">
              {{ getStatusLabel(row.status) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column  :label="t('procurementMessages.totalAmount')" min-width="120">
          <template #default="{ row }">
            {{ formatAmount(row.totalAmount, row.currency) }}
          </template>
        </el-table-column>
        <el-table-column  :label="t('procurementMessages.expectedDelivery')" min-width="160">
          <template #default="{ row }">
            {{ row.expectedDeliveryDate ? formatDateTime(row.expectedDeliveryDate) : '-' }}
          </template>
        </el-table-column>
        <el-table-column  :label="t('procurementMessages.createdAt')" min-width="160">
          <template #default="{ row }">
            {{ row.createdAt ? formatDateTime(row.createdAt) : '-' }}
          </template>
        </el-table-column>
        <el-table-column  :label="t('common.actions')" width="180" fixed="right">
          <template #default="{ row }">
            <el-button
              v-if="row.status === 'PENDING'"
              type="success"
              size="small"
              :icon="Check"
              :loading="processingOrderNo === row.orderNo"
              :loading="processingOrderNo === row.orderNo"
              @click="handleApprove(row as ProcurementOrder)"
            >
              {{ t('procurementMessages.approve') }}
            </el-button>
            <el-button
              v-if="row.status === 'PENDING'"
              type="danger"
              size="small"
              :icon="Close"
              :loading="processingOrderNo === row.orderNo"
              :loading="processingOrderNo === row.orderNo"
              @click="handleReject(row as ProcurementOrder)"
            >
              {{ t('procurementMessages.reject') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>
      <el-pagination v-model:current-page="listQuery.pageNum" v-model:page-size="listQuery.pageSize" :page-sizes="[10, 20, 50, 100]" :total="total" layout="total, sizes, prev, pager, next, jumper" @current-change="handlePageChange" @size-change="handlePageSizeChange" />
    </el-card>

    <el-dialog
      v-model="dialogVisible"
       :title="t('procurementMessages.createTitle')"
      width="min(600px, calc(100vw - 32px))"
      :close-on-click-modal="false"
    >
      <el-form :model="formData" label-width="140px">
        <el-form-item  :label="t('procurementMessages.orderNo')">
          <el-input v-model="formData.orderNo"  :placeholder="t('procurementMessages.orderNoAuto')" />
        </el-form-item>
        <el-form-item  :label="t('procurementMessages.supplierCode')" required>
          <el-input v-model="formData.supplierCode"  :placeholder="t('procurementMessages.supplierCodePlaceholder')" />
        </el-form-item>
        <el-form-item  :label="t('procurementMessages.warehouseId')" required>
          <el-input-number v-model="formData.warehouseId" :min="1" :placeholder="t('procurementMessages.warehouseIdPlaceholder')" />
        </el-form-item>
        <el-form-item  :label="t('procurementMessages.purchaseType')" required>
          <el-select v-model="formData.purchaseType"  :placeholder="t('procurementMessages.selectPurchaseType')">
            <el-option
              v-for="item in purchaseTypeOptions"
              :key="item.value"
              :label="item.label"
              :value="item.value"
            />
          </el-select>
        </el-form-item>
        <el-form-item  :label="t('procurementMessages.currency')">
          <el-select v-model="formData.currency"  :placeholder="t('procurementMessages.selectCurrency')">
            <el-option
              v-for="item in currencyOptions"
              :key="item.value"
              :label="item.label"
              :value="item.value"
            />
          </el-select>
        </el-form-item>
        <el-form-item  :label="t('procurementMessages.totalAmount')">
          <el-input-number v-model="formData.totalAmount" :min="0" :precision="2" />
        </el-form-item>
        <el-form-item  :label="t('procurementMessages.paymentTerms')">
          <el-input v-model="formData.paymentTerms"  :placeholder="t('procurementMessages.paymentTermsPlaceholder')" />
        </el-form-item>
        <el-form-item  :label="t('procurementMessages.deliveryTerms')">
          <el-input v-model="formData.deliveryTerms"  :placeholder="t('procurementMessages.deliveryTermsPlaceholder')" />
        </el-form-item>
        <el-form-item  :label="t('procurementMessages.remark')">
          <el-input v-model="formData.remark" type="textarea" :rows="3" />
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
.procurement-container {
  padding: 20px;
}

.search-card {
  margin-bottom: 20px;
}

.search-form {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}

.table-card {
  min-height: 400px;
}

.text-xs {
  font-size: 12px;
}

.text-gray-500 {
  color: #999;
}
</style>