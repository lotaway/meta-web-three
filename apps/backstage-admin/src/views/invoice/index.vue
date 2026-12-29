<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount, reactive, computed } from 'vue'
import { useI18n } from 'vue-i18n'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Search, Plus, Refresh } from '@element-plus/icons-vue'
import {
  getInvoiceListAPI,
  getInvoiceByIdAPI,
  createInvoiceAPI,
  issueInvoiceAPI,
  printInvoiceAPI,
  voidInvoiceAPI,
  redFlushInvoiceAPI,
  type InvoiceDTO,
  type InvoiceRequest,
} from '@/apis/invoice'
import { MESSAGE_DURATION_SHORT, DEFAULT_PAGE_SIZE, PAGE_SIZE_OPTIONS } from '@/constants'
import { formatDateTime } from '@/utils/datetime'

const { t } = useI18n()
const loading = ref(false)
const submitting = ref(false)
const detailLoading = ref(false)
let disposed = false
let listRequestId = 0
let detailRequestId = 0

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
  detailRequestId += 1
})
const list = ref<InvoiceDTO[]>([])
const total = ref(0)

const query = reactive({
  pageNum: 1,
  pageSize: DEFAULT_PAGE_SIZE,
  status: undefined as string | undefined,
  customerId: undefined as number | undefined,
  startDate: undefined as string | undefined,
  endDate: undefined as string | undefined,
})

const dialogVisible = ref(false)
const dialogTitle = ref('')
const detailVisible = ref(false)
const detail = ref<InvoiceDTO>({})

const form = reactive<InvoiceRequest>({
  invoiceNo: '',
  orderNo: '',
  customerId: 0,
  customerName: '',
  customerTaxNo: '',
  type: 'NORMAL',
  amount: 0,
  taxRate: '13',
})

const statusOptions = computed(() => [
  { label: t('invoiceMessages.statusDraft'), value: 'DRAFT' },
  { label: t('invoiceMessages.statusIssued'), value: 'ISSUED' },
  { label: t('invoiceMessages.statusPrinted'), value: 'PRINTED' },
  { label: t('invoiceMessages.statusVoided'), value: 'VOIDED' },
  { label: t('invoiceMessages.statusRedFlushed'), value: 'RED_FLUSHED' },
])

const typeOptions = computed(() => [
  { label: t('invoiceMessages.typeNormal'), value: 'NORMAL' },
  { label: t('invoiceMessages.typeSimplified'), value: 'SIMPLIFIED' },
  { label: t('invoiceMessages.typeSpecial'), value: 'SPECIAL' },
])

const statusLabel = (status?: string) => statusOptions.value.find(item => item.value === status)?.label || t('invoiceMessages.statusUnknown')

const typeLabel = (type?: string) => typeOptions.value.find(item => item.value === type)?.label || t('invoiceMessages.typeUnknown')

const getList = async () => {
  const requestId = ++listRequestId
  loading.value = true
  try {
    const res = await getInvoiceListAPI({ ...query })
    if (disposed || requestId !== listRequestId) return
    list.value = res.data.list || []
    total.value = res.data.total || 0
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load invoice list:', error)
    ElMessage.error(t('invoiceMessages.loadFailed'))
  } finally {
    if (!disposed && requestId === listRequestId) loading.value = false
  }
}

onMounted(() => { getList() })

const handleSearch = () => {
  query.pageNum = 1
  getList()
}

const handleReset = () => {
  query.status = undefined
  query.customerId = undefined
  query.startDate = undefined
  query.endDate = undefined
  query.pageNum = 1
  getList()
}

const handleAdd = () => {
  dialogTitle.value = t('invoiceMessages.createTitle')
  form.invoiceNo = ''
  form.orderNo = ''
  form.customerId = 0
  form.customerName = ''
  form.customerTaxNo = ''
  form.type = 'NORMAL'
  form.amount = 0
  form.taxRate = '13'
  dialogVisible.value = true
}

const validateInvoiceForm = () => {
  const required = form.invoiceNo.trim() && form.orderNo.trim() &&
    form.customerName.trim() && form.customerTaxNo.trim()
  if (!required) {
    ElMessage.warning(t('invoiceMessages.requiredFields'))
    return false
  }
  const validAmount = Number.isSafeInteger(form.customerId) && form.customerId > 0 &&
    Number.isFinite(form.amount) && form.amount > 0
  if (!validAmount) {
    ElMessage.warning(t('invoiceMessages.invalidAmountOrCustomer'))
    return false
  }
  return true
}

const buildInvoicePayload = () => ({
  ...form,
  invoiceNo: form.invoiceNo.trim(),
  orderNo: form.orderNo.trim(),
  customerName: form.customerName.trim(),
  customerTaxNo: form.customerTaxNo.trim()
})

const reportInvoiceCreateFailure = (error: unknown) => {
  console.error('Failed to create invoice:', error)
  ElMessage.error(t('invoiceMessages.createFailed'))
}

const handleCreate = async () => {
  if (submitting.value || !validateInvoiceForm()) return
  submitting.value = true
  try {
    await createInvoiceAPI(buildInvoicePayload())
    if (disposed) return
    ElMessage.success({ message: t('invoiceMessages.createSuccess'), duration: MESSAGE_DURATION_SHORT })
    dialogVisible.value = false
    await getList()
  } catch (error: unknown) {
    if (!disposed) reportInvoiceCreateFailure(error)
  } finally {
    if (!disposed) submitting.value = false
  }
}

const handleView = async (row: InvoiceDTO) => {
  if (!Number.isSafeInteger(row.id) || !row.id || row.id <= 0) return
  const requestId = ++detailRequestId
  detailLoading.value = true
  detailVisible.value = true
  try {
    const res = await getInvoiceByIdAPI(row.id)
    if (disposed || requestId !== detailRequestId) return
    detail.value = res.data
  } catch (error: unknown) {
    if (disposed || requestId !== detailRequestId) return
    console.error('Failed to load invoice:', error)
    detailVisible.value = false
    ElMessage.error(t('invoiceMessages.detailFailed'))
  } finally {
    if (!disposed && requestId === detailRequestId) detailLoading.value = false
  }
}

const handleIssue = async (row: InvoiceDTO) => {
  if (!Number.isSafeInteger(row.id) || !row.id || row.id <= 0) return
  try {
    const { value } = await ElMessageBox.prompt(t('invoiceMessages.issuerPrompt'), t('invoiceMessages.issueTitle'), {
      confirmButtonText: t('common.submit'),
      cancelButtonText: t('common.cancel'),
      inputPlaceholder: t('invoiceMessages.issuerPlaceholder'),
      inputValidator: value => Boolean(value.trim()) || t('invoiceMessages.issuerRequired')
    })
    await issueInvoiceAPI(row.id, value.trim())
    if (disposed) return
    ElMessage.success({ message: t('invoiceMessages.issueSuccess'), duration: MESSAGE_DURATION_SHORT })
    await getList()
  } catch (error: unknown) {
    if (disposed || error === 'cancel' || error === 'close') return
    console.error('Failed to issue invoice:', error)
    ElMessage.error(t('invoiceMessages.issueFailed'))
  }
}
const handlePrint = async (row: InvoiceDTO) => {
  if (!Number.isSafeInteger(row.id) || !row.id || row.id <= 0) return
  try {
    await ElMessageBox.confirm(t('invoiceMessages.printConfirm'), t('common.confirm'), {
      confirmButtonText: t('invoiceMessages.print'),
      cancelButtonText: t('common.cancel'),
      type: 'info'
    })
    await printInvoiceAPI(row.id)
    if (disposed) return
    ElMessage.success({ message: t('invoiceMessages.printSuccess'), duration: MESSAGE_DURATION_SHORT })
    await getList()
  } catch (error: unknown) {
    if (disposed || error === 'cancel' || error === 'close') return
    console.error('Failed to print invoice:', error)
    ElMessage.error(t('invoiceMessages.printFailed'))
  }
}

const handleVoid = async (row: InvoiceDTO) => {
  if (!Number.isSafeInteger(row.id) || !row.id || row.id <= 0) return
  try {
    const { value } = await ElMessageBox.prompt(t('invoiceMessages.voidReasonPrompt'), t('invoiceMessages.voidTitle'), {
      confirmButtonText: t('common.submit'),
      cancelButtonText: t('common.cancel'),
      inputPlaceholder: t('invoiceMessages.reasonPlaceholder'),
      inputValidator: value => Boolean(value.trim()) || t('invoiceMessages.reasonRequired')
    })
    await voidInvoiceAPI(row.id, value.trim())
    if (disposed) return
    ElMessage.success({ message: t('invoiceMessages.voidSuccess'), duration: MESSAGE_DURATION_SHORT })
    await getList()
  } catch (error: unknown) {
    if (disposed || error === 'cancel' || error === 'close') return
    console.error('Failed to void invoice:', error)
    ElMessage.error(t('invoiceMessages.voidFailed'))
  }
}
const handleRedFlush = async (row: InvoiceDTO) => {
  if (!Number.isSafeInteger(row.id) || !row.id || row.id <= 0) return
  try {
    const { value } = await ElMessageBox.prompt(t('invoiceMessages.redFlushReasonPrompt'), t('invoiceMessages.redFlushTitle'), {
      confirmButtonText: t('common.submit'),
      cancelButtonText: t('common.cancel'),
      inputPlaceholder: t('invoiceMessages.reasonPlaceholder'),
      inputValidator: value => Boolean(value.trim()) || t('invoiceMessages.reasonRequired')
    })
    await redFlushInvoiceAPI(row.id, value.trim())
    if (disposed) return
    ElMessage.success({ message: t('invoiceMessages.redFlushSuccess'), duration: MESSAGE_DURATION_SHORT })
    await getList()
  } catch (error: unknown) {
    if (disposed || error === 'cancel' || error === 'close') return
    console.error('Failed to red flush invoice:', error)
    ElMessage.error(t('invoiceMessages.redFlushFailed'))
  }
}
const getStatusTag = (status?: string): 'info' | 'success' | 'warning' | 'danger' | 'primary' => {
  const map: Record<string, 'info' | 'success' | 'warning' | 'danger' | 'primary'> = {
    DRAFT: 'info', ISSUED: 'success', PRINTED: 'primary', VOIDED: 'danger', RED_FLUSHED: 'warning',
  }
  return map[status || ''] || 'info'
}
</script>

<template>
  <div class="invoice-container">
    <el-card class="search-card">
      <el-form :inline="true" :model="query">
        <el-form-item :label="t('invoiceMessages.status')">
          <el-select v-model="query.status"  :placeholder="t('invoiceMessages.selectStatus')" clearable style="width: 140px">
            <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('invoiceMessages.customerId')">
          <el-input-number v-model="query.customerId" :min="1"  :placeholder="t('invoiceMessages.customerId')" clearable />
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('common.search') }}</el-button>
          <el-button :icon="Refresh" @click="handleReset">{{ t('common.reset') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <div class="toolbar">
        <el-button type="primary" :icon="Plus" @click="handleAdd">{{ t('invoiceMessages.createInvoice') }}</el-button>
      </div>

      <el-table v-loading="loading" :data="list" border stripe>
        <el-table-column prop="id" :label="t('common.id')" width="70" />
        <el-table-column prop="invoiceNo" :label="t('invoiceMessages.invoiceNo')" width="160" />
        <el-table-column prop="orderNo" :label="t('invoiceMessages.orderNo')" width="160" />
        <el-table-column prop="customerName" :label="t('invoiceMessages.customer')" min-width="120" />
        <el-table-column prop="amount" :label="t('invoiceMessages.amount')" width="100">
          <template #default="{ row }">¥{{ row.amount?.toFixed(2) }}</template>
        </el-table-column>
        <el-table-column prop="taxRate" :label="t('invoiceMessages.taxRate')" width="80">
          <template #default="{ row }">{{ row.taxRate }}%</template>
        </el-table-column>
        <el-table-column prop="status" :label="t('invoiceMessages.status')" width="110">
          <template #default="{ row }">
            <el-tag :type="getStatusTag(row.status)">{{ statusLabel(row.status) }}</el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="createTime" :label="t('invoiceMessages.created')" width="170">
          <template #default="{ row }">{{ row.createTime ? formatDateTime(row.createTime) : '-' }}</template>
        </el-table-column>
        <el-table-column :label="t('common.actions')" width="310" fixed="right">
          <template #default="{ row }">
            <el-button link type="primary" size="small" @click="handleView(row)">{{ t('invoiceMessages.view') }}</el-button>
            <el-button v-if="row.status === 'DRAFT'" link type="success" size="small" @click="handleIssue(row)">{{ t('invoiceMessages.issue') }}</el-button>
            <el-button v-if="row.status === 'ISSUED'" link type="primary" size="small" @click="handlePrint(row)">{{ t('invoiceMessages.print') }}</el-button>
            <el-button v-if="row.status === 'DRAFT' || row.status === 'ISSUED'" link type="danger" size="small" @click="handleVoid(row)">{{ t('invoiceMessages.void') }}</el-button>
            <el-button v-if="row.status === 'ISSUED' || row.status === 'PRINTED'" link type="warning" size="small" @click="handleRedFlush(row)">{{ t('invoiceMessages.redFlush') }}</el-button>
          </template>
        </el-table-column>
      </el-table>
      <el-pagination
        v-model:current-page="query.pageNum"
        v-model:page-size="query.pageSize"
        :page-sizes="PAGE_SIZE_OPTIONS"
        :total="total"
        layout="total, sizes, prev, pager, next, jumper"
        @size-change="getList"
        @current-change="getList"
        class="pagination"
      />
    </el-card>

    <el-dialog v-model="dialogVisible" :title="dialogTitle" width="550px" :close-on-click-modal="false">
      <el-form :model="form" label-width="130px">
        <el-form-item  :label="t('invoiceMessages.invoiceNo')" prop="invoiceNo">
          <el-input v-model="form.invoiceNo"  :placeholder="t('invoiceMessages.invoiceNoPlaceholder')" />
        </el-form-item>
        <el-form-item  :label="t('invoiceMessages.orderNo')" prop="orderNo">
          <el-input v-model="form.orderNo"  :placeholder="t('invoiceMessages.orderNoPlaceholder')" />
        </el-form-item>
        <el-row :gutter="20">
          <el-col :xs="24" :sm="12" :span="12">
            <el-form-item  :label="t('invoiceMessages.customerId')" prop="customerId">
              <el-input-number v-model="form.customerId" :min="1" style="width: 100%" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :sm="12" :span="12">
            <el-form-item  :label="t('invoiceMessages.type')" prop="type">
              <el-select v-model="form.type" style="width: 100%">
                <el-option v-for="item in typeOptions" :key="item.value" :label="item.label" :value="item.value" />
              </el-select>
            </el-form-item>
          </el-col>
        </el-row>
        <el-form-item  :label="t('invoiceMessages.customerName')" prop="customerName">
          <el-input v-model="form.customerName"  :placeholder="t('invoiceMessages.customerNamePlaceholder')" />
        </el-form-item>
        <el-form-item  :label="t('invoiceMessages.customerTaxNo')" prop="customerTaxNo">
          <el-input v-model="form.customerTaxNo"  :placeholder="t('invoiceMessages.taxNoPlaceholder')" />
        </el-form-item>
        <el-row :gutter="20">
          <el-col :xs="24" :sm="12" :span="12">
            <el-form-item  :label="t('invoiceMessages.amount')" prop="amount">
              <el-input-number v-model="form.amount" :min="0" :precision="2" style="width: 100%" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :sm="12" :span="12">
            <el-form-item  :label="t('invoiceMessages.taxRate')" prop="taxRate">
              <el-select v-model="form.taxRate" style="width: 100%">
                <el-option label="0%" value="0" />
                <el-option label="3%" value="3" />
                <el-option label="6%" value="6" />
                <el-option label="9%" value="9" />
                <el-option label="13%" value="13" />
              </el-select>
            </el-form-item>
          </el-col>
        </el-row>
      </el-form>
      <template #footer>
        <el-button @click="dialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" :loading="submitting" @click="handleCreate">{{ t('invoiceMessages.create') }}</el-button>
      </template>
    </el-dialog>

    <el-dialog v-model="detailVisible"  :title="t('invoiceMessages.detailTitle')" width="min(600px, calc(100vw - 32px))">
      <el-descriptions v-loading="detailLoading" :column="2" border>
        <el-descriptions-item  :label="t('common.id')">{{ detail.id }}</el-descriptions-item>
        <el-descriptions-item  :label="t('invoiceMessages.invoiceNo')">{{ detail.invoiceNo }}</el-descriptions-item>
        <el-descriptions-item  :label="t('invoiceMessages.orderNo')">{{ detail.orderNo }}</el-descriptions-item>
        <el-descriptions-item  :label="t('invoiceMessages.customer')">{{ detail.customerName }}</el-descriptions-item>
        <el-descriptions-item  :label="t('invoiceMessages.customerTaxNo')">{{ detail.customerTaxNo }}</el-descriptions-item>
        <el-descriptions-item  :label="t('invoiceMessages.type')">{{ typeLabel(detail.type) }}</el-descriptions-item>
        <el-descriptions-item  :label="t('invoiceMessages.amount')">¥{{ detail.amount?.toFixed(2) }}</el-descriptions-item>
        <el-descriptions-item  :label="t('invoiceMessages.taxRate')">{{ detail.taxRate }}%</el-descriptions-item>
        <el-descriptions-item  :label="t('invoiceMessages.status')">
          <el-tag :type="getStatusTag(detail.status)">{{ statusLabel(detail.status) }}</el-tag>
        </el-descriptions-item>
        <el-descriptions-item  :label="t('invoiceMessages.issuer')">{{ detail.issuer || '-' }}</el-descriptions-item>
        <el-descriptions-item  :label="t('invoiceMessages.issueDate')">{{ detail.issueDate ? formatDateTime(detail.issueDate) : '-' }}</el-descriptions-item>
        <el-descriptions-item  :label="t('invoiceMessages.printDate')">{{ detail.printDate ? formatDateTime(detail.printDate) : '-' }}</el-descriptions-item>
        <el-descriptions-item  :label="t('invoiceMessages.voidReason')" :span="2">{{ detail.voidReason || '-' }}</el-descriptions-item>
        <el-descriptions-item  :label="t('invoiceMessages.redFlushReason')" :span="2">{{ detail.redFlushReason || '-' }}</el-descriptions-item>
      </el-descriptions>
      <template #footer>
        <el-button @click="detailVisible = false">{{ t('invoiceMessages.close') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.invoice-container {
  padding: 20px;
}
.search-card {
  margin-bottom: 20px;
}
.table-card {
  margin-bottom: 20px;
}
.toolbar {
  display: flex;
  justify-content: space-between;
  margin-bottom: 16px;
}
.pagination {
  margin-top: 20px;
  justify-content: flex-end;
}
</style>
