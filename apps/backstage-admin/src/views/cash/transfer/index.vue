<script setup lang="ts">
import { ref, onMounted, reactive, computed } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { createCashTransferAPI, updateCashTransferAPI, getCashTransferAPI, listActiveBankAccountsAPI, listCashTransfersAPI, deleteCashTransferAPI, submitCashTransferAPI, approveCashTransferAPI, rejectCashTransferAPI, cancelCashTransferAPI } from '@/apis/cash'
import type { BankAccount, CashTransfer, CashTransferPayload } from '@/apis/cash'
import { getLocale, t } from '@/locales'
import { Search, Plus } from '@element-plus/icons-vue'

const listQuery = reactive({ status: '' })
const list = ref<CashTransfer[]>([])
const listLoading = ref(true)
const accounts = ref<BankAccount[]>([])
const dialogVisible = ref(false)
const editingId = ref<number | null>(null)
const detailVisible = ref(false)
const detailLoading = ref(false)
const selectedTransfer = ref<CashTransfer | null>(null)
const saveLoading = ref(false)
const transferForm = reactive({
  fromAccountId: undefined as number | undefined,
  toAccountId: undefined as number | undefined,
  amount: 0,
  type: 'INTERNA_TRANSFER',
  purpose: '',
  remark: ''
})

const getList = async () => {
  listLoading.value = true
  try {
    const params: Record<string, any> = {}
    if (listQuery.status) params.status = listQuery.status
    
    const response = await listCashTransfersAPI(params)
    list.value = response.data || []
  } catch (error) {
    console.error('Failed to load transfer list:', error)
    ElMessage.error(t('cash.transfer.loadFailed'))
  } finally {
    listLoading.value = false
  }
}

const handleSearch = () => {
  getList()
}

const handleReset = () => {
  listQuery.status = ''
  getList()
}

const handleAdd = async () => {
  editingId.value = null
  try {
    const response = await listActiveBankAccountsAPI()
    accounts.value = response.data || []
    Object.assign(transferForm, {
      fromAccountId: undefined,
      toAccountId: undefined,
      amount: 0,
      type: 'INTERNA_TRANSFER',
      purpose: '',
      remark: ''
    })
    dialogVisible.value = true
  } catch (error) {
    console.error('Failed to load bank accounts:', error)
    ElMessage.error(t('cash.transfer.loadAccountsFailed'))
  }
}

const getTransferValidationError = (): string | null => {
  if (!transferForm.fromAccountId || !transferForm.toAccountId || transferForm.amount <= 0 || !transferForm.purpose.trim()) return t('cash.transfer.requiredFields')
  if (transferForm.fromAccountId === transferForm.toAccountId) return t('cash.transfer.differentAccountsRequired')
  const accountIds = accounts.value.map(account => account.id)
  return accountIds.includes(transferForm.fromAccountId) && accountIds.includes(transferForm.toAccountId) ? null : t('cash.transfer.accountUnavailable')
}

const buildTransferPayload = (): CashTransferPayload => ({
  fromAccountId: transferForm.fromAccountId!,
  toAccountId: transferForm.toAccountId!,
  amount: transferForm.amount,
  type: transferForm.type,
  purpose: transferForm.purpose,
  remark: transferForm.remark
})

const persistTransfer = async (payload: CashTransferPayload) => {
  if (editingId.value === null) {
    await createCashTransferAPI(payload)
    ElMessage.success(t('cash.transfer.createSuccess'))
  } else {
    await updateCashTransferAPI(editingId.value, payload)
    ElMessage.success(t('cash.transfer.updateSuccess'))
  }
  dialogVisible.value = false
  editingId.value = null
  await getList()
}

const handleSave = async () => {
  const validationError = getTransferValidationError()
  if (validationError) return ElMessage.warning(validationError)
  saveLoading.value = true
  try {
    await persistTransfer(buildTransferPayload())
  } catch (error) {
    console.error('Failed to save cash transfer:', error)
    ElMessage.error(editingId.value === null ? t('cash.transfer.createFailed') : t('cash.transfer.updateFailed'))
  } finally {
    saveLoading.value = false
  }
}

const handleEdit = async (row: CashTransfer) => {
  try {
    const response = await listActiveBankAccountsAPI()
    accounts.value = response.data || []
    editingId.value = row.id
    Object.assign(transferForm, {
      fromAccountId: row.fromAccountId,
      toAccountId: row.toAccountId,
      amount: row.amount,
      type: row.type,
      purpose: row.purpose,
      remark: row.remark || ''
    })
    dialogVisible.value = true
  } catch (error) {
    console.error('Failed to load bank accounts for transfer editing:', error)
    ElMessage.error(t('cash.transfer.loadAccountsFailed'))
  }
}

const handleView = async (row: CashTransfer) => {
  detailLoading.value = true
  try {
    const response = await getCashTransferAPI(row.id)
    selectedTransfer.value = response.data
    detailVisible.value = true
  } catch (error) {
    console.error('Failed to load transfer details:', error)
    ElMessage.error(t('cash.transfer.detailFailed'))
  } finally {
    detailLoading.value = false
  }
}

const handleSubmit = async (row: CashTransfer) => {
  try {
    await submitCashTransferAPI(row.id)
    ElMessage.success(t('cash.transfer.submitSuccess'))
    await getList()
  } catch (error) {
    console.error('Failed to submit transfer:', error)
    ElMessage.error(t('cash.transfer.submitFailed'))
  }
}

const handleApprove = async (row: CashTransfer) => {
  try {
    await approveCashTransferAPI(row.id)
    ElMessage.success(t('cash.transfer.approveSuccess'))
    await getList()
  } catch (error) {
    console.error('Failed to approve transfer:', error)
    ElMessage.error(t('cash.transfer.approveFailed'))
  }
}

const handleReject = async (row: CashTransfer) => {
  try {
    await rejectCashTransferAPI(row.id)
    ElMessage.success(t('cash.transfer.rejectSuccess'))
    await getList()
  } catch (error) {
    console.error('Failed to reject transfer:', error)
    ElMessage.error(t('cash.transfer.rejectFailed'))
  }
}

const handleCancel = async (row: CashTransfer) => {
  try {
    await cancelCashTransferAPI(row.id)
    ElMessage.success(t('cash.transfer.cancelSuccess'))
    await getList()
  } catch (error) {
    console.error('Failed to cancel transfer:', error)
    ElMessage.error(t('cash.transfer.cancelFailed'))
  }
}

const handleDelete = async (row: CashTransfer) => {
  try {
    await ElMessageBox.confirm(t('cash.transfer.confirmDelete'), t('common.warning'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await deleteCashTransferAPI(row.id)
    ElMessage.success(t('cash.transfer.deleteSuccess'))
    await getList()
  } catch (error) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to delete transfer:', error)
      ElMessage.error(t('cash.transfer.deleteFailed'))
    }
  }
}

const formatMoney = (value: number | undefined | null) => {
  if (value === undefined || value === null) return '0.00'
  return new Intl.NumberFormat(getLocale(), { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(value)
}

const statusOptions = computed(() => [
  { label: t('cash.transfer.draft'), value: 'DRAFT' },
  { label: t('cash.transfer.pending'), value: 'PENDING_APPROVAL' },
  { label: t('cash.transfer.approved'), value: 'APPROVED' },
  { label: t('cash.transfer.rejected'), value: 'REJECTED' },
  { label: t('cash.transfer.executed'), value: 'EXECUTED' },
  { label: t('cash.transfer.cancelled'), value: 'CANCELLED' }
])

const getStatusLabel = (status: string) => {
  const statusMap: Record<string, string> = {
    DRAFT: t('cash.transfer.draft'),
    PENDING_APPROVAL: t('cash.transfer.pending'),
    APPROVED: t('cash.transfer.approved'),
    REJECTED: t('cash.transfer.rejected'),
    EXECUTED: t('cash.transfer.executed'),
    CANCELLED: t('cash.transfer.cancelled')
  }
  return statusMap[status] || status
}

const getStatusType = (status: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' => {
  const typeMap: Record<string, 'primary' | 'success' | 'warning' | 'info' | 'danger'> = {
    DRAFT: 'info',
    PENDING_APPROVAL: 'warning',
    APPROVED: 'success',
    REJECTED: 'danger',
    EXECUTED: 'success',
    CANCELLED: 'info'
  }
  return typeMap[status] || 'info'
}

onMounted(() => {
  getList()
})
</script>

<template>
  <div class="cash-transfer-container">
    <el-card>
      <template #header>
        <div class="card-header">
          <span>{{ t('cash.transfer.title') }}</span>
          <el-button type="primary" @click="handleAdd">
            <el-icon><Plus /></el-icon>
            {{ t('common.add') }}
          </el-button>
        </div>
      </template>
      
      <el-form inline class="search-form">
        <el-form-item :label="t('cash.transfer.status')">
          <el-select v-model="listQuery.status" clearable>
            <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" @click="handleSearch">
            <el-icon><Search /></el-icon>
            {{ t('common.search') }}
          </el-button>
          <el-button @click="handleReset">{{ t('common.reset') }}</el-button>
        </el-form-item>
      </el-form>
      <el-table v-loading="listLoading" :data="list" border style="width: 100%">
        <el-table-column prop="id"  :label="t('cash.transfer.id')"  width="80" />
        <el-table-column prop="transferNo"  :label="t('cash.transfer.transferNo')"  width="180" />
        <el-table-column prop="fromAccountName"  :label="t('cash.transfer.fromAccount')"  min-width="150" />
        <el-table-column prop="toAccountName"  :label="t('cash.transfer.toAccount')"  min-width="150" />
        <el-table-column prop="amount"  :label="t('cash.transfer.amount')"  width="150">
          <template #default="{ row }">
            {{ row.currency }} {{ formatMoney(row.amount) }}
          </template>
        </el-table-column>
        <el-table-column prop="status"  :label="t('cash.transfer.status')"  width="120">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status)" size="small">
              {{ getStatusLabel(row.status) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="createdAt"  :label="t('cash.transfer.createdAt')"  width="180" />
        <el-table-column fixed="right"  :label="t('cash.transfer.operations')"  width="260">
          <template #default="{ row }">
            <el-button link type="primary" size="small" :loading="detailLoading" @click="handleView(row as CashTransfer)">{{ t('cash.transfer.view') }}</el-button>
            <el-button v-if="row.status === 'DRAFT'" link type="primary" size="small" @click="handleEdit(row as CashTransfer)">{{ t('cash.transfer.edit') }}</el-button>
            <el-button v-if="row.status === 'DRAFT'" link type="success" size="small" @click="handleSubmit(row as CashTransfer)">{{ t('cash.transfer.submit') }}</el-button>
            <el-button v-if="row.status === 'PENDING_APPROVAL'" link type="success" size="small" @click="handleApprove(row as CashTransfer)">{{ t('cash.transfer.approve') }}</el-button>
            <el-button v-if="row.status === 'PENDING_APPROVAL'" link type="danger" size="small" @click="handleReject(row as CashTransfer)">{{ t('cash.transfer.reject') }}</el-button>
            <el-button v-if="row.status === 'DRAFT'" link type="danger" size="small" @click="handleCancel(row as CashTransfer)">{{ t('cash.transfer.cancel') }}</el-button>
            <el-button v-if="row.status === 'DRAFT'" link type="danger" size="small" @click="handleDelete(row as CashTransfer)">{{ t('common.delete') }}</el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>
    <el-dialog v-model="detailVisible" :title="t('cash.transfer.detailTitle')" width="760px">
      <el-descriptions v-if="selectedTransfer" :column="2" border>
        <el-descriptions-item :label="t('cash.transfer.transferNo')">{{ selectedTransfer.transferNo }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.transfer.status')">{{ getStatusLabel(selectedTransfer.status) }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.transfer.fromAccount')">{{ selectedTransfer.fromAccountName }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.transfer.toAccount')">{{ selectedTransfer.toAccountName }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.transfer.amount')">{{ selectedTransfer.currency }} {{ formatMoney(selectedTransfer.amount) }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.transfer.type')">{{ selectedTransfer.type === 'INTERNA_TRANSFER' ? t('cash.transfer.internal') : t('cash.transfer.external') }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.transfer.purpose')" :span="2">{{ selectedTransfer.purpose }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.transfer.transferDate')">{{ selectedTransfer.transferDate || '-' }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.transfer.createdAt')">{{ selectedTransfer.createdAt }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.transfer.creatorName')">{{ selectedTransfer.creatorName }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.transfer.approverName')">{{ selectedTransfer.approverName || '-' }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.transfer.approvedAt')">{{ selectedTransfer.approvedAt || '-' }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.transfer.executorName')">{{ selectedTransfer.executorName || '-' }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.transfer.executedAt')">{{ selectedTransfer.executedAt || '-' }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.transfer.remark')" :span="2">{{ selectedTransfer.remark || '-' }}</el-descriptions-item>
      </el-descriptions>
      <template #footer>
        <el-button @click="detailVisible = false">{{ t('common.cancel') }}</el-button>
      </template>
    </el-dialog>
    <el-dialog v-model="dialogVisible"  :title="editingId === null ? t('cash.transfer.createTitle') : t('cash.transfer.editTitle')" width="560px">
      <el-form :model="transferForm" label-width="130px">
        <el-form-item :label="t('cash.transfer.fromAccount')">
          <el-select v-model="transferForm.fromAccountId" filterable>
            <el-option v-for="account in accounts" :key="account.id" :value="account.id" :label="account.accountName + ' (' + account.accountCode + ')'" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('cash.transfer.toAccount')">
          <el-select v-model="transferForm.toAccountId" filterable>
            <el-option v-for="account in accounts" :key="account.id" :value="account.id" :label="account.accountName + ' (' + account.accountCode + ')'" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('cash.transfer.amount')">
          <el-input-number v-model="transferForm.amount" :min="0.01" :precision="2" />
        </el-form-item>
        <el-form-item :label="t('cash.transfer.type')">
          <el-select v-model="transferForm.type">
            <el-option :label="t('cash.transfer.internal')" value="INTERNA_TRANSFER" />
            <el-option :label="t('cash.transfer.external')" value="EXTERNAL_TRANSFER" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('cash.transfer.purpose')">
          <el-input v-model="transferForm.purpose" />
        </el-form-item>
        <el-form-item :label="t('cash.transfer.remark')">
          <el-input v-model="transferForm.remark" type="textarea" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="dialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" :loading="saveLoading" @click="handleSave">{{ t('common.save') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.search-form {
  margin-bottom: 20px;
}

.cash-transfer-container {
  padding: 20px;
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}
</style>