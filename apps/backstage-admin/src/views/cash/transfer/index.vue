<script setup lang="ts">
import { ref, onMounted, reactive } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { createCashTransferAPI, listActiveBankAccountsAPI, listCashTransfersAPI, deleteCashTransferAPI, submitCashTransferAPI, approveCashTransferAPI, rejectCashTransferAPI, cancelCashTransferAPI } from '@/apis/cash'
import type { BankAccount, CashTransfer } from '@/apis/cash'
import { DEFAULT_PAGE_SIZE } from '@/constants'
import { t } from '@/locales'
import { Search, Plus, Delete, Check, Close } from '@element-plus/icons-vue'

const listQuery = reactive({
  pageNum: 1,
  pageSize: DEFAULT_PAGE_SIZE,
  status: ''
})
const list = ref<CashTransfer[]>([])
const total = ref(0)
const listLoading = ref(true)
const accounts = ref<BankAccount[]>([])
const dialogVisible = ref(false)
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
    listLoading.value = false
    list.value = response.data || []
    total.value = response.data?.length || 0
  } catch (error) {
    listLoading.value = false
    console.error('Failed to load transfer list:', error)
  }
}

const handleSearch = () => {
  listQuery.pageNum = 1
  getList()
}

const handleReset = () => {
  listQuery.status = ''
  listQuery.pageNum = 1
  getList()
}

const handleAdd = async () => {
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

const handleCreate = async () => {
  if (!transferForm.fromAccountId || !transferForm.toAccountId || transferForm.amount <= 0 || !transferForm.purpose.trim()) {
    ElMessage.warning(t('cash.transfer.requiredFields'))
    return
  }
  if (transferForm.fromAccountId === transferForm.toAccountId) {
    ElMessage.warning(t('cash.transfer.differentAccountsRequired'))
    return
  }
  const fromAccount = accounts.value.find(account => account.id === transferForm.fromAccountId)
  const toAccount = accounts.value.find(account => account.id === transferForm.toAccountId)
  if (!fromAccount || !toAccount) {
    ElMessage.warning(t('cash.transfer.accountUnavailable'))
    return
  }
  saveLoading.value = true
  try {
    await createCashTransferAPI({
      fromAccountId: fromAccount.id,
      fromAccountName: fromAccount.accountName,
      toAccountId: toAccount.id,
      toAccountName: toAccount.accountName,
      amount: transferForm.amount,
      currency: fromAccount.currency || 'CNY',
      type: transferForm.type,
      purpose: transferForm.purpose,
      remark: transferForm.remark
    })
    ElMessage.success(t('cash.transfer.createSuccess'))
    dialogVisible.value = false
    await getList()
  } catch (error) {
    console.error('Failed to create cash transfer:', error)
    ElMessage.error(t('cash.transfer.createFailed'))
  } finally {
    saveLoading.value = false
  }
}

const handleSubmit = async (row: CashTransfer) => {
  try {
    await submitCashTransferAPI(row.id)
    ElMessage.success('Submitted successfully')
    getList()
  } catch (error) {
    console.error('Failed to submit transfer:', error)
  }
}

const handleApprove = async (row: CashTransfer) => {
  try {
    await approveCashTransferAPI(row.id)
    ElMessage.success('Approved successfully')
    getList()
  } catch (error) {
    console.error('Failed to approve transfer:', error)
  }
}

const handleReject = async (row: CashTransfer) => {
  try {
    await rejectCashTransferAPI(row.id)
    ElMessage.success('Rejected successfully')
    getList()
  } catch (error) {
    console.error('Failed to reject transfer:', error)
  }
}

const handleCancel = async (row: CashTransfer) => {
  try {
    await cancelCashTransferAPI(row.id)
    ElMessage.success('Cancelled successfully')
    getList()
  } catch (error) {
    console.error('Failed to cancel transfer:', error)
  }
}

const handleDelete = async (row: CashTransfer) => {
  try {
    await ElMessageBox.confirm('Are you sure to delete this record?', 'Confirm', {
      confirmButtonText: 'Confirm',
      cancelButtonText: 'Cancel',
      type: 'warning'
    })
    await deleteCashTransferAPI(row.id)
    ElMessage.success('Deleted successfully')
    getList()
  } catch (error) {
    if (error !== 'cancel') {
      console.error('Failed to delete transfer:', error)
    }
  }
}

const formatMoney = (value: number | undefined | null) => {
  if (value === undefined || value === null) return '0.00'
  return new Intl.NumberFormat('zh-CN', { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(value)
}

const getStatusLabel = (status: string) => {
  const statusMap: Record<string, string> = {
    DRAFT: 'Draft',
    PENDING_APPROVAL: 'Pending',
    APPROVED: 'Approved',
    REJECTED: 'Rejected',
    EXECUTED: 'Executed',
    CANCELLED: 'Cancelled'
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
          <span>{{ t('cash.transfer.title') || 'Cash Transfer Management' }}</span>
          <el-button type="primary" @click="handleAdd">
            <el-icon><Plus /></el-icon>
            {{ t('common.add') }}
          </el-button>
        </div>
      </template>
      
      <el-table v-loading="listLoading" :data="list" border style="width: 100%">
        <el-table-column prop="id" label="ID" width="80" />
        <el-table-column prop="transferNo" label="Transfer No." width="180" />
        <el-table-column prop="fromAccountName" label="From Account" min-width="150" />
        <el-table-column prop="toAccountName" label="To Account" min-width="150" />
        <el-table-column prop="amount" label="Amount" width="150">
          <template #default="{ row }">
            ¥{{ formatMoney(row.amount) }}
          </template>
        </el-table-column>
        <el-table-column prop="status" label="Status" width="120">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status)" size="small">
              {{ getStatusLabel(row.status) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="createdAt" label="Created At" width="180" />
        <el-table-column fixed="right" label="Operations" width="200">
          <template #default="{ row }">
            <el-button v-if="row.status === 'DRAFT'" link type="success" size="small" @click="handleSubmit(row as CashTransfer)">Submit</el-button>
            <el-button v-if="row.status === 'PENDING_APPROVAL'" link type="success" size="small" @click="handleApprove(row as CashTransfer)">Approve</el-button>
            <el-button v-if="row.status === 'PENDING_APPROVAL'" link type="danger" size="small" @click="handleReject(row as CashTransfer)">Reject</el-button>
            <el-button v-if="row.status === 'DRAFT'" link type="danger" size="small" @click="handleCancel(row as CashTransfer)">Cancel</el-button>
            <el-button v-if="row.status === 'DRAFT'" link type="danger" size="small" @click="handleDelete(row as CashTransfer)">Delete</el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>
    <el-dialog v-model="dialogVisible" :title="t('cash.transfer.createTitle')" width="560px">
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
        <el-button type="primary" :loading="saveLoading" @click="handleCreate">{{ t('common.save') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.cash-transfer-container {
  padding: 20px;
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}
</style>