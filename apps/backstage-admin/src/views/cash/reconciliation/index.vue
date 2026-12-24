<script setup lang="ts">
import { ref, onMounted, reactive } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { createBankReconciliationAPI, listActiveBankAccountsAPI, listBankReconciliationsAPI, deleteBankReconciliationAPI, submitBankReconciliationAPI, approveBankReconciliationAPI } from '@/apis/cash'
import type { BankAccount, BankReconciliation } from '@/apis/cash'
import { DEFAULT_PAGE_SIZE } from '@/constants'
import { t } from '@/locales'
import { Search, Plus, Delete, Check } from '@element-plus/icons-vue'

const listQuery = reactive({
  pageNum: 1,
  pageSize: DEFAULT_PAGE_SIZE,
  status: ''
})
const list = ref<BankReconciliation[]>([])
const total = ref(0)
const listLoading = ref(true)
const accounts = ref<BankAccount[]>([])
const dialogVisible = ref(false)
const saveLoading = ref(false)
const reconciliationForm = reactive({
  bankAccountId: undefined as number | undefined,
  statementDate: '',
  statementEndDate: '',
  bankBalance: 0,
  bookBalance: 0,
  remark: '',
  items: [] as Array<{ itemType: string; itemNo: string; itemDate: string; bankAmount: number; bookAmount: number; description: string; remark: string }>
})

const getList = async () => {
  listLoading.value = true
  try {
    const params: Record<string, any> = {}
    if (listQuery.status) params.status = listQuery.status
    
    const response = await listBankReconciliationsAPI(params)
    listLoading.value = false
    list.value = response.data || []
    total.value = response.data?.length || 0
  } catch (error) {
    listLoading.value = false
    console.error('Failed to load reconciliation list:', error)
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
    Object.assign(reconciliationForm, {
      bankAccountId: undefined,
      statementDate: '',
      statementEndDate: '',
      bankBalance: 0,
      bookBalance: 0,
      remark: '',
      items: []
    })
    dialogVisible.value = true
  } catch (error) {
    console.error('Failed to load bank accounts:', error)
    ElMessage.error(t('cash.reconciliation.loadAccountsFailed'))
  }
}

const handleCreate = async () => {
  if (!reconciliationForm.bankAccountId || !reconciliationForm.statementDate
      || !reconciliationForm.statementEndDate || reconciliationForm.bankBalance < 0
      || reconciliationForm.bookBalance < 0) {
    ElMessage.warning(t('cash.reconciliation.requiredFields'))
    return
  }
  if (reconciliationForm.statementDate > reconciliationForm.statementEndDate) {
    ElMessage.warning(t('cash.reconciliation.invalidDateRange'))
    return
  }
  const invalidItem = reconciliationForm.items.some(item =>
    !item.itemType.trim() || !item.itemDate || item.bankAmount < 0 || item.bookAmount < 0
    || item.itemDate < reconciliationForm.statementDate || item.itemDate > reconciliationForm.statementEndDate
  )
  if (invalidItem) {
    ElMessage.warning(t('cash.reconciliation.invalidItem'))
    return
  }
  const account = accounts.value.find(item => item.id === reconciliationForm.bankAccountId)
  if (!account) {
    ElMessage.warning(t('cash.reconciliation.accountUnavailable'))
    return
  }
  saveLoading.value = true
  try {
    await createBankReconciliationAPI({
      bankAccountId: account.id,
      bankAccountName: account.accountName,
      bankName: account.bankName,
      statementDate: reconciliationForm.statementDate,
      statementEndDate: reconciliationForm.statementEndDate,
      bankBalance: reconciliationForm.bankBalance,
      bookBalance: reconciliationForm.bookBalance,
      remark: reconciliationForm.remark,
      items: reconciliationForm.items
    })
    ElMessage.success(t('cash.reconciliation.createSuccess'))
    dialogVisible.value = false
    await getList()
  } catch (error) {
    console.error('Failed to create reconciliation:', error)
    ElMessage.error(t('cash.reconciliation.createFailed'))
  } finally {
    saveLoading.value = false
  }
}

const handleSubmit = async (row: BankReconciliation) => {
  try {
    await submitBankReconciliationAPI(row.id)
    ElMessage.success('Submitted successfully')
    getList()
  } catch (error) {
    console.error('Failed to submit reconciliation:', error)
  }
}

const handleApprove = async (row: BankReconciliation) => {
  try {
    await approveBankReconciliationAPI(row.id)
    ElMessage.success('Approved successfully')
    getList()
  } catch (error) {
    console.error('Failed to approve reconciliation:', error)
  }
}

const handleDelete = async (row: BankReconciliation) => {
  try {
    await ElMessageBox.confirm('Are you sure to delete this record?', 'Confirm', {
      confirmButtonText: 'Confirm',
      cancelButtonText: 'Cancel',
      type: 'warning'
    })
    await deleteBankReconciliationAPI(row.id)
    ElMessage.success('Deleted successfully')
    getList()
  } catch (error) {
    if (error !== 'cancel') {
      console.error('Failed to delete reconciliation:', error)
    }
  }
}

const handleAddItem = () => {
  reconciliationForm.items.push({ itemType: 'TRANSACTION', itemNo: '', itemDate: '', bankAmount: 0, bookAmount: 0, description: '', remark: '' })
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
    REJECTED: 'Rejected'
  }
  return statusMap[status] || status
}

const getStatusType = (status: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' => {
  const typeMap: Record<string, 'primary' | 'success' | 'warning' | 'info' | 'danger'> = {
    DRAFT: 'info',
    PENDING_APPROVAL: 'warning',
    APPROVED: 'success',
    REJECTED: 'danger'
  }
  return typeMap[status] || 'info'
}

onMounted(() => {
  getList()
})
</script>

<template>
  <div class="reconciliation-container">
    <el-card>
      <template #header>
        <div class="card-header">
          <span>{{ t('cash.reconciliation.title') || 'Bank Reconciliation Management' }}</span>
          <el-button type="primary" @click="handleAdd">
            <el-icon><Plus /></el-icon>
            {{ t('common.add') }}
          </el-button>
        </div>
      </template>
      
      <el-table v-loading="listLoading" :data="list" border style="width: 100%">
        <el-table-column prop="id" label="ID" width="80" />
        <el-table-column prop="reconciliationNo" label="Reconciliation No." width="180" />
        <el-table-column prop="bankAccountName" label="Account Name" min-width="150" />
        <el-table-column prop="bankName" label="Bank" width="150" />
        <el-table-column prop="bankBalance" label="Bank Balance" width="150">
          <template #default="{ row }">
            ¥{{ formatMoney(row.bankBalance) }}
          </template>
        </el-table-column>
        <el-table-column prop="bookBalance" label="Book Balance" width="150">
          <template #default="{ row }">
            ¥{{ formatMoney(row.bookBalance) }}
          </template>
        </el-table-column>
        <el-table-column prop="status" label="Status" width="120">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status)" size="small">
              {{ getStatusLabel(row.status) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column fixed="right" label="Operations" width="180">
          <template #default="{ row }">
            <el-button v-if="row.status === 'DRAFT'" link type="success" size="small" @click="handleSubmit(row as BankReconciliation)">Submit</el-button>
            <el-button v-if="row.status === 'PENDING_APPROVAL'" link type="success" size="small" @click="handleApprove(row as BankReconciliation)">Approve</el-button>
            <el-button v-if="row.status === 'DRAFT'" link type="danger" size="small" @click="handleDelete(row as BankReconciliation)">Delete</el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>
    <el-dialog v-model="dialogVisible" :title="t('cash.reconciliation.createTitle')" width="560px">
      <el-form :model="reconciliationForm" label-width="140px">
        <el-form-item :label="t('cash.reconciliation.accountName')">
          <el-select v-model="reconciliationForm.bankAccountId" filterable>
            <el-option v-for="account in accounts" :key="account.id" :value="account.id" :label="account.accountName + ' (' + account.accountCode + ')'" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('cash.reconciliation.statementDate')">
          <el-date-picker v-model="reconciliationForm.statementDate" type="date" value-format="YYYY-MM-DD" />
        </el-form-item>
        <el-form-item :label="t('cash.reconciliation.statementEndDate')">
          <el-date-picker v-model="reconciliationForm.statementEndDate" type="date" value-format="YYYY-MM-DD" />
        </el-form-item>
        <el-form-item :label="t('cash.reconciliation.bankBalance')">
          <el-input-number v-model="reconciliationForm.bankBalance" :min="0" :precision="2" />
        </el-form-item>
        <el-form-item :label="t('cash.reconciliation.bookBalance')">
          <el-input-number v-model="reconciliationForm.bookBalance" :min="0" :precision="2" />
        </el-form-item>
        <el-form-item :label="t('cash.reconciliation.remark')">
          <el-input v-model="reconciliationForm.remark" type="textarea" />
        </el-form-item>
        <el-divider>{{ t('cash.reconciliation.items') }}</el-divider>
        <el-button type="primary" plain @click="handleAddItem">{{ t('cash.reconciliation.addItem') }}</el-button>
        <el-table :data="reconciliationForm.items" border>
          <el-table-column :label="t('cash.reconciliation.itemType')" min-width="120">
            <template #default="{ row }"><el-input v-model="row.itemType" /></template>
          </el-table-column>
          <el-table-column :label="t('cash.reconciliation.itemNo')" min-width="130">
            <template #default="{ row }"><el-input v-model="row.itemNo" /></template>
          </el-table-column>
          <el-table-column :label="t('cash.reconciliation.itemDate')" width="150">
            <template #default="{ row }"><el-date-picker v-model="row.itemDate" type="date" value-format="YYYY-MM-DD" /></template>
          </el-table-column>
          <el-table-column :label="t('cash.reconciliation.bankAmount')" width="150">
            <template #default="{ row }"><el-input-number v-model="row.bankAmount" :min="0" :precision="2" /></template>
          </el-table-column>
          <el-table-column :label="t('cash.reconciliation.bookAmount')" width="150">
            <template #default="{ row }"><el-input-number v-model="row.bookAmount" :min="0" :precision="2" /></template>
          </el-table-column>
          <el-table-column :label="t('cash.reconciliation.description')" min-width="150">
            <template #default="{ row }"><el-input v-model="row.description" /></template>
          </el-table-column>
          <el-table-column :label="t('common.actions')" width="90">
            <template #default="{ $index }">
              <el-button link type="danger" @click="reconciliationForm.items.splice($index, 1)">{{ t('common.delete') }}</el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-form>
      <template #footer>
        <el-button @click="dialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" :loading="saveLoading" @click="handleCreate">{{ t('common.save') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.reconciliation-container {
  padding: 20px;
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}
</style>