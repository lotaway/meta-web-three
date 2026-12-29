<script setup lang="ts">
import { ref, onMounted, reactive, computed } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { createBankReconciliationAPI, updateBankReconciliationAPI, getBankReconciliationAPI, listActiveBankAccountsAPI, listBankReconciliationsAPI, deleteBankReconciliationAPI, submitBankReconciliationAPI, approveBankReconciliationAPI } from '@/apis/cash'
import type { BankAccount, BankReconciliation, BankReconciliationPayload } from '@/apis/cash'
import { getLocale, t } from '@/locales'
import { Search, Plus } from '@element-plus/icons-vue'

const listQuery = reactive({ status: '' })
const list = ref<BankReconciliation[]>([])
const listLoading = ref(true)
const accounts = ref<BankAccount[]>([])
const dialogVisible = ref(false)
const editingId = ref<number | null>(null)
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
    const response = await listBankReconciliationsAPI({ status: listQuery.status })
    list.value = response.data || []
  } catch (error) {
    console.error('Failed to load reconciliation list:', error)
    ElMessage.error(t('cash.reconciliation.loadFailed'))
  } finally {
    listLoading.value = false
  }
}

const resetReconciliationForm = () => {
  Object.assign(reconciliationForm, {
    bankAccountId: undefined,
    statementDate: '',
    statementEndDate: '',
    bankBalance: 0,
    bookBalance: 0,
    remark: '',
    items: []
  })
}

const loadActiveBankAccounts = async () => {
  const response = await listActiveBankAccountsAPI()
  accounts.value = response.data || []
}

const handleAdd = async () => {
  editingId.value = null
  try {
    await loadActiveBankAccounts()
    resetReconciliationForm()
    dialogVisible.value = true
  } catch (error: unknown) {
    console.error('Failed to load bank accounts:', error)
    ElMessage.error(t('cash.reconciliation.loadAccountsFailed'))
  }
}

const getReconciliationValidationError = (): string | null => {
  if (!reconciliationForm.bankAccountId || !reconciliationForm.statementDate || !reconciliationForm.statementEndDate || reconciliationForm.bankBalance < 0 || reconciliationForm.bookBalance < 0) return t('cash.reconciliation.requiredFields')
  if (reconciliationForm.statementDate > reconciliationForm.statementEndDate) return t('cash.reconciliation.invalidDateRange')
  const invalidItem = reconciliationForm.items.some(item => !item.itemType.trim() || !item.itemDate || item.bankAmount < 0 || item.bookAmount < 0 || item.itemDate < reconciliationForm.statementDate || item.itemDate > reconciliationForm.statementEndDate)
  if (invalidItem) return t('cash.reconciliation.invalidItem')
  if (!accounts.value.some(item => item.id === reconciliationForm.bankAccountId)) return t('cash.reconciliation.accountUnavailable')
  return null
}

const buildReconciliationPayload = (): BankReconciliationPayload => ({
  bankAccountId: reconciliationForm.bankAccountId!,
  statementDate: reconciliationForm.statementDate,
  statementEndDate: reconciliationForm.statementEndDate,
  bankBalance: reconciliationForm.bankBalance,
  bookBalance: reconciliationForm.bookBalance,
  remark: reconciliationForm.remark,
  items: reconciliationForm.items
})

const persistReconciliation = async (payload: BankReconciliationPayload) => {
  if (editingId.value === null) {
    await createBankReconciliationAPI(payload)
    ElMessage.success(t('cash.reconciliation.createSuccess'))
  } else {
    await updateBankReconciliationAPI(editingId.value, payload)
    ElMessage.success(t('cash.reconciliation.updateSuccess'))
  }
  dialogVisible.value = false
  editingId.value = null
  await getList()
}

const handleSave = async () => {
  const validationError = getReconciliationValidationError()
  if (validationError) return ElMessage.warning(validationError)
  saveLoading.value = true
  try {
    await persistReconciliation(buildReconciliationPayload())
  } catch (error) {
    console.error('Failed to save reconciliation:', error)
    ElMessage.error(editingId.value === null ? t('cash.reconciliation.createFailed') : t('cash.reconciliation.updateFailed'))
  } finally {
    saveLoading.value = false
  }
}

const populateReconciliationForm = (reconciliation: BankReconciliation) => {
  Object.assign(reconciliationForm, {
    bankAccountId: reconciliation.bankAccountId,
    statementDate: reconciliation.statementDate,
    statementEndDate: reconciliation.statementEndDate,
    bankBalance: reconciliation.bankBalance,
    bookBalance: reconciliation.bookBalance,
    remark: reconciliation.remark || '',
    items: (reconciliation.items || []).map(item => ({
      itemType: item.itemType,
      itemNo: item.itemNo || '',
      itemDate: item.itemDate,
      bankAmount: item.bankAmount,
      bookAmount: item.bookAmount,
      description: item.description || '',
      remark: item.remark || ''
    }))
  })
}

const handleEdit = async (row: BankReconciliation) => {
  try {
    const [accountResponse, reconciliationResponse] = await Promise.all([listActiveBankAccountsAPI(), getBankReconciliationAPI(row.id)])
    accounts.value = accountResponse.data || []
    editingId.value = reconciliationResponse.data.id
    populateReconciliationForm(reconciliationResponse.data)
    dialogVisible.value = true
  } catch (error) {
    console.error('Failed to load reconciliation for editing:', error)
    ElMessage.error(t('cash.reconciliation.detailFailed'))
  }
}

const handleSubmit = async (row: BankReconciliation) => {
  try {
    await submitBankReconciliationAPI(row.id)
    ElMessage.success(t('cash.reconciliation.submitSuccess'))
    await getList()
  } catch (error) {
    console.error('Failed to submit reconciliation:', error)
    ElMessage.error(t('cash.reconciliation.submitFailed'))
  }
}

const handleApprove = async (row: BankReconciliation) => {
  try {
    await approveBankReconciliationAPI(row.id)
    ElMessage.success(t('cash.reconciliation.approveSuccess'))
    await getList()
  } catch (error) {
    console.error('Failed to approve reconciliation:', error)
    ElMessage.error(t('cash.reconciliation.approveFailed'))
  }
}

const handleDelete = async (row: BankReconciliation) => {
  try {
    await ElMessageBox.confirm(t('cash.reconciliation.confirmDelete'), t('common.warning'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await deleteBankReconciliationAPI(row.id)
    ElMessage.success(t('cash.reconciliation.deleteSuccess'))
    await getList()
  } catch (error) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to delete reconciliation:', error)
      ElMessage.error(t('cash.reconciliation.deleteFailed'))
    }
  }
}

const handleAddItem = () => {
  reconciliationForm.items.push({ itemType: 'TRANSACTION', itemNo: '', itemDate: '', bankAmount: 0, bookAmount: 0, description: '', remark: '' })
}

const formatMoney = (value: number | undefined | null) => {
  if (value === undefined || value === null) return '0.00'
  return new Intl.NumberFormat(getLocale(), { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(value)
}

const statusOptions = computed(() => [
  { label: t('cash.reconciliation.draft'), value: 'DRAFT' },
  { label: t('cash.reconciliation.pending'), value: 'PENDING_APPROVAL' },
  { label: t('cash.reconciliation.approved'), value: 'APPROVED' },
  { label: t('cash.reconciliation.adjusted'), value: 'ADJUSTED' }
])

const getStatusLabel = (status: string) => {
  const statusMap: Record<string, string> = {
    DRAFT: t('cash.reconciliation.draft'),
    PENDING_APPROVAL: t('cash.reconciliation.pending'),
    APPROVED: t('cash.reconciliation.approved'),
    ADJUSTED: t('cash.reconciliation.adjusted')
  }
  return statusMap[status] || status
}

const getItemStatusLabel = (status: string) => {
  const statusMap: Record<string, string> = {
    MATCHED: t('cash.reconciliation.matched'),
    PENDING: t('cash.reconciliation.itemPending'),
    ADJUSTED: t('cash.reconciliation.itemAdjusted')
  }
  return statusMap[status] || status
}

const getItemStatusType = (status: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' => {
  const statusMap: Record<string, 'primary' | 'success' | 'warning' | 'info' | 'danger'> = {
    MATCHED: 'success',
    PENDING: 'warning',
    ADJUSTED: 'primary'
  }
  return statusMap[status] || 'info'
}

const getStatusType = (status: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' => {
  const typeMap: Record<string, 'primary' | 'success' | 'warning' | 'info' | 'danger'> = {
    DRAFT: 'info',
    PENDING_APPROVAL: 'warning',
    APPROVED: 'success',
    ADJUSTED: 'primary'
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
          <span>{{ t('cash.reconciliation.title') }}</span>
          <el-button type="primary" @click="handleAdd">
            <el-icon><Plus /></el-icon>
            {{ t('common.add') }}
          </el-button>
        </div>
      </template>
      
      <el-form inline class="search-form">
        <el-form-item :label="t('cash.reconciliation.status')">
          <el-select v-model="listQuery.status" clearable>
            <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" @click="getList">
            <el-icon><Search /></el-icon>
            {{ t('common.search') }}
          </el-button>
          <el-button @click="listQuery.status = ''; getList()">{{ t('common.reset') }}</el-button>
        </el-form-item>
      </el-form>
      <el-table v-loading="listLoading" :data="list" border style="width: 100%">
        <el-table-column type="expand">
          <template #default="{ row }">
            <el-table :data="row.items || []" border>
              <el-table-column prop="itemType" :label="t('cash.reconciliation.itemType')" />
              <el-table-column prop="itemNo" :label="t('cash.reconciliation.itemNo')" />
              <el-table-column prop="itemDate" :label="t('cash.reconciliation.itemDate')" />
              <el-table-column prop="bankAmount" :label="t('cash.reconciliation.itemBankAmount')">
                <template #default="{ row: item }">{{ formatMoney(item.bankAmount) }}</template>
              </el-table-column>
              <el-table-column prop="bookAmount" :label="t('cash.reconciliation.itemBookAmount')">
                <template #default="{ row: item }">{{ formatMoney(item.bookAmount) }}</template>
              </el-table-column>
              <el-table-column prop="amount" :label="t('cash.reconciliation.difference')">
                <template #default="{ row: item }">{{ formatMoney(item.amount) }}</template>
              </el-table-column>
              <el-table-column prop="reconciliationStatus" :label="t('cash.reconciliation.itemStatus')">
                <template #default="{ row: item }">
                  <el-tag :type="getItemStatusType(item.reconciliationStatus)" size="small">
                    {{ getItemStatusLabel(item.reconciliationStatus) }}
                  </el-tag>
                </template>
              </el-table-column>
              <el-table-column prop="description" :label="t('cash.reconciliation.description')" />
            </el-table>
            <el-empty v-if="!row.items?.length" :description="t('cash.reconciliation.noItems')" />
          </template>
        </el-table-column>
        <el-table-column prop="id"  :label="t('cash.reconciliation.id')"  width="80" />
        <el-table-column prop="reconciliationNo"  :label="t('cash.reconciliation.reconciliationNo')"  width="180" />
        <el-table-column prop="bankAccountName"  :label="t('cash.reconciliation.accountName')"  min-width="150" />
        <el-table-column prop="bankName"  :label="t('cash.reconciliation.bankName')"  width="150" />
        <el-table-column prop="bankBalance"  :label="t('cash.reconciliation.bankBalance')"  width="150">
          <template #default="{ row }">
            ¥{{ formatMoney(row.bankBalance) }}
          </template>
        </el-table-column>
        <el-table-column prop="bookBalance"  :label="t('cash.reconciliation.bookBalance')"  width="150">
          <template #default="{ row }">
            ¥{{ formatMoney(row.bookBalance) }}
          </template>
        </el-table-column>
        <el-table-column prop="variance" :label="t('cash.reconciliation.variance')" width="140">
          <template #default="{ row }">{{ formatMoney(row.variance) }}</template>
        </el-table-column>
        <el-table-column prop="status"  :label="t('cash.reconciliation.status')"  width="120">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status)" size="small">
              {{ getStatusLabel(row.status) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column fixed="right"  :label="t('cash.reconciliation.operations')"  width="180">
          <template #default="{ row }">
            <el-button v-if="row.status === 'DRAFT'" link type="primary" size="small" @click="handleEdit(row as BankReconciliation)">{{ t('cash.reconciliation.edit') }}</el-button>
            <el-button v-if="row.status === 'DRAFT'" link type="success" size="small" @click="handleSubmit(row as BankReconciliation)">{{ t('cash.reconciliation.submit') }}</el-button>
            <el-button v-if="row.status === 'PENDING_APPROVAL'" link type="success" size="small" @click="handleApprove(row as BankReconciliation)">{{ t('cash.reconciliation.approve') }}</el-button>
            <el-button v-if="row.status === 'DRAFT'" link type="danger" size="small" @click="handleDelete(row as BankReconciliation)">{{ t('common.delete') }}</el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>
    <el-dialog v-model="dialogVisible"  :title="editingId === null ? t('cash.reconciliation.createTitle') : t('cash.reconciliation.editTitle')" width="560px">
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
        <el-button type="primary" :loading="saveLoading" @click="handleSave">{{ t('common.save') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.search-form {
  margin-bottom: 20px;
}

.reconciliation-container {
  padding: 20px;
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}
</style>