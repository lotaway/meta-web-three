<script setup lang="ts">
import { ref, onMounted, reactive } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { createBankAccountAPI, updateBankAccountAPI, getBankAccountAPI, listBankAccountsAPI, deleteBankAccountAPI, freezeBankAccountAPI, unfreezeBankAccountAPI, closeBankAccountAPI } from '@/apis/cash'
import type { BankAccount } from '@/apis/cash'
import { getLocale, t } from '@/locales'
import type { FormInstance, FormRules } from 'element-plus'
import { Plus } from '@element-plus/icons-vue'

const list = ref<BankAccount[]>([])
const listLoading = ref(true)
const dialogVisible = ref(false)
const editingId = ref<number | null>(null)
const detailVisible = ref(false)
const detailLoading = ref(false)
const selectedAccount = ref<BankAccount | null>(null)
const saveLoading = ref(false)
const accountFormRef = ref<FormInstance>()
const accountForm = reactive({
  accountCode: '',
  accountName: '',
  bankName: '',
  accountNumber: '',
  accountType: '',
  currency: 'CNY',
  remark: ''
})
const accountEditRules = reactive<FormRules>({
  accountName: [{ required: true, message: t('cash.account.accountNameRequired'), trigger: 'blur' }]
})
const accountRules = reactive<FormRules>({
  accountCode: [{ required: true, message: t('cash.account.accountCodeRequired'), trigger: 'blur' }],
  accountName: [{ required: true, message: t('cash.account.accountNameRequired'), trigger: 'blur' }],
  bankName: [{ required: true, message: t('cash.account.bankNameRequired'), trigger: 'blur' }],
  accountNumber: [{ required: true, message: t('cash.account.accountNumberRequired'), trigger: 'blur' }],
  accountType: [{ required: true, message: t('cash.account.accountTypeRequired'), trigger: 'blur' }]
})

const getList = async () => {
  listLoading.value = true
  try {
    const response = await listBankAccountsAPI()
    list.value = response.data || []
  } catch (error) {
    console.error('Failed to load bank account list:', error)
    ElMessage.error(t('cash.account.loadFailed'))
  } finally {
    listLoading.value = false
  }
}

const handleAdd = () => {
  editingId.value = null
  Object.assign(accountForm, {
    accountCode: '',
    accountName: '',
    bankName: '',
    accountNumber: '',
    accountType: '',
    currency: 'CNY',
    remark: ''
  })
  dialogVisible.value = true
}

const handleEdit = (row: BankAccount) => {
  editingId.value = row.id
  Object.assign(accountForm, {
    accountCode: row.accountCode,
    accountName: row.accountName,
    bankName: row.bankName,
    accountNumber: row.accountNumber,
    accountType: row.accountType,
    currency: row.currency,
    remark: row.remark || ''
  })
  dialogVisible.value = true
}

const saveBankAccount = async (currentEditingId: number | null) => {
  if (currentEditingId === null) {
    await createBankAccountAPI({ ...accountForm })
    ElMessage.success(t('cash.account.createSuccess'))
    return
  }
  await updateBankAccountAPI(currentEditingId, { accountName: accountForm.accountName, remark: accountForm.remark })
  ElMessage.success(t('cash.account.updateSuccess'))
}

const handleSave = async () => {
  if (!await accountFormRef.value?.validate().catch(() => false)) return
  const currentEditingId = editingId.value
  saveLoading.value = true
  try {
    await saveBankAccount(currentEditingId)
    dialogVisible.value = false
    editingId.value = null
    await getList()
  } catch (error: unknown) {
    console.error('Failed to save bank account:', error)
    ElMessage.error(currentEditingId === null ? t('cash.account.createFailed') : t('cash.account.updateFailed'))
  } finally {
    saveLoading.value = false
  }
}

const handleView = async (row: BankAccount) => {
  detailLoading.value = true
  try {
    const response = await getBankAccountAPI(row.id)
    selectedAccount.value = response.data
    detailVisible.value = true
  } catch (error) {
    console.error('Failed to load bank account details:', error)
    ElMessage.error(t('cash.account.detailFailed'))
  } finally {
    detailLoading.value = false
  }
}

const handleFreeze = async (row: BankAccount) => {
  try {
    await freezeBankAccountAPI(row.id)
    ElMessage.success(t('cash.account.freezeSuccess'))
    getList()
  } catch (error) {
    console.error('Failed to freeze account:', error)
    ElMessage.error(t('cash.account.freezeFailed'))
  }
}

const handleUnfreeze = async (row: BankAccount) => {
  try {
    await unfreezeBankAccountAPI(row.id)
    ElMessage.success(t('cash.account.unfreezeSuccess'))
    getList()
  } catch (error) {
    console.error('Failed to unfreeze account:', error)
    ElMessage.error(t('cash.account.unfreezeFailed'))
  }
}

const handleClose = async (row: BankAccount) => {
  try {
    await closeBankAccountAPI(row.id)
    ElMessage.success(t('cash.account.closeSuccess'))
    getList()
  } catch (error) {
    console.error('Failed to close account:', error)
    ElMessage.error(t('cash.account.closeFailed'))
  }
}

const handleDelete = async (row: BankAccount) => {
  try {
    await ElMessageBox.confirm(t('cash.account.confirmDelete'), t('common.warning'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await deleteBankAccountAPI(row.id)
    ElMessage.success(t('cash.account.deleteSuccess'))
    getList()
  } catch (error) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to delete account:', error)
    ElMessage.error(t('cash.account.deleteFailed'))
  }
}

const formatMoney = (value: number | undefined | null) => {
  if (value === undefined || value === null) return '0.00'
  return new Intl.NumberFormat(getLocale(), { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(value)
}

const getStatusLabel = (status: string) => {
  const statusMap: Record<string, string> = {
    ACTIVE: t('cash.account.active'),
    FROZEN: t('cash.account.frozen'),
    CLOSED: t('cash.account.closed')
  }
  return statusMap[status] || status
}

const getStatusType = (status: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' => {
  const typeMap: Record<string, 'primary' | 'success' | 'warning' | 'info' | 'danger'> = {
    ACTIVE: 'success',
    FROZEN: 'warning',
    CLOSED: 'info'
  }
  return typeMap[status] || 'info'
}

onMounted(() => {
  getList()
})
</script>

<template>
  <div class="bank-account-container">
    <el-card>
      <template #header>
        <div class="card-header">
          <span>{{ t('cash.account.title') }}</span>
          <el-button type="primary" @click="handleAdd">
            <el-icon><Plus /></el-icon>
            {{ t('common.add') }}
          </el-button>
        </div>
      </template>
      
      <el-table v-loading="listLoading" :data="list" border style="width: 100%">
        <el-table-column prop="id" :label="t('cash.account.id')" width="80" />
        <el-table-column prop="accountCode" :label="t('cash.account.accountCode')" width="150" />
        <el-table-column prop="accountName" :label="t('cash.account.accountName')" min-width="150" />
        <el-table-column prop="bankName" :label="t('cash.account.bankName')" width="150" />
        <el-table-column prop="accountNumber" :label="t('cash.account.accountNumber')" width="180" />
        <el-table-column prop="balance" :label="t('cash.account.balance')" width="150">
          <template #default="{ row }">
            ¥{{ formatMoney(row.balance) }}
          </template>
        </el-table-column>
        <el-table-column prop="status" :label="t('cash.account.status')" width="100">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status)" size="small">
              {{ getStatusLabel(row.status) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column fixed="right" :label="t('cash.account.operations')" width="260">
          <template #default="{ row }">
            <el-button link type="primary" size="small" :loading="detailLoading" @click="handleView(row as BankAccount)">{{ t('cash.account.view') }}</el-button>
            <el-button v-if="row.status !== 'CLOSED'" link type="primary" size="small" @click="handleEdit(row as BankAccount)">{{ t('cash.account.edit') }}</el-button>
            <el-button v-if="row.status === 'ACTIVE'" link type="warning" size="small" @click="handleFreeze(row as BankAccount)">{{ t('cash.account.freeze') }}</el-button>
            <el-button v-if="row.status === 'FROZEN'" link type="success" size="small" @click="handleUnfreeze(row as BankAccount)">{{ t('cash.account.unfreeze') }}</el-button>
            <el-button v-if="row.status !== 'CLOSED'" link type="info" size="small" @click="handleClose(row as BankAccount)">{{ t('cash.account.close') }}</el-button>
            <el-button v-if="row.status === 'CLOSED'" link type="danger" size="small" @click="handleDelete(row as BankAccount)">{{ t('common.delete') }}</el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>
    <el-dialog v-model="detailVisible" :title="t('cash.account.detailTitle')" width="760px">
      <el-descriptions v-if="selectedAccount" :column="2" border>
        <el-descriptions-item :label="t('cash.account.accountCode')">{{ selectedAccount.accountCode }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.account.accountName')">{{ selectedAccount.accountName }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.account.bankName')">{{ selectedAccount.bankName }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.account.accountNumber')">{{ selectedAccount.accountNumber }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.account.accountType')">{{ selectedAccount.accountType }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.account.currency')">{{ selectedAccount.currency }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.account.balance')">{{ selectedAccount.currency }} {{ formatMoney(selectedAccount.balance) }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.account.frozenAmount')">{{ selectedAccount.currency }} {{ formatMoney(selectedAccount.frozenAmount) }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.account.status')">
          <el-tag :type="getStatusType(selectedAccount.status)">{{ getStatusLabel(selectedAccount.status) }}</el-tag>
        </el-descriptions-item>
        <el-descriptions-item :label="t('cash.account.creatorName')">{{ selectedAccount.creatorName || '-' }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.account.createdAt')">{{ selectedAccount.createdAt }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.account.remark')" :span="2">{{ selectedAccount.remark || '-' }}</el-descriptions-item>
      </el-descriptions>
      <template #footer>
        <el-button @click="detailVisible = false">{{ t('common.cancel') }}</el-button>
      </template>
    </el-dialog>
    <el-dialog v-model="dialogVisible"  :title="editingId === null ? t('cash.account.createTitle') : t('cash.account.editTitle')" width="560px">
      <el-form ref="accountFormRef" :model="accountForm"  :rules="editingId === null ? accountRules : accountEditRules" label-width="120px">
        <el-form-item :label="t('cash.account.accountCode')" prop="accountCode">
          <el-input v-model="accountForm.accountCode" :disabled="editingId !== null" />
        </el-form-item>
        <el-form-item :label="t('cash.account.accountName')" prop="accountName">
          <el-input v-model="accountForm.accountName" />
        </el-form-item>
        <el-form-item :label="t('cash.account.bankName')" prop="bankName">
          <el-input v-model="accountForm.bankName" :disabled="editingId !== null" />
        </el-form-item>
        <el-form-item :label="t('cash.account.accountNumber')" prop="accountNumber">
          <el-input v-model="accountForm.accountNumber" :disabled="editingId !== null" />
        </el-form-item>
        <el-form-item :label="t('cash.account.accountType')" prop="accountType">
          <el-input v-model="accountForm.accountType" :disabled="editingId !== null" />
        </el-form-item>
        <el-form-item :label="t('cash.account.currency')" prop="currency">
          <el-input v-model="accountForm.currency" :disabled="editingId !== null" />
        </el-form-item>
        <el-form-item :label="t('cash.account.remark')" prop="remark">
          <el-input v-model="accountForm.remark" type="textarea" />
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
.bank-account-container {
  padding: 20px;
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}
</style>