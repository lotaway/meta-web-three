<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { useI18n } from 'vue-i18n'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Search, Refresh } from '@element-plus/icons-vue'
import {
  getCommissionBalanceAPI,
  getCommissionLedgerAPI,
  bindCommissionRelationAPI,
  calculateCommissionAPI,
  settleCommissionAPI,
  cancelCommissionAPI,
  type CommissionAccount,
  type CommissionRecord,
  type CommissionLedgerQuery,
} from '@/apis/commission'

const { t } = useI18n()

const userId = ref(0)
const balance = ref<CommissionAccount | null>(null)
const balanceLoading = ref(false)
const ledgerLoading = ref(false)
const bindLoading = ref(false)
const calcLoading = ref(false)
const settleLoading = ref(false)

const ledgerQuery = ref<CommissionLedgerQuery>({ userId: 0, page: 1, size: 10 })
const ledger = ref<CommissionRecord[]>([])

const bindDialog = ref(false)
const bindUserId = ref(0)
const bindParentUserId = ref(0)

const settleDialog = ref(false)
const executeBefore = ref('')

const calcDialog = ref(false)
const calcForm = ref({ orderId: 0, userId: 0, payAmount: 0, availableAt: '' })

const loadBalance = async () => {
  if (!Number.isSafeInteger(userId.value) || userId.value <= 0) return
  balanceLoading.value = true
  try {
    const res = await getCommissionBalanceAPI(userId.value)
    balance.value = res.data
  } catch (error: unknown) {
    console.error('Failed to load commission balance:', error)
    ElMessage.error(t('commissionMessages.loadBalanceFailed'))
  } finally {
    balanceLoading.value = false
  }
}

const loadLedger = async () => {
  if (!Number.isSafeInteger(ledgerQuery.value.userId) || ledgerQuery.value.userId <= 0) return
  ledgerLoading.value = true
  try {
    const res = await getCommissionLedgerAPI(ledgerQuery.value)
    ledger.value = res.data || []
  } catch (error: unknown) {
    console.error('Failed to load commission ledger:', error)
    ElMessage.error(t('commissionMessages.loadLedgerFailed'))
  } finally {
    ledgerLoading.value = false
  }
}

const queryByUser = async () => {
  if (!Number.isSafeInteger(userId.value) || userId.value <= 0) {
    ElMessage.warning(t('commissionMessages.invalidUserId'))
    return
  }
  ledgerQuery.value.userId = userId.value
  await Promise.all([loadBalance(), loadLedger()])
}

const handleBind = async () => {
  if (bindLoading.value) return
  if (![bindUserId.value, bindParentUserId.value].every(id => Number.isSafeInteger(id) && id > 0) || bindUserId.value === bindParentUserId.value) {
    ElMessage.warning(t('commissionMessages.invalidRelation'))
    return
  }
  bindLoading.value = true
  try {
    await bindCommissionRelationAPI({ userId: bindUserId.value, parentUserId: bindParentUserId.value })
    ElMessage.success(t('message.operationSuccess'))
    bindDialog.value = false
  } catch (error: unknown) {
    console.error('Failed to bind commission relation:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    bindLoading.value = false
  }
}

const handleCalc = async () => {
  if (calcLoading.value) return
  const { orderId, userId: targetUserId, payAmount, availableAt } = calcForm.value
  if (![orderId, targetUserId].every(id => Number.isSafeInteger(id) && id > 0) || !Number.isFinite(payAmount) || payAmount <= 0 || !Number.isFinite(new Date(availableAt).getTime())) {
    ElMessage.warning(t('commissionMessages.invalidCalculation'))
    return
  }
  calcLoading.value = true
  try {
    await calculateCommissionAPI(calcForm.value)
    ElMessage.success(t('message.operationSuccess'))
    calcDialog.value = false
  } catch (error: unknown) {
    console.error('Failed to calculate commission:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    calcLoading.value = false
  }
}

const handleSettle = async () => {
  if (settleLoading.value || !Number.isFinite(new Date(executeBefore.value).getTime())) {
    ElMessage.warning(t('commissionMessages.invalidSettlementDate'))
    return
  }
  settleLoading.value = true
  try {
    await settleCommissionAPI({ executeBefore: executeBefore.value })
    ElMessage.success(t('message.operationSuccess'))
    settleDialog.value = false
  } catch (error: unknown) {
    console.error('Failed to settle commissions:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    settleLoading.value = false
  }
}

const handleCancel = async (row: CommissionRecord) => {
  if (!Number.isSafeInteger(row.orderId) || row.orderId <= 0) {
    ElMessage.warning(t('commissionMessages.invalidOrderId'))
    return
  }
  try {
    await ElMessageBox.confirm(t('commissionMessages.cancelConfirm', { orderId: row.orderId }), t('common.confirm'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning',
    })
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to confirm commission cancellation:', error)
      ElMessage.error(t('message.operationFailed'))
    }
    return
  }
  try {
    await cancelCommissionAPI({ orderId: row.orderId })
    ElMessage.success(t('message.operationSuccess'))
    await loadLedger()
  } catch (error: unknown) {
    console.error('Failed to cancel commission:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const statusTag = (status?: string): 'success' | 'warning' | 'info' | 'danger' => {
  const map: Record<string, 'success' | 'warning' | 'info' | 'danger'> = {
    PENDING: 'warning', SETTLED: 'success', CANCELLED: 'info',
  }
  return map[status || ''] || 'info'
}
</script>

<template>
  <div class="commission-container">
    <el-card class="query-card">
      <el-form :inline="true">
        <el-form-item  :label="t('commissionMessages.userId')">
          <el-input-number v-model="userId" :min="1" style="width: 160px" />
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="queryByUser">{{ t('commissionMessages.query') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-row :gutter="20" class="stat-row">
      <el-col :xs="24" :sm="12" :md="6">
        <el-card shadow="hover">
          <div class="stat-value">{{ balance?.totalAmount?.toFixed(2) || '-' }}</div>
          <div class="stat-label">{{ t('commissionMessages.totalCommission') }}</div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="6">
        <el-card shadow="hover">
          <div class="stat-value">{{ balance?.availableAmount?.toFixed(2) || '-' }}</div>
          <div class="stat-label">{{ t('commissionMessages.available') }}</div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="6">
        <el-card shadow="hover">
          <div class="stat-value">{{ balance?.frozenAmount?.toFixed(2) || '-' }}</div>
          <div class="stat-label">{{ t('commissionMessages.frozen') }}</div>
        </el-card>
      </el-col>
      <el-col :xs="24" :sm="12" :md="6">
        <el-card shadow="hover">
          <div style="display: flex; gap: 8px; justify-content: center;">
            <el-button size="small" @click="bindDialog = true">{{ t('commissionMessages.bind') }}</el-button>
            <el-button size="small" @click="calcDialog = true">{{ t('commissionMessages.calculate') }}</el-button>
            <el-button size="small" @click="settleDialog = true">{{ t('commissionMessages.settle') }}</el-button>
          </div>
          <div class="stat-label">{{ t('commissionMessages.actions') }}</div>
        </el-card>
      </el-col>
    </el-row>

    <el-card class="table-card">
      <el-table v-loading="ledgerLoading" :data="ledger" border stripe>
        <el-table-column prop="id" label="ID" width="70" />
        <el-table-column prop="orderId"  :label="t('commissionMessages.orderId')" width="90" />
        <el-table-column prop="userId" label="User ID" width="80" />
        <el-table-column prop="parentUserId"  :label="t('commissionMessages.parentUser')" width="100" />
        <el-table-column prop="amount"  :label="t('commissionMessages.amount')" width="100">
          <template #default="{ row }">¥{{ row.amount?.toFixed(2) }}</template>
        </el-table-column>
        <el-table-column prop="commissionLevel"  :label="t('commissionMessages.level')" width="80" />
        <el-table-column prop="type"  :label="t('commissionMessages.type')" width="100" />
        <el-table-column prop="status"  :label="t('commissionMessages.status')" width="100">
          <template #default="{ row }"><el-tag :type="statusTag(row.status)">{{ row.status }}</el-tag></template>
        </el-table-column>
        <el-table-column prop="createTime"  :label="t('commissionMessages.created')" width="170">
          <template #default="{ row }">{{ row.createTime || '-' }}</template>
        </el-table-column>
        <el-table-column  :label="t('commissionMessages.actions')" width="120" fixed="right">
          <template #default="{ row }">
            <el-button v-if="row.status === 'PENDING'" link type="danger" size="small" @click="handleCancel(row as CommissionRecord)">{{ t('common.cancel') }}</el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>

    <el-dialog v-model="bindDialog"  :title="t('commissionMessages.bindRelation')" width="400px">
      <el-form label-width="130px">
        <el-form-item label="User ID"><el-input-number v-model="bindUserId" :min="1" style="width: 100%" /></el-form-item>
        <el-form-item  :label="t('commissionMessages.parentUserId')"><el-input-number v-model="bindParentUserId" :min="1" style="width: 100%" /></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="bindDialog = false">Cancel</el-button>
        <el-button type="primary"  :loading="bindLoading" @click="handleBind">{{ t('commissionMessages.bind') }}</el-button>
      </template>
    </el-dialog>

    <el-dialog v-model="calcDialog"  :title="t('commissionMessages.calculate')" width="450px">
      <el-form label-width="130px">
        <el-form-item label="Order ID"><el-input-number v-model="calcForm.orderId" :min="1" style="width: 100%" /></el-form-item>
        <el-form-item label="User ID"><el-input-number v-model="calcForm.userId" :min="1" style="width: 100%" /></el-form-item>
        <el-form-item  :label="t('commissionMessages.payAmount')"><el-input-number v-model="calcForm.payAmount" :min="0" :precision="2" style="width: 100%" /></el-form-item>
        <el-form-item  :label="t('commissionMessages.availableAt')"><el-input v-model="calcForm.availableAt"  :placeholder="t('commissionMessages.datePlaceholder')" /></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="calcDialog = false">Cancel</el-button>
        <el-button type="primary"  :loading="calcLoading" @click="handleCalc">{{ t('commissionMessages.calculate') }}</el-button>
      </template>
    </el-dialog>

    <el-dialog v-model="settleDialog"  :title="t('commissionMessages.settle')" width="400px">
      <el-form label-width="130px">
        <el-form-item  :label="t('commissionMessages.executeBefore')">
          <el-input v-model="executeBefore" placeholder="YYYY-MM-DD HH:mm" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="settleDialog = false">Cancel</el-button>
        <el-button type="primary"  :loading="settleLoading" @click="handleSettle">{{ t('commissionMessages.settle') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.commission-container { padding: 20px; }
.query-card { margin-bottom: 20px; }
.stat-row { margin-bottom: 20px; }
.stat-value { font-size: 24px; font-weight: bold; color: #303133; text-align: center; }
.stat-label { font-size: 13px; color: #909399; text-align: center; margin-top: 8px; }
.table-card { margin-bottom: 20px; }
</style>
