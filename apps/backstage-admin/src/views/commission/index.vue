<script setup lang="ts">
import { ref, onBeforeUnmount } from 'vue'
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

const activeTab = ref('ledger')
const userId = ref(0)
const balance = ref<CommissionAccount | null>(null)
let disposed = false
let balanceRequestId = 0
let ledgerRequestId = 0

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
  const requestedUserId = userId.value
  if (!requestedUserId) {
    balance.value = null
    return
  }
  const requestId = ++balanceRequestId
  try {
    const response = await getCommissionBalanceAPI(requestedUserId)
    if (!disposed && requestId === balanceRequestId && userId.value === requestedUserId) {
      balance.value = response.data
    }
  } catch (error: unknown) {
    if (!disposed && requestId === balanceRequestId && userId.value === requestedUserId) {
      console.error('Failed to load commission balance:', error)
      ElMessage.error(t('commissionMessages.loadBalanceFailed'))
    }
  }
}

const loadLedger = async () => {
  const requestedUserId = ledgerQuery.value.userId
  if (!requestedUserId) {
    ledger.value = []
    return
  }
  const requestId = ++ledgerRequestId
  try {
    const response = await getCommissionLedgerAPI(ledgerQuery.value)
    if (!disposed && requestId === ledgerRequestId && ledgerQuery.value.userId === requestedUserId) {
      ledger.value = response.data || []
    }
  } catch (error: unknown) {
    if (!disposed && requestId === ledgerRequestId && ledgerQuery.value.userId === requestedUserId) {
      console.error('Failed to load commission ledger:', error)
      ElMessage.error(t('commissionMessages.loadLedgerFailed'))
    }
  }
}

const queryByUser = () => {
  if (!Number.isSafeInteger(userId.value) || userId.value <= 0) {
    ElMessage.warning(t('commissionMessages.invalidUserId'))
    return
  }
  ledgerQuery.value.userId = userId.value
  void loadBalance()
  void loadLedger()
}

const handleBind = async () => {
  if (!Number.isSafeInteger(bindUserId.value) || bindUserId.value <= 0 || !Number.isSafeInteger(bindParentUserId.value) || bindParentUserId.value <= 0 || bindUserId.value === bindParentUserId.value) {
    ElMessage.warning(t('commissionMessages.invalidRelation'))
    return
  }
  try {
    await bindCommissionRelationAPI({ userId: bindUserId.value, parentUserId: bindParentUserId.value })
    ElMessage.success(t('message.operationSuccess'))
    bindDialog.value = false
  } catch (error: unknown) {
    console.error('Failed to bind commission relation:', error)
    ElMessage.error(t('commissionMessages.bindFailed'))
  }
}

const handleCalc = async () => {
  if (!Number.isSafeInteger(calcForm.value.orderId) || calcForm.value.orderId <= 0 || !Number.isSafeInteger(calcForm.value.userId) || calcForm.value.userId <= 0 || !Number.isFinite(calcForm.value.payAmount) || calcForm.value.payAmount < 0 || !calcForm.value.availableAt) {
    ElMessage.warning(t('commissionMessages.invalidCalculation'))
    return
  }
  try {
    await calculateCommissionAPI(calcForm.value)
    ElMessage.success(t('message.operationSuccess'))
    calcDialog.value = false
  } catch (error: unknown) {
    console.error('Failed to calculate commission:', error)
    ElMessage.error(t('commissionMessages.calculateFailed'))
  }
}

const handleSettle = async () => {
  if (!executeBefore.value.trim()) {
    ElMessage.warning(t('commissionMessages.executeBeforeRequired'))
    return
  }
  try {
    await settleCommissionAPI({ executeBefore: executeBefore.value })
    ElMessage.success(t('message.operationSuccess'))
    settleDialog.value = false
  } catch (error: unknown) {
    console.error('Failed to settle commissions:', error)
    ElMessage.error(t('commissionMessages.settleFailed'))
  }
}

const handleCancel = async (row: CommissionRecord) => {
  try {
    await ElMessageBox.confirm(t('commissionMessages.cancelConfirm', { orderId: row.orderId }), t('common.confirm'), {
      confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning',
    })
    await cancelCommissionAPI({ orderId: row.orderId })
    ElMessage.success(t('message.operationSuccess'))
    await loadLedger()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to cancel commission:', error)
      ElMessage.error(t('commissionMessages.cancelFailed'))
    }
  }
}

const statusTag = (status?: string): 'success' | 'warning' | 'info' | 'danger' => {
  const map: Record<string, 'success' | 'warning' | 'info' | 'danger'> = {
    PENDING: 'warning', SETTLED: 'success', CANCELLED: 'info',
  }
  return map[status || ''] || 'info'
}

const getStatusLabel = (status: string) => {
  const labels: Record<string, string> = {
    PENDING: t('commissionMessages.statusPending'),
    SETTLED: t('commissionMessages.statusSettled'),
    CANCELLED: t('commissionMessages.statusCancelled'),
  }
  return labels[status] || status
}
onBeforeUnmount(() => {
  disposed = true
  balanceRequestId++
  ledgerRequestId++
})
</script>

<template>
  <div class="commission-container">
    <el-card class="query-card">
      <el-form :inline="true" class="commission-query-form">
        <el-form-item :label="t('commissionMessages.userId')">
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
          <div style="display: flex; flex-wrap: wrap; gap: 8px; justify-content: center;">
            <el-button size="small" @click="bindDialog = true">{{ t('commissionMessages.bind') }}</el-button>
            <el-button size="small" @click="calcDialog = true">{{ t('commissionMessages.calculate') }}</el-button>
            <el-button size="small" @click="settleDialog = true">{{ t('commissionMessages.settle') }}</el-button>
          </div>
          <div class="stat-label">{{ t('commissionMessages.actions') }}</div>
        </el-card>
      </el-col>
    </el-row>

    <el-card class="table-card">
      <el-table :data="ledger" border stripe>
        <el-table-column prop="id" :label="t('common.id')" width="70" />
        <el-table-column prop="orderId" :label="t('commissionMessages.orderId')" width="90" />
        <el-table-column prop="userId" :label="t('commissionMessages.userId')" width="80" />
        <el-table-column prop="parentUserId" :label="t('commissionMessages.parentUser')" width="100" />
        <el-table-column prop="amount" :label="t('commissionMessages.amount')" width="100">
          <template #default="{ row }">¥{{ row.amount?.toFixed(2) }}</template>
        </el-table-column>
        <el-table-column prop="commissionLevel" :label="t('commissionMessages.level')" width="80" />
        <el-table-column prop="type" :label="t('commissionMessages.type')" width="100" />
        <el-table-column prop="status" :label="t('commissionMessages.status')" width="100">
          <template #default="{ row }"><el-tag :type="statusTag(row.status)">{{ getStatusLabel(row.status) }}</el-tag></template>
        </el-table-column>
        <el-table-column prop="createTime" :label="t('common.createdAt')" width="170">
          <template #default="{ row }">{{ row.createTime || '-' }}</template>
        </el-table-column>
        <el-table-column :label="t('common.actions')" width="120" fixed="right">
          <template #default="{ row }">
            <el-button v-if="row.status === 'PENDING'" link type="danger" size="small" @click="handleCancel(row as CommissionRecord)">{{ t('common.cancel') }}</el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>

    <el-dialog v-model="bindDialog" :title="t('commissionMessages.bindRelation')" width="min(400px, calc(100vw - 32px))">
      <el-form label-width="130px">
        <el-form-item :label="t('commissionMessages.userId')"><el-input-number v-model="bindUserId" :min="1" style="width: 100%" /></el-form-item>
        <el-form-item :label="t('commissionMessages.parentUserId')"><el-input-number v-model="bindParentUserId" :min="1" style="width: 100%" /></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="bindDialog = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" @click="handleBind">{{ t('commissionMessages.bind') }}</el-button>
      </template>
    </el-dialog>

    <el-dialog v-model="calcDialog" :title="t('commissionMessages.calculateCommission')" width="min(450px, calc(100vw - 32px))">
      <el-form label-width="130px">
        <el-form-item :label="t('commissionMessages.orderId')"><el-input-number v-model="calcForm.orderId" :min="1" style="width: 100%" /></el-form-item>
        <el-form-item :label="t('commissionMessages.userId')"><el-input-number v-model="calcForm.userId" :min="1" style="width: 100%" /></el-form-item>
        <el-form-item :label="t('commissionMessages.payAmount')"><el-input-number v-model="calcForm.payAmount" :min="0" :precision="2" style="width: 100%" /></el-form-item>
        <el-form-item :label="t('commissionMessages.availableAt')"><el-date-picker v-model="calcForm.availableAt" type="datetime" value-format="YYYY-MM-DD HH:mm:ss" :placeholder="t('commissionMessages.selectDateTime')" style="width: 100%" /></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="calcDialog = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" @click="handleCalc">{{ t('commissionMessages.calculate') }}</el-button>
      </template>
    </el-dialog>

    <el-dialog v-model="settleDialog" :title="t('commissionMessages.settleCommissions')" width="min(400px, calc(100vw - 32px))">
      <el-form label-width="130px">
        <el-form-item :label="t('commissionMessages.executeBefore')">
          <el-date-picker v-model="executeBefore" type="datetime" value-format="YYYY-MM-DD HH:mm:ss" :placeholder="t('commissionMessages.selectDateTime')" style="width: 100%" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="settleDialog = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" @click="handleSettle">{{ t('commissionMessages.settle') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.commission-container { padding: 20px; }
.query-card { margin-bottom: 20px; }
.commission-query-form { display: flex; flex-wrap: wrap; gap: 8px; }
.stat-row { margin-bottom: 20px; }
.stat-value { font-size: 24px; font-weight: bold; color: #303133; text-align: center; }
.stat-label { font-size: 13px; color: #909399; text-align: center; margin-top: 8px; }
.table-card { margin-bottom: 20px; }
</style>
