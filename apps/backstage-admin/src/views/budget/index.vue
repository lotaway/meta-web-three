<script setup lang="ts">
import { computed, ref, onMounted, onBeforeUnmount, reactive } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import {
  listBudgetsAPI,
  deleteBudgetAPI,
  submitBudgetAPI,
  approveBudgetAPI,
  rejectBudgetAPI,
  closeBudgetAPI
} from '@/apis/budget'
import { Search, Plus, Edit, Delete, Check, Close, Lock } from '@element-plus/icons-vue'
import type { Budget } from '@/apis/budget'
import { MESSAGE_DURATION_SHORT, DEFAULT_PAGE_SIZE, PAGE_SIZE_OPTIONS } from '@/constants'
import { t } from '@/locales'
import { useUserStore } from '@/stores/user'

const router = useRouter()
const userStore = useUserStore()

const listQuery = reactive({
  pageNum: 1,
  pageSize: DEFAULT_PAGE_SIZE,
  departmentId: undefined as number | undefined,
  status: '',
  period: ''
})
const list = ref<Budget[]>([])
const total = ref(0)
const listLoading = ref(true)
let disposed = false
let listRequestId = 0
onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
})

const currentYear = new Date().getFullYear()
const statusOptions = computed(() => [
  { label: t('budgetMessages.statusDraft'), value: 'DRAFT' },
  { label: t('budgetMessages.statusPendingApproval'), value: 'PENDING_APPROVAL' },
  { label: t('budgetMessages.statusApproved'), value: 'APPROVED' },
  { label: t('budgetMessages.statusRejected'), value: 'REJECTED' },
  { label: t('budgetMessages.statusClosed'), value: 'CLOSED' }
])

const periodOptions = computed(() => {
  const years = [currentYear - 1, currentYear, currentYear + 1]
  return [
    ...years.map(year => ({
      label: t('budgetMessages.fiscalYear', { year }),
      value: `FY${year}`
    })),
    ...years.flatMap(year => [1, 2, 3, 4].map(quarter => ({
      label: t('budgetMessages.quarter', { year, quarter }),
      value: `Q${quarter}_${year}`
    })))
  ]
})

const typeOptions = computed(() => [
  { label: t('budgetMessages.typeAnnual'), value: 'ANNUAL' },
  { label: t('budgetMessages.typeQuarterly'), value: 'QUARTERLY' },
  { label: t('budgetMessages.typeMonthly'), value: 'MONTHLY' },
  { label: t('budgetMessages.typeProject'), value: 'PROJECT' }
])

const getList = async () => {
  if (disposed) return
  const requestId = ++listRequestId
  listLoading.value = true
  try {
    const params: { departmentId?: number; status?: string; period?: string } = {}
    if (listQuery.departmentId) params.departmentId = listQuery.departmentId
    else if (listQuery.status) params.status = listQuery.status
    else if (listQuery.period) params.period = listQuery.period
    const response = await listBudgetsAPI(params)
    if (disposed || requestId !== listRequestId) return
    let budgets = response.data || []
    if (listQuery.departmentId && listQuery.status) {
      budgets = budgets.filter(budget => budget.status === listQuery.status)
    }
    if (listQuery.departmentId && listQuery.period || listQuery.status && listQuery.period) {
      budgets = budgets.filter(budget => budget.period === listQuery.period)
    }
    total.value = budgets.length
    const start = (listQuery.pageNum - 1) * listQuery.pageSize
    list.value = budgets.slice(start, start + listQuery.pageSize)
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load budget list:', error)
    ElMessage.error(t('messages.operationFailed'))
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}

const handleSearch = () => {
  listQuery.pageNum = 1
  void getList()
}

const handleReset = () => {
  listQuery.departmentId = undefined
  listQuery.status = ''
  listQuery.period = ''
  listQuery.pageNum = 1
  getList()
}

const handleAdd = () => {
  router.push('/budget/create')
}

const handleEdit = (row: Budget) => {
  router.push(`/budget/edit/${row.id}`)
}

const handleView = (row: Budget) => {
  router.push(`/budget/detail/${row.id}`)
}

const isValidBudgetId = (id: number | undefined): id is number =>
  typeof id === 'number' && Number.isSafeInteger(id) && id > 0

const handleDelete = async (row: Budget) => {
  if (!isValidBudgetId(row.id)) {
    ElMessage.warning(t('messages.operationFailed'))
    return
  }
  try {
    await ElMessageBox.confirm(t('dialogs.deleteConfirm'), t('dialogs.warning'), { type: 'warning' })
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to confirm budget deletion:', error)
      ElMessage.error(t('messages.deleteFailed'))
    }
    return
  }
  try {
    await deleteBudgetAPI(row.id)
    ElMessage.success(t('messages.deleteSuccess'))
    await getList()
  } catch (error: unknown) {
    console.error('Failed to delete budget:', error)
    ElMessage.error(t('messages.deleteFailed'))
  }
}

const handleSubmit = async (row: Budget) => {
  if (!isValidBudgetId(row.id)) {
    ElMessage.warning(t('messages.operationFailed'))
    return
  }
  try {
    await submitBudgetAPI(row.id)
    ElMessage.success(t('messages.operationSuccess'))
    await getList()
  } catch (error: unknown) {
    ElMessage.error(error instanceof Error ? error.message : t('messages.operationFailed'))
  }
}

const handleApprove = async (row: Budget) => {
  if (!isValidBudgetId(row.id)) {
    ElMessage.warning(t('messages.operationFailed'))
    return
  }
  try {
    const approverId = userStore.userInfo.id
    if (!approverId || !Number.isSafeInteger(approverId) || approverId <= 0) {
      ElMessage.warning(t('messages.operationFailed'))
      return
    }
    await approveBudgetAPI(row.id, approverId, userStore.userInfo.username)
    ElMessage.success(t('messages.operationSuccess'))
    await getList()
  } catch (error: unknown) {
    ElMessage.error(error instanceof Error ? error.message : t('messages.operationFailed'))
  }
}

const handleReject = async (row: Budget) => {
  if (!isValidBudgetId(row.id)) {
    ElMessage.warning(t('messages.operationFailed'))
    return
  }
  try {
    await rejectBudgetAPI(row.id)
    ElMessage.success(t('messages.operationSuccess'))
    await getList()
  } catch (error: unknown) {
    ElMessage.error(error instanceof Error ? error.message : t('messages.operationFailed'))
  }
}

const handleClose = async (row: Budget) => {
  if (!isValidBudgetId(row.id)) {
    ElMessage.warning(t('messages.operationFailed'))
    return
  }
  try {
    await closeBudgetAPI(row.id)
    ElMessage.success(t('messages.operationSuccess'))
    getList()
  } catch (error: unknown) {
    ElMessage.error(error instanceof Error ? error.message : t('messages.operationFailed'))
  }
}

const getStatusType = (status: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' | undefined => {
  const map: Record<string, 'primary' | 'success' | 'warning' | 'info' | 'danger'> = {
    DRAFT: 'info',
    PENDING_APPROVAL: 'warning',
    APPROVED: 'success',
    REJECTED: 'danger',
    CLOSED: 'info'
  }
  return map[status] || 'info'
}

const formatAmount = (amount: number | undefined, currency = 'CNY') => {
  if (amount === undefined || amount === null) return '-'
  return new Intl.NumberFormat(undefined, { style: 'currency', currency: currency || 'CNY' }).format(amount)
}

const formatDate = (date: string | null | undefined) => {
  if (!date) return '-'
  return new Date(date).toLocaleDateString()
}

const handleSizeChange = (val: number) => {
  listQuery.pageNum = 1
  listQuery.pageSize = val
  void getList()
}

const handleCurrentChange = (val: number) => {
  listQuery.pageNum = val
  void getList()
}

onMounted(() => {
  void getList()
})
</script>

<template>
  <div class="budget-container">
    <el-card class="search-card">
      <el-form :inline="true" :model="listQuery" class="search-form">
        <el-form-item :label="t('fields.status')">
          <el-select v-model="listQuery.status" :placeholder="t('placeholders.select')" clearable>
            <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('fields.period')">
          <el-select v-model="listQuery.period" :placeholder="t('placeholders.select')" clearable>
            <el-option v-for="item in periodOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item>
          <el-button type="primary" :icon="Search" @click="handleSearch">{{ t('buttons.search') }}</el-button>
          <el-button @click="handleReset">{{ t('buttons.reset') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>

    <el-card class="table-card">
      <div class="table-header">
        <el-button type="primary" :icon="Plus" @click="handleAdd">{{ t('buttons.create') }}</el-button>
      </div>

      <el-table v-loading="listLoading" :data="list" border stripe>
        <el-table-column prop="budgetCode" :label="t('fields.budgetCode')" width="150" />
        <el-table-column prop="budgetName" :label="t('fields.budgetName')" min-width="150" />
        <el-table-column prop="type" :label="t('fields.type')" width="100">
          <template #default="{ row }">
            {{ typeOptions.find(t => t.value === row.type)?.label || row.type }}
          </template>
        </el-table-column>
        <el-table-column prop="period" :label="t('fields.period')" width="100" />
        <el-table-column prop="departmentName" :label="t('fields.department')" width="120" />
        <el-table-column prop="totalAmount" :label="t('fields.totalAmount')" width="140">
          <template #default="{ row }">
            {{ formatAmount(row.totalAmount, row.currency) }}
          </template>
        </el-table-column>
        <el-table-column prop="usedAmount" :label="t('fields.usedAmount')" width="140">
          <template #default="{ row }">
            {{ formatAmount(row.usedAmount, row.currency) }}
          </template>
        </el-table-column>
        <el-table-column prop="status" :label="t('fields.status')" width="120">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status)">
              {{ statusOptions.find(s => s.value === row.status)?.label || row.status }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="createdAt" :label="t('fields.createdAt')" width="120">
          <template #default="{ row }">
            {{ formatDate(row.createdAt) }}
          </template>
        </el-table-column>
        <el-table-column :label="t('fields.actions')" width="240" fixed="right">
          <template #default="{ row }">
            <el-button link type="primary" size="small" @click="handleView(row as Budget)">{{ t('buttons.view') }}</el-button>
            <el-button v-if="row.status === 'DRAFT'" link type="primary" size="small" @click="handleEdit(row as Budget)">{{ t('buttons.edit') }}</el-button>
            <el-button v-if="row.status === 'DRAFT'" link type="success" size="small" @click="handleSubmit(row as Budget)">{{ t('buttons.submit') }}</el-button>
            <el-button v-if="row.status === 'PENDING_APPROVAL'" link type="success" size="small" @click="handleApprove(row as Budget)">{{ t('buttons.approve') }}</el-button>
            <el-button v-if="row.status === 'PENDING_APPROVAL'" link type="danger" size="small" @click="handleReject(row as Budget)">{{ t('buttons.reject') }}</el-button>
            <el-button v-if="row.status === 'APPROVED'" link type="info" size="small" @click="handleClose(row as Budget)">{{ t('buttons.close') }}</el-button>
            <el-button v-if="row.status === 'DRAFT' || row.status === 'REJECTED'" link type="danger" size="small" @click="handleDelete(row as Budget)">{{ t('buttons.delete') }}</el-button>
          </template>
        </el-table-column>
      </el-table>

      <el-pagination
        v-model:current-page="listQuery.pageNum"
        v-model:page-size="listQuery.pageSize"
        :page-sizes="PAGE_SIZE_OPTIONS"
        :total="total"
        layout="total, sizes, prev, pager, next, jumper"
        class="pagination"
        @size-change="handleSizeChange"
        @current-change="handleCurrentChange"
      />
    </el-card>
  </div>
</template>

<style scoped>
.budget-container {
  padding: 20px;
}

.search-card {
  margin-bottom: 20px;
}

.search-form {
  margin-bottom: 0;
}

.table-card {
  min-height: 500px;
}

.table-header {
  margin-bottom: 16px;
}

.pagination {
  margin-top: 20px;
  justify-content: flex-end;
}
</style>