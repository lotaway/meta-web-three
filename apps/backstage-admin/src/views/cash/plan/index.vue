<script setup lang="ts">
import { ref, onMounted, reactive, computed } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { createCashPlanAPI, updateCashPlanAPI, listCashPlansAPI, deleteCashPlanAPI, submitCashPlanAPI, approveCashPlanAPI, rejectCashPlanAPI } from '@/apis/cash'
import type { CashPlan } from '@/apis/cash'
import { DEFAULT_PAGE_SIZE } from '@/constants'
import { t } from '@/locales'
import { Search, Plus, Edit, Delete, Check, Close } from '@element-plus/icons-vue'

const listQuery = reactive({
  pageNum: 1,
  pageSize: DEFAULT_PAGE_SIZE,
  status: ''
})
const list = ref<CashPlan[]>([])
const total = ref(0)
const listLoading = ref(true)
const dialogVisible = ref(false)
const detailVisible = ref(false)
const saveLoading = ref(false)
const editingId = ref<number | null>(null)
const selectedPlan = ref<CashPlan | null>(null)
const planForm = reactive({
  planCode: '',
  planName: '',
  type: 'ANNUAL',
  period: 'FY2026',
  startDate: '',
  endDate: '',
  departmentId: undefined as number | undefined,
  departmentName: '',
  remark: '',
  lines: [] as Array<{
    categoryCode: string
    categoryName: string
    flowDirection: string
    plannedAmount: number
    plannedDate: string
    remark: string
  }>
})

const statusOptions = computed(() => [
  { label: t('cash.plan.draft'), value: 'DRAFT' },
  { label: t('cash.plan.pending'), value: 'PENDING_APPROVAL' },
  { label: t('cash.plan.approved'), value: 'APPROVED' },
  { label: t('cash.plan.rejected'), value: 'REJECTED' },
  { label: t('cash.plan.closed'), value: 'CLOSED' }
])

const periodOptions = [
  'FY2025', 'FY2026', 'FY2027',
  'Q1_2025', 'Q2_2025', 'Q3_2025', 'Q4_2025', 'Q1_2026', 'Q2_2026'
]

const typeOptions = computed(() => [
  { label: t('cash.plan.annual'), value: 'ANNUAL' },
  { label: t('cash.plan.quarterly'), value: 'QUARTERLY' },
  { label: t('cash.plan.monthly'), value: 'MONTHLY' },
  { label: t('cash.plan.weekly'), value: 'WEEKLY' }
])

const getList = async () => {
  listLoading.value = true
  try {
    const params: Record<string, any> = {}
    if (listQuery.status) params.status = listQuery.status
    
    const response = await listCashPlansAPI(params)
    list.value = response.data || []
    total.value = response.data?.length || 0
  } catch (error) {
    console.error('Failed to load cash plan list:', error)
    ElMessage.error(t('cash.plan.loadFailed'))
  } finally {
    listLoading.value = false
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

const handleAdd = () => {
  editingId.value = null
  Object.assign(planForm, {
    planCode: '',
    planName: '',
    type: 'ANNUAL',
    period: 'FY2026',
    startDate: '',
    endDate: '',
    departmentId: undefined,
    departmentName: '',
    remark: '',
    lines: []
  })
  dialogVisible.value = true
}

const handleAddLine = () => {
  planForm.lines.push({
    categoryCode: '',
    categoryName: '',
    flowDirection: 'INFLOW',
    plannedAmount: 0,
    plannedDate: '',
    remark: ''
  })
}

const handleCreate = async () => {
  if (!planForm.planCode.trim() || !planForm.planName.trim() || !planForm.type
      || !planForm.period || !planForm.startDate || !planForm.endDate
      || planForm.startDate > planForm.endDate) {
    ElMessage.warning(t('cash.plan.requiredFields'))
    return
  }
  if (editingId.value === null && planForm.lines.length === 0) {
    ElMessage.warning(t('cash.plan.linesRequired'))
    return
  }
  const invalidLine = planForm.lines.some(line =>
    !line.categoryCode.trim() || !line.categoryName.trim()
    || !line.plannedDate || line.plannedAmount < 0
    || line.plannedDate < planForm.startDate || line.plannedDate > planForm.endDate
  )
  if (invalidLine) {
    ElMessage.warning(t('cash.plan.invalidLine'))
    return
  }
  saveLoading.value = true
  try {
    const payload = {
      planCode: planForm.planCode,
      planName: planForm.planName,
      type: planForm.type,
      period: planForm.period,
      startDate: planForm.startDate,
      endDate: planForm.endDate,
      departmentId: planForm.departmentId,
      departmentName: planForm.departmentName,
      remark: planForm.remark,
      lines: planForm.lines
    }
    if (editingId.value === null) {
      await createCashPlanAPI(payload)
      ElMessage.success(t('cash.plan.createSuccess'))
    } else {
      await updateCashPlanAPI(editingId.value, {
        planName: planForm.planName,
        startDate: planForm.startDate,
        endDate: planForm.endDate,
        remark: planForm.remark
      })
      ElMessage.success(t('cash.plan.updateSuccess'))
    }
    dialogVisible.value = false
    await getList()
  } catch (error) {
    console.error('Failed to save cash plan:', error)
    ElMessage.error(editingId.value === null ? t('cash.plan.createFailed') : t('cash.plan.updateFailed'))
  } finally {
    saveLoading.value = false
  }
}

const handleEdit = (row: CashPlan) => {
  if (row.status !== 'DRAFT') return
  editingId.value = row.id
  Object.assign(planForm, {
    planCode: row.planCode,
    planName: row.planName,
    type: row.type,
    period: row.period,
    startDate: row.startDate,
    endDate: row.endDate,
    departmentId: row.departmentId,
    departmentName: row.departmentName,
    remark: row.remark || '',
    lines: []
  })
  dialogVisible.value = true
}

const handleView = (row: CashPlan) => {
  selectedPlan.value = row
  detailVisible.value = true
}

const handleDelete = async (row: CashPlan) => {
  try {
    await ElMessageBox.confirm(t('cash.plan.confirmDelete'), t('common.warning'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await deleteCashPlanAPI(row.id)
    ElMessage.success(t('cash.plan.deleteSuccess'))
    getList()
  } catch (error) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to delete cash plan:', error)
      ElMessage.error(t('cash.plan.deleteFailed'))
    }
  }
}

const handleSubmit = async (row: CashPlan) => {
  try {
    await submitCashPlanAPI(row.id)
    ElMessage.success(t('cash.plan.submitSuccess'))
    getList()
  } catch (error) {
    console.error('Failed to submit cash plan:', error)
    ElMessage.error(t('cash.plan.submitFailed'))
  }
}

const handleApprove = async (row: CashPlan) => {
  try {
    await approveCashPlanAPI(row.id)
    ElMessage.success(t('cash.plan.approveSuccess'))
    getList()
  } catch (error) {
    console.error('Failed to approve cash plan:', error)
    ElMessage.error(t('cash.plan.approveFailed'))
  }
}

const handleReject = async (row: CashPlan) => {
  try {
    await rejectCashPlanAPI(row.id)
    ElMessage.success(t('cash.plan.rejectSuccess'))
    getList()
  } catch (error) {
    console.error('Failed to reject cash plan:', error)
    ElMessage.error(t('cash.plan.rejectFailed'))
  }
}

const formatMoney = (value: number | undefined | null) => {
  if (value === undefined || value === null) return '0.00'
  return new Intl.NumberFormat('zh-CN', { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(value)
}

const getStatusLabel = (status: string) => {
  const statusMap: Record<string, string> = {
    DRAFT: t('cash.plan.draft'),
    PENDING_APPROVAL: t('cash.plan.pending'),
    APPROVED: t('cash.plan.approved'),
    REJECTED: t('cash.plan.rejected'),
    CLOSED: t('cash.plan.closed')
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
  <div class="cash-plan-container">
    <el-card>
      <template #header>
        <div class="card-header">
          <span>{{ t('cash.plan.title') || 'Cash Plan Management' }}</span>
          <el-button type="primary" @click="handleAdd">
            <el-icon><Plus /></el-icon>
            {{ t('common.add') }}
          </el-button>
        </div>
      </template>
      
      <el-form :inline="true" :model="listQuery" class="search-form">
        <el-form-item label="Status">
          <el-select v-model="listQuery.status" placeholder="Select status" clearable>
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
        <el-table-column prop="id" label="ID" width="80" />
        <el-table-column prop="planCode" label="Plan Code" width="150" />
        <el-table-column prop="planName" label="Plan Name" min-width="150" />
        <el-table-column prop="type" label="Type" width="100" />
        <el-table-column prop="period" label="Period" width="120" />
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
            <el-button link type="primary" size="small" @click="handleView(row as CashPlan)">View</el-button>
            <el-button link type="primary" size="small" @click="handleEdit(row as CashPlan)">Edit</el-button>
            <el-button v-if="row.status === 'DRAFT'" link type="success" size="small" @click="handleSubmit(row as CashPlan)">Submit</el-button>
            <el-button v-if="row.status === 'PENDING_APPROVAL'" link type="success" size="small" @click="handleApprove(row as CashPlan)">Approve</el-button>
            <el-button v-if="row.status === 'PENDING_APPROVAL'" link type="danger" size="small" @click="handleReject(row as CashPlan)">Reject</el-button>
            <el-button v-if="row.status === 'DRAFT'" link type="danger" size="small" @click="handleDelete(row as CashPlan)">Delete</el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>
  </div>
</template>

<style scoped>
.cash-plan-container {
  padding: 20px;
}

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.search-form {
  margin-bottom: 20px;
}
</style>