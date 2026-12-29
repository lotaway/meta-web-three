<script setup lang="ts">
import { Search, Plus } from '@element-plus/icons-vue'
import type { CashPlan } from '@/apis/cash'
import { t } from '@/locales'
import { useCashPlanManagement } from './useCashPlanManagement'

const {
  listQuery,
  list,
  listLoading,
  dialogVisible,
  detailVisible,
  saveLoading,
  editingId,
  currentYear,
  selectedPlan,
  planForm,
  statusOptions,
  typeOptions,
  periodOptions,
  handlePeriodChange,
  handlePlanTypeChange,
  getList,
  handleSearch,
  handleReset,
  handleAdd,
  handleAddLine,
  handleCreate,
  handleEdit,
  handleView,
  handleDelete,
  handleSubmit,
  handleApprove,
  handleReject,
  formatMoney,
  getTypeLabel,
  getFlowDirectionLabel,
  getStatusLabel,
  getStatusType
} = useCashPlanManagement()
</script>

<template>
  <div class="cash-plan-container">
    <el-card>
      <template #header>
        <div class="card-header">
          <span>{{ t('cash.plan.title') }}</span>
          <el-button type="primary" @click="handleAdd">
            <el-icon><Plus /></el-icon>
            {{ t('common.add') }}
          </el-button>
        </div>
      </template>
      
      <el-form :inline="true" :model="listQuery" class="search-form">
        <el-form-item :label="t('cash.plan.status')">
          <el-select v-model="listQuery.status"  :placeholder="t('cash.plan.selectStatus')" clearable>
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
        <el-table-column prop="id" :label="t('cash.plan.id')" width="80" />
        <el-table-column prop="planCode" :label="t('cash.plan.planCode')" width="150" />
        <el-table-column prop="planName" :label="t('cash.plan.planName')" min-width="150" />
        <el-table-column prop="type" :label="t('cash.plan.type')" width="100"><template #default="{ row }">{{ getTypeLabel(row.type) }}</template></el-table-column>
        <el-table-column prop="period" :label="t('cash.plan.period')" width="120" />
        <el-table-column prop="totalAmount" :label="t('cash.plan.totalAmount')" width="150">
          <template #default="{ row }">{{ row.currency }} {{ formatMoney(row.totalAmount) }}</template>
        </el-table-column>
        <el-table-column prop="status" :label="t('cash.plan.status')" width="120">
          <template #default="{ row }">
            <el-tag :type="getStatusType(row.status)" size="small">
              {{ getStatusLabel(row.status) }}
            </el-tag>
          </template>
        </el-table-column>
        <el-table-column prop="createdAt" :label="t('cash.plan.createdAt')" width="180" />
        <el-table-column fixed="right" :label="t('cash.plan.operations')" width="260">
          <template #default="{ row }">
            <el-button link type="primary" size="small" @click="handleView(row as CashPlan)">{{ t('cash.plan.view') }}</el-button>
            <el-button v-if="row.status === 'DRAFT'" link type="primary" size="small" @click="handleEdit(row as CashPlan)">{{ t('cash.plan.edit') }}</el-button>
            <el-button v-if="row.status === 'DRAFT'" link type="success" size="small" @click="handleSubmit(row as CashPlan)">{{ t('cash.plan.submit') }}</el-button>
            <el-button v-if="row.status === 'PENDING_APPROVAL'" link type="success" size="small" @click="handleApprove(row as CashPlan)">{{ t('cash.plan.approve') }}</el-button>
            <el-button v-if="row.status === 'PENDING_APPROVAL'" link type="danger" size="small" @click="handleReject(row as CashPlan)">{{ t('cash.plan.reject') }}</el-button>
            <el-button v-if="row.status === 'DRAFT'" link type="danger" size="small" @click="handleDelete(row as CashPlan)">{{ t('common.delete') }}</el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>
    <el-dialog v-model="dialogVisible" :title="editingId === null ? t('cash.plan.createTitle') : t('cash.plan.editTitle')" width="min(900px, calc(100vw - 32px))">
      <el-form :model="planForm" label-width="140px">
        <el-row :gutter="16">
          <el-col :xs="24" :sm="12" :span="12">
            <el-form-item :label="t('cash.plan.planCode')">
              <el-input v-model="planForm.planCode" :disabled="editingId !== null" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :sm="12" :span="12">
            <el-form-item :label="t('cash.plan.planName')">
              <el-input v-model="planForm.planName" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :sm="12" :span="12">
            <el-form-item :label="t('cash.plan.type')">
              <el-select v-model="planForm.type" :disabled="editingId !== null" @change="handlePlanTypeChange">
                <el-option v-for="item in typeOptions" :key="item.value" :label="item.label" :value="item.value" />
              </el-select>
            </el-form-item>
          </el-col>
          <el-col :xs="24" :sm="12" :span="12">
            <el-form-item :label="t('cash.plan.period')">
              <el-select v-model="planForm.period" :disabled="editingId !== null" @change="handlePeriodChange">
                <el-option v-for="item in periodOptions" :key="item" :label="item" :value="item" />
              </el-select>
            </el-form-item>
          </el-col>
          <el-col :xs="24" :sm="12" :span="12">
            <el-form-item :label="t('cash.plan.startDate')">
              <el-date-picker v-model="planForm.startDate" type="date" value-format="YYYY-MM-DD" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :sm="12" :span="12">
            <el-form-item :label="t('cash.plan.endDate')">
              <el-date-picker v-model="planForm.endDate" type="date" value-format="YYYY-MM-DD" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :sm="12" :span="12" v-if="editingId === null">
            <el-form-item :label="t('cash.plan.departmentId')">
              <el-input-number v-model="planForm.departmentId" :min="1" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :sm="12" :span="12" v-if="editingId === null">
            <el-form-item :label="t('cash.plan.departmentName')">
              <el-input v-model="planForm.departmentName" />
            </el-form-item>
          </el-col>
          <el-col :span="24">
            <el-form-item :label="t('cash.plan.remark')">
              <el-input v-model="planForm.remark" type="textarea" />
            </el-form-item>
          </el-col>
        </el-row>
        <template>
          <el-divider>{{ t('cash.plan.lines') }}</el-divider>
          <el-button type="primary" plain @click="handleAddLine">{{ t('cash.plan.addLine') }}</el-button>
          <el-table :data="planForm.lines" border>
            <el-table-column :label="t('cash.plan.categoryCode')" min-width="130">
              <template #default="{ row }">
                <el-input v-model="row.categoryCode" />
              </template>
            </el-table-column>
            <el-table-column :label="t('cash.plan.categoryName')" min-width="130">
              <template #default="{ row }">
                <el-input v-model="row.categoryName" />
              </template>
            </el-table-column>
            <el-table-column :label="t('cash.plan.flowDirection')" width="130">
              <template #default="{ row }">
                <el-select v-model="row.flowDirection">
                  <el-option :label="t('cash.plan.inflow')" value="INFLOW" />
                  <el-option :label="t('cash.plan.outflow')" value="OUTFLOW" />
                </el-select>
              </template>
            </el-table-column>
            <el-table-column :label="t('cash.plan.plannedAmount')" width="150">
              <template #default="{ row }">
                <el-input-number v-model="row.plannedAmount" :min="0" :precision="2" />
              </template>
            </el-table-column>
            <el-table-column :label="t('cash.plan.plannedDate')" width="160">
              <template #default="{ row }">
                <el-date-picker v-model="row.plannedDate" type="date" value-format="YYYY-MM-DD" />
              </template>
            </el-table-column>
            <el-table-column :label="t('common.actions')" width="90">
              <template #default="{ $index }">
                <el-button link type="danger" @click="planForm.lines.splice($index, 1)">{{ t('common.delete') }}</el-button>
              </template>
            </el-table-column>
          </el-table>
        </template>
      </el-form>
      <template #footer>
        <el-button @click="dialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" :loading="saveLoading" @click="handleCreate">{{ t('common.save') }}</el-button>
      </template>
    </el-dialog>
    <el-dialog v-model="detailVisible" :title="t('cash.plan.detailTitle')" width="min(800px, calc(100vw - 32px))">
      <el-descriptions v-if="selectedPlan" :column="2" border>
        <el-descriptions-item :label="t('cash.plan.planCode')">{{ selectedPlan.planCode }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.plan.planName')">{{ selectedPlan.planName }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.plan.type')">{{ getTypeLabel(selectedPlan.type) }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.plan.period')">{{ selectedPlan.period }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.plan.startDate')">{{ selectedPlan.startDate }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.plan.endDate')">{{ selectedPlan.endDate }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.plan.status')">{{ getStatusLabel(selectedPlan.status) }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.plan.totalAmount')">{{ selectedPlan.currency }} {{ formatMoney(selectedPlan.totalAmount) }}</el-descriptions-item>
        <el-descriptions-item :label="t('cash.plan.remark')" :span="2">{{ selectedPlan.remark }}</el-descriptions-item>
      </el-descriptions>
      <el-table v-if="selectedPlan" :data="selectedPlan.lines || []" border>
        <el-table-column prop="categoryCode" :label="t('cash.plan.categoryCode')" />
        <el-table-column prop="categoryName" :label="t('cash.plan.categoryName')" />
        <el-table-column prop="flowDirection" :label="t('cash.plan.flowDirection')"><template #default="{ row }">{{ getFlowDirectionLabel(row.flowDirection) }}</template></el-table-column>
        <el-table-column prop="plannedAmount" :label="t('cash.plan.plannedAmount')" />
        <el-table-column prop="actualAmount" :label="t('cash.plan.actualAmount')" />
        <el-table-column prop="plannedDate" :label="t('cash.plan.plannedDate')" />
      </el-table>
    </el-dialog>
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