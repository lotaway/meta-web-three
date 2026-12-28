<template>
  <div class="app-container">
    <div class="filter-container">
      <el-input v-model="listQuery.scheduleNo" :placeholder="t('mes.scheduling.scheduleNoPlaceholder')"
        class="filter-item" style="width: 180px" @keyup.enter="handleFilter" />
      <el-select v-model="listQuery.status" :placeholder="t('mes.scheduling.statusPlaceholder')"
        clearable class="filter-item" style="width: 140px">
        <el-option v-for="item in statusOptions" :key="item.value"
          :label="t(item.label)" :value="item.value" />
      </el-select>
      <el-select v-model="listQuery.workshopId" :placeholder="t('mes.scheduling.workshopPlaceholder')"
        clearable class="filter-item" style="width: 140px">
        <el-option label="Workshop-001" value="Workshop-001" />
      </el-select>
      <el-button class="filter-item" type="primary" :icon="Search" @click="handleFilter">
        {{ t('common.query') }}
      </el-button>
      <el-button class="filter-item" type="primary" :icon="Plus" @click="handleCreate">
        {{ t('mes.scheduling.add') }}
      </el-button>
    </div>

    <div class="schedule-controls" style="margin-bottom: 16px; display: flex; gap: 8px; align-items: center;">
      <el-button type="success" :icon="Top" :loading="schedulingForward" @click="runForwardSchedule">
        {{ t('mes.scheduling.runForward') }}
      </el-button>
      <el-button type="warning" :icon="Bottom" :loading="schedulingBackward" @click="runBackwardSchedule">
        {{ t('mes.scheduling.runBackward') }}
      </el-button>
      <el-tag v-if="overdueOrders.length > 0" type="danger" effect="dark" style="margin-left: 8px;">
        {{ t('mes.scheduling.overdueAlert', { count: overdueOrders.length }) }}
      </el-tag>
    </div>

    <el-alert v-if="lastResult" :title="resultTitle" :type="resultType" show-icon closable
      style="margin-bottom: 16px;">
      <template #default>
        <div>{{ t('mes.scheduling.scheduledCount', { count: lastResult.scheduledCount }) }}</div>
        <div v-if="lastResult.conflicts && lastResult.conflicts.length > 0">
          <div v-for="(c, i) in lastResult.conflicts" :key="i" style="font-size: 13px; margin-top: 4px;">
            - {{ c.orderNo }} / {{ c.resourceCode }}: {{ c.description }}
          </div>
        </div>
      </template>
    </el-alert>

    <el-tabs v-model="activeTab">
      <el-tab-pane :label="t('mes.scheduling.orders')" name="orders">
        <el-table v-loading="listLoading" :data="pagedOrderList" border style="width: 100%">
          <el-table-column type="expand">
            <template #default="{ row }">
              <div v-if="row.operations && row.operations.length > 0" style="padding: 12px;">
                <el-table :data="row.operations" size="small" border>
                  <el-table-column label="#" prop="sequenceNo" width="50" />
                  <el-table-column :label="t('mes.scheduling.operationCode')" prop="operationCode" width="100" />
                  <el-table-column :label="t('mes.scheduling.operationName')" prop="operationName" min-width="100" />
                  <el-table-column :label="t('mes.scheduling.resourceCode')" prop="resourceCode" width="100" />
                  <el-table-column :label="t('mes.scheduling.resourceName')" prop="resourceName" width="100" />
                  <el-table-column :label="t('mes.scheduling.setupTime')" prop="setupTimeMinutes" width="80" />
                  <el-table-column :label="t('mes.scheduling.processingTime')" prop="processingTimeMinutes" width="80" />
                  <el-table-column :label="t('mes.scheduling.teardownTime')" prop="teardownTimeMinutes" width="80" />
                  <el-table-column :label="t('mes.scheduling.opStatus')" prop="status" width="100">
                    <template #default="{ row: op }">
                      <el-tag :type="getOpStatusType(op.status)" size="small">
                        {{ t(`mes.scheduling.opStatus${op.status}`) }}
                      </el-tag>
                    </template>
                  </el-table-column>
                  <el-table-column :label="t('mes.scheduling.scheduledStart')" width="140">
                    <template #default="{ row: op }">
                      {{ op.scheduledStartTime ? formatDateTime(op.scheduledStartTime) : '-' }}
                    </template>
                  </el-table-column>
                  <el-table-column :label="t('mes.scheduling.scheduledEnd')" width="140">
                    <template #default="{ row: op }">
                      {{ op.scheduledEndTime ? formatDateTime(op.scheduledEndTime) : '-' }}
                    </template>
                  </el-table-column>
                </el-table>
              </div>
              <el-empty v-else :description="t('mes.scheduling.noOperations')" />
            </template>
          </el-table-column>
          <el-table-column :label="t('common.id')" prop="id" width="60" />
          <el-table-column :label="t('mes.scheduling.scheduleNo')" prop="scheduleNo" width="120" />
          <el-table-column :label="t('mes.scheduling.orderNo')" prop="orderNo" width="120" />
          <el-table-column :label="t('mes.scheduling.productName')" prop="productName" min-width="100" />
          <el-table-column :label="t('mes.scheduling.quantity')" prop="quantity" width="80" />
          <el-table-column :label="t('mes.scheduling.completedQty')" prop="completedQuantity" width="80" />
          <el-table-column :label="t('mes.scheduling.priority')" prop="priority" width="80">
            <template #default="{ row }">
              <el-tag :type="getPriorityType(row.priority)" size="small">
                {{ t(`mes.scheduling.priority${row.priority}`) }}
              </el-tag>
            </template>
          </el-table-column>
          <el-table-column :label="t('mes.scheduling.status')" prop="status" width="100">
            <template #default="{ row }">
              <el-tag :type="getStatusType(row.status)">
                {{ t(`mes.scheduling.status${row.status}`) }}
              </el-tag>
            </template>
          </el-table-column>
          <el-table-column :label="t('mes.scheduling.dueDate')" width="100">
            <template #default="{ row }">
              {{ row.dueDate ? formatDate(row.dueDate) : '-' }}
            </template>
          </el-table-column>
          <el-table-column :label="t('mes.scheduling.scheduledStart')" width="120">
            <template #default="{ row }">
              {{ row.scheduledStartTime ? formatDateTime(row.scheduledStartTime) : '-' }}
            </template>
          </el-table-column>
          <el-table-column :label="t('mes.scheduling.scheduledEnd')" width="120">
            <template #default="{ row }">
              {{ row.scheduledEndTime ? formatDateTime(row.scheduledEndTime) : '-' }}
            </template>
          </el-table-column>
          <el-table-column :label="t('common.operations')" width="260" fixed="right">
            <template #default="{ row }">
              <el-button type="primary" link @click="handleView(row as ScheduleOrder)">{{ t('common.detail') }}</el-button>
              <el-button v-if="row.status === 'PENDING'" type="primary" link @click="handleAddOps(row as ScheduleOrder)">
                {{ t('mes.scheduling.addOps') }}
              </el-button>
              <el-button v-if="row.status === 'SCHEDULED'" type="success" link @click="handleStart(row as ScheduleOrder)">
                {{ t('mes.scheduling.start') }}
              </el-button>
              <el-button v-if="row.status === 'IN_PROGRESS'" type="success" link @click="handleComplete(row as ScheduleOrder)">
                {{ t('mes.scheduling.complete') }}
              </el-button>
              <el-button v-if="row.status !== 'COMPLETED' && row.status !== 'CANCELLED'"
                type="danger" link @click="handleCancel(row as ScheduleOrder)">
                {{ t('mes.scheduling.cancel') }}
              </el-button>
            </template>
          </el-table-column>
        </el-table>

        <el-pagination v-model:current-page="listQuery.page" v-model:page-size="listQuery.pageSize"
          :total="total" :page-sizes="[10, 20, 50, 100]"
          layout="total, sizes, prev, pager, next, jumper"
           />
      </el-tab-pane>

      <el-tab-pane :label="t('mes.scheduling.resources')" name="resources">
        <el-button class="filter-item" type="primary" :icon="Plus" @click="handleCreateResource" style="margin-bottom: 12px;">
          {{ t('mes.scheduling.addResource') }}
        </el-button>
        <el-table v-loading="resourceLoading" :data="resourceList" border style="width: 100%">
          <el-table-column :label="t('common.id')" prop="id" width="60" />
          <el-table-column :label="t('mes.scheduling.resourceCode')" prop="resourceCode" width="120" />
          <el-table-column :label="t('mes.scheduling.resourceName')" prop="resourceName" min-width="120" />
          <el-table-column :label="t('mes.scheduling.resourceType')" prop="resourceType" width="100">
            <template #default="{ row }">
              {{ t(`mes.scheduling.resourceType${row.resourceType}`) }}
            </template>
          </el-table-column>
          <el-table-column :label="t('mes.scheduling.resourceStatus')" prop="status" width="100">
            <template #default="{ row }">
              <el-tag :type="getResourceStatusType(row.status)" size="small">
                {{ t(`mes.scheduling.resourceStatus${row.status}`) }}
              </el-tag>
            </template>
          </el-table-column>
          <el-table-column :label="t('mes.scheduling.capacityPerShift')" prop="capacityPerShift" width="100" />
          <el-table-column :label="t('mes.scheduling.workshop')" prop="workshopId" width="120" />
          <el-table-column :label="t('common.operations')" width="160" fixed="right">
            <template #default="{ row }">
              <el-button type="primary" link @click="handleEditResource(row as ScheduleResource)">{{ t('common.edit') }}</el-button>
              <el-button type="danger" link @click="handleDeleteResource(row as ScheduleResource)">{{ t('common.delete') }}</el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-tab-pane>
    </el-tabs>

    <el-dialog :title="t('mes.scheduling.addOps')" v-model="opsDialogVisible" width="min(700px, calc(100vw - 32px))">
      <el-form :model="opsForm" label-width="120px">
        <div v-for="(op, idx) in opsForm.operations" :key="idx"
          style="border: 1px solid #eee; padding: 12px; margin-bottom: 8px; border-radius: 4px;">
          <div style="display: flex; justify-content: space-between; margin-bottom: 8px;">
            <strong>{{ t('mes.scheduling.operation') }} {{ idx + 1 }}</strong>
            <el-button type="danger" link @click="removeOperation(idx)">{{ t('common.delete') }}</el-button>
          </div>
          <el-row :gutter="12">
            <el-col :xs="24" :md="12">
              <el-form-item :label="t('mes.scheduling.operationCode')" :required="true">
                <el-input v-model="op.operationCode" />
              </el-form-item>
            </el-col>
            <el-col :xs="24" :md="12">
              <el-form-item :label="t('mes.scheduling.operationName')">
                <el-input v-model="op.operationName" />
              </el-form-item>
            </el-col>
          </el-row>
          <el-row :gutter="12">
            <el-col :xs="24" :md="12">
              <el-form-item :label="t('mes.scheduling.resourceCode')" :required="true">
                <el-input v-model="op.resourceCode" />
              </el-form-item>
            </el-col>
            <el-col :xs="24" :md="12">
              <el-form-item :label="t('mes.scheduling.resourceName')">
                <el-input v-model="op.resourceName" />
              </el-form-item>
            </el-col>
          </el-row>
          <el-row :gutter="12">
            <el-col :xs="24" :sm="12" :md="8">
              <el-form-item :label="t('mes.scheduling.setupTime')">
                <el-input-number v-model="op.setupTimeMinutes" :min="0" style="width: 100%" />
              </el-form-item>
            </el-col>
            <el-col :xs="24" :sm="12" :md="8">
              <el-form-item :label="t('mes.scheduling.processingTime')" :required="true">
                <el-input-number v-model="op.processingTimeMinutes" :min="1" style="width: 100%" />
              </el-form-item>
            </el-col>
            <el-col :xs="24" :sm="12" :md="8">
              <el-form-item :label="t('mes.scheduling.teardownTime')">
                <el-input-number v-model="op.teardownTimeMinutes" :min="0" style="width: 100%" />
              </el-form-item>
            </el-col>
          </el-row>
        </div>
        <el-button type="primary" :icon="Plus" @click="addOperation">
          {{ t('mes.scheduling.addOperation') }}
        </el-button>
      </el-form>
      <template #footer>
        <el-button @click="opsDialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" :loading="opsSubmitting" @click="submitOperations">
          {{ t('common.confirm') }}
        </el-button>
      </template>
    </el-dialog>

    <el-dialog :title="resourceForm.id ? t('common.edit') : t('mes.scheduling.createResource')" v-model="resourceDialogVisible" width="min(500px, calc(100vw - 32px))">
      <el-form :model="resourceForm" label-width="120px">
        <el-form-item :label="t('mes.scheduling.resourceCode')" :required="true">
          <el-input v-model="resourceForm.resourceCode" :disabled="!!resourceForm.id" />
        </el-form-item>
        <el-form-item :label="t('mes.scheduling.resourceName')" :required="true">
          <el-input v-model="resourceForm.resourceName" />
        </el-form-item>
        <el-form-item :label="t('mes.scheduling.resourceType')" :required="true">
          <el-select v-model="resourceForm.resourceType" :disabled="!!resourceForm.id" style="width: 100%">
            <el-option v-for="rt in resourceTypeOptions" :key="rt.value" :label="rt.label" :value="rt.value" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('mes.scheduling.workshop')" :required="true">
          <el-input v-model="resourceForm.workshopId" :disabled="!!resourceForm.id" />
        </el-form-item>
        <el-form-item :label="t('mes.scheduling.capacityPerShift')">
          <el-input-number v-model="resourceForm.capacityPerShift" :min="0" style="width: 100%" />
        </el-form-item>
        <el-form-item v-if="resourceForm.id" :label="t('mes.scheduling.resourceStatus')">
          <el-select v-model="resourceForm.status" style="width: 100%">
            <el-option v-for="item in resourceStatusOptions" :key="item.value" :label="item.label" :value="item.value" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('mes.scheduling.description')">
          <el-input v-model="resourceForm.description" type="textarea" :rows="2" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="resourceDialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" :loading="resourceSubmitting" @click="submitResource">
          {{ t('common.confirm') }}
        </el-button>
      </template>
    </el-dialog>
  </div>
</template>

<script setup lang="ts">
import { Search, Plus, Top, Bottom } from '@element-plus/icons-vue'
import { useI18n } from 'vue-i18n'
import type { ScheduleOrder, ScheduleResource } from '@/apis/scheduling'
import { useScheduling } from './useScheduling'

const { t } = useI18n()

const {
  activeTab,
  listLoading,
  resourceLoading,
  total,
  listQuery,
  pagedOrderList,
  overdueOrders,
  resourceList,
  lastResult,
  schedulingForward,
  schedulingBackward,
  statusOptions,
  resourceTypeOptions,
  resourceStatusOptions,
  resultTitle,
  resultType,
  opsDialogVisible,
  opsForm,
  opsSubmitting,
  resourceDialogVisible,
  resourceForm,
  resourceSubmitting,
  getStatusType,
  getPriorityType,
  getOpStatusType,
  getResourceStatusType,
  formatDateTime,
  formatDate,
  getList,
  handleFilter,
  handleCreate,
  handleView,
  handleAddOps,
  addOperation,
  removeOperation,
  submitOperations,
  runForwardSchedule,
  runBackwardSchedule,
  handleStart,
  handleComplete,
  handleCancel,
  handleCreateResource,
  handleEditResource,
  handleDeleteResource,
  submitResource
} = useScheduling()
</script>

<style scoped>
.filter-container,
.schedule-controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
}
.filter-item {
  margin-right: 0;
}
@media (max-width: 767px) {
  .filter-container :deep(.el-input),
  .filter-container :deep(.el-select) {
    width: 100% !important;
  }
}
</style>
