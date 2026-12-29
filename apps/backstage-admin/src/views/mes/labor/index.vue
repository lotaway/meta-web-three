<script setup lang="ts">
import { Search, Plus, Top, Bottom } from '@element-plus/icons-vue'
import type { Operator, TimeRecord, WorkCenterAssignment } from '@/apis/labor'
import { useMesLaborManagement } from './useMesLaborManagement'

const {
  t,
  activeTab,
  operatorLoading,
  attendanceLoading,
  timeRecordLoading,
  assignmentLoading,
  operatorList,
  attendanceList,
  timeRecordList,
  assignmentList,
  operatorQuery,
  timeRecordQuery,
  showAssignDialog,
  assignSubmitting,
  assignForm,
  operatorStatusOptions,
  recordStatusOptions,
  getOpStatusType,
  getSkillLevelType,
  getAttStatusType,
  getRecStatusType,
  formatDT,
  loadTimeRecords,
  handleFilter,
  handleCreate,
  handleView,
  handleEdit,
  handleDelete,
  handleClockIn,
  handleClockOut,
  handleEndRecord,
  handleSubmitRecord,
  handleApproveRecord,
  handleRejectRecord,
  handleDeleteRecord,
  handleEndAssignment,
  submitAssignment
} = useMesLaborManagement()
</script>

<template>
  <div class="app-container">
    <div class="filter-container">
      <el-input v-model="operatorQuery.operatorCode" :placeholder="t('mes.labor.operatorCodePlaceholder')"
        class="filter-item" style="width: 160px" @keyup.enter="handleFilter" />
      <el-select v-model="operatorQuery.department" :placeholder="t('mes.labor.departmentPlaceholder')"
        clearable class="filter-item" style="width: 140px">
        <el-option :label="t('mes.labor.departmentProduction')" value="Production" />
        <el-option :label="t('mes.labor.departmentAssembly')" value="Assembly" />
        <el-option :label="t('mes.labor.departmentQuality')" value="Quality" />
        <el-option :label="t('mes.labor.departmentWarehouse')" value="Warehouse" />
      </el-select>
      <el-select v-model="operatorQuery.status" :placeholder="t('mes.labor.statusPlaceholder')"
        clearable class="filter-item" style="width: 130px">
        <el-option v-for="s in operatorStatusOptions" :key="s.value" :label="t(s.label)" :value="s.value" />
      </el-select>
      <el-button class="filter-item" type="primary" :icon="Search" @click="handleFilter">
        {{ t('common.query') }}
      </el-button>
      <el-button class="filter-item" type="primary" :icon="Plus" @click="handleCreate">
        {{ t('mes.labor.addOperator') }}
      </el-button>
    </div>

    <el-tabs v-model="activeTab">
      <el-tab-pane :label="t('mes.labor.operators')" name="operators">
        <el-table v-loading="operatorLoading" :data="operatorList" border @row-click="handleView">
          <el-table-column type="expand">
            <template #default="{ row }">
              <div v-if="row.skills && row.skills.length > 0" style="padding: 12px;">
                <el-table :data="row.skills" size="small" border>
                  <el-table-column :label="t('mes.labor.skillCode')" prop="skillCode" width="100" />
                  <el-table-column :label="t('mes.labor.skillName')" prop="skillName" min-width="100" />
                  <el-table-column :label="t('mes.labor.skillLevel')" prop="skillLevel" width="100">
                    <template #default="{ row: sk }">
                      <el-tag :type="getSkillLevelType(sk.skillLevel)" size="small">
                        {{ t(`mes.labor.skillLevel${sk.skillLevel}`) }}
                      </el-tag>
                    </template>
                  </el-table-column>
                  <el-table-column :label="t('mes.labor.certified')" width="80">
                    <template #default="{ row: sk }">
                      <el-tag :type="sk.certified ? 'success' : 'info'" size="small">
                        {{ sk.certified ? t('common.yes') : t('common.no') }}
                      </el-tag>
                    </template>
                  </el-table-column>
                </el-table>
              </div>
              <div v-else style="padding: 12px; color: #999;">{{ t('mes.labor.noSkills') }}</div>
            </template>
          </el-table-column>
          <el-table-column :label="t('common.id')" prop="id" width="60" />
          <el-table-column :label="t('mes.labor.operatorCode')" prop="operatorCode" width="100" />
          <el-table-column :label="t('mes.labor.operatorName')" prop="operatorName" min-width="100" />
          <el-table-column :label="t('mes.labor.department')" prop="department" width="100" />
          <el-table-column :label="t('mes.labor.jobTitle')" prop="jobTitle" width="100" />
          <el-table-column :label="t('mes.labor.shiftGroup')" prop="shiftGroup" width="80" />
          <el-table-column :label="t('mes.labor.status')" prop="status" width="90">
            <template #default="{ row }">
              <el-tag :type="getOpStatusType(row.status)">
                {{ t(`mes.labor.operatorStatus${row.status}`) }}
              </el-tag>
            </template>
          </el-table-column>
          <el-table-column :label="t('common.operations')" width="200" fixed="right">
            <template #default="{ row }">
              <el-button type="primary" link @click.stop="handleView(row as Operator)">{{ t('common.detail') }}</el-button>
              <el-button type="primary" link @click.stop="handleEdit(row as Operator)">{{ t('common.edit') }}</el-button>
              <el-button type="danger" link @click.stop="handleDelete(row as Operator)">{{ t('common.delete') }}</el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-tab-pane>

      <el-tab-pane :label="t('mes.labor.attendance')" name="attendance">
        <div style="margin-bottom: 12px;">
          <el-button type="success" :icon="Top" @click="handleClockIn" style="margin-right: 8px;">
            {{ t('mes.labor.clockIn') }}
          </el-button>
          <el-button type="warning" :icon="Bottom" @click="handleClockOut">
            {{ t('mes.labor.clockOut') }}
          </el-button>
        </div>
        <el-table v-loading="attendanceLoading" :data="attendanceList" border>
          <el-table-column :label="t('mes.labor.operatorCode')" prop="operatorCode" width="100" />
          <el-table-column :label="t('mes.labor.operatorName')" prop="operatorName" min-width="100" />
          <el-table-column :label="t('mes.labor.date')" prop="attendanceDate" width="100" />
          <el-table-column :label="t('mes.labor.clockIn')" prop="clockIn" width="80" />
          <el-table-column :label="t('mes.labor.clockOut')" prop="clockOut" width="80" />
          <el-table-column :label="t('mes.labor.attendanceStatus')" prop="status" width="100">
            <template #default="{ row }">
              <el-tag :type="getAttStatusType(row.status)">
                {{ t(`mes.labor.attendanceStatus${row.status}`) }}
              </el-tag>
            </template>
          </el-table-column>
          <el-table-column :label="t('mes.labor.overtime')" width="70">
            <template #default="{ row }">
              {{ row.overtime ? t('common.yes') : t('common.no') }}
            </template>
          </el-table-column>
        </el-table>
      </el-tab-pane>

      <el-tab-pane :label="t('mes.labor.timeRecords')" name="timeRecords">
        <div style="margin-bottom: 12px;">
          <el-input v-model="timeRecordQuery.operatorId" :placeholder="t('mes.labor.operatorIdPlaceholder')"
            class="filter-item" style="width: 160px; margin-right: 8px;" />
          <el-select v-model="timeRecordQuery.status" :placeholder="t('mes.labor.statusPlaceholder')"
            clearable style="width: 140px; margin-right: 8px;">
            <el-option v-for="s in recordStatusOptions" :key="s.value" :label="t(s.label)" :value="s.value" />
          </el-select>
          <el-button type="primary" :icon="Search" @click="loadTimeRecords">{{ t('common.query') }}</el-button>
        </div>
        <el-table v-loading="timeRecordLoading" :data="timeRecordList" border>
          <el-table-column :label="t('mes.labor.operatorCode')" prop="operatorCode" width="100" />
          <el-table-column :label="t('mes.labor.operatorName')" prop="operatorName" min-width="100" />
          <el-table-column :label="t('mes.labor.date')" prop="recordDate" width="100" />
          <el-table-column :label="t('mes.labor.startTime')" prop="startTime" width="130" />
          <el-table-column :label="t('mes.labor.endTime')" prop="endTime" width="130">
            <template #default="{ row }">{{ row.endTime ? formatDT(row.endTime) : '-' }}</template>
          </el-table-column>
          <el-table-column :label="t('mes.labor.totalHours')" prop="totalHours" width="80" />
          <el-table-column :label="t('mes.labor.recordType')" prop="recordType" width="80">
            <template #default="{ row }">{{ t(`mes.labor.recordType${row.recordType}`) }}</template>
          </el-table-column>
          <el-table-column :label="t('mes.labor.recordStatus')" prop="status" width="100">
            <template #default="{ row }">
              <el-tag :type="getRecStatusType(row.status)">
                {{ t(`mes.labor.recordStatus${row.status}`) }}
              </el-tag>
            </template>
          </el-table-column>
          <el-table-column :label="t('common.operations')" width="200" fixed="right">
            <template #default="{ row }">
              <el-button v-if="row.status === 'DRAFT' && !row.endTime" type="primary" link @click="handleEndRecord(row as TimeRecord)">
                {{ t('mes.labor.clockOut') }}
              </el-button>
              <el-button v-if="row.status === 'DRAFT' && row.endTime" type="primary" link @click="handleSubmitRecord(row as TimeRecord)">
                {{ t('mes.labor.submit') }}
              </el-button>
              <el-button v-if="row.status === 'SUBMITTED'" type="success" link @click="handleApproveRecord(row as TimeRecord)">
                {{ t('mes.labor.approve') }}
              </el-button>
              <el-button v-if="row.status === 'SUBMITTED'" type="danger" link @click="handleRejectRecord(row as TimeRecord)">
                {{ t('mes.labor.reject') }}
              </el-button>
              <el-button type="danger" link @click="handleDeleteRecord(row as TimeRecord)">{{ t('common.delete') }}</el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-tab-pane>

      <el-tab-pane :label="t('mes.labor.assignments')" name="assignments">
        <div style="margin-bottom: 12px;">
          <el-button type="primary" :icon="Plus" @click="showAssignDialog = true">
            {{ t('mes.labor.newAssignment') }}
          </el-button>
        </div>
        <el-table v-loading="assignmentLoading" :data="assignmentList" border>
          <el-table-column :label="t('mes.labor.operatorId')" prop="operatorId" width="80" />
          <el-table-column :label="t('mes.labor.workCenterId')" prop="workCenterId" width="120" />
          <el-table-column :label="t('mes.labor.workCenterName')" prop="workCenterName" min-width="120" />
          <el-table-column :label="t('mes.labor.shiftType')" prop="shiftType" width="80">
            <template #default="{ row }">{{ t(`mes.labor.shiftType${row.shiftType}`) }}</template>
          </el-table-column>
          <el-table-column :label="t('mes.labor.assignmentStatus')" prop="status" width="90">
            <template #default="{ row }">
              <el-tag :type="row.status === 'ACTIVE' ? 'success' : 'info'">
                {{ t(`mes.labor.assignmentStatus${row.status}`) }}
              </el-tag>
            </template>
          </el-table-column>
          <el-table-column :label="t('common.operations')" width="120">
            <template #default="{ row }">
              <el-button v-if="row.status === 'ACTIVE'" type="danger" link @click="handleEndAssignment(row as WorkCenterAssignment)">
                {{ t('mes.labor.endAssignment') }}
              </el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-tab-pane>
    </el-tabs>

    <el-dialog :title="t('mes.labor.newAssignment')" v-model="showAssignDialog" width="min(500px, calc(100vw - 32px))">
      <el-form :model="assignForm" label-width="120px">
        <el-form-item :label="t('mes.labor.operatorId')" :required="true">
          <el-input-number v-model="assignForm.operatorId" :min="1" style="width: 100%" />
        </el-form-item>
        <el-form-item :label="t('mes.labor.workCenterId')" :required="true">
          <el-input v-model="assignForm.workCenterId" />
        </el-form-item>
        <el-form-item :label="t('mes.labor.workCenterName')">
          <el-input v-model="assignForm.workCenterName" />
        </el-form-item>
        <el-form-item :label="t('mes.labor.shiftType')">
          <el-select v-model="assignForm.shiftType" style="width: 100%">
            <el-option :label="t('mes.labor.shiftTypeDAY')" value="DAY" />
            <el-option :label="t('mes.labor.shiftTypeNIGHT')" value="NIGHT" />
            <el-option :label="t('mes.labor.shiftTypeMIDDLE')" value="MIDDLE" />
            <el-option :label="t('mes.labor.shiftTypeROTATING')" value="ROTATING" />
          </el-select>
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="showAssignDialog = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" :loading="assignSubmitting" @click="submitAssignment">
          {{ t('common.confirm') }}
        </el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.filter-container {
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
