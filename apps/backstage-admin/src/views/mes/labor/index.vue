<template>
  <div class="app-container">
    <div class="filter-container">
      <el-input v-model="operatorQuery.operatorCode" :placeholder="t('mes.labor.operatorCodePlaceholder')"
        class="filter-item" style="width: 160px" @keyup.enter="handleFilter" />
      <el-select v-model="operatorQuery.department" :placeholder="t('mes.labor.departmentPlaceholder')"
        clearable class="filter-item" style="width: 140px">
        <el-option label="Production" value="Production" />
        <el-option label="Assembly" value="Assembly" />
        <el-option label="Quality" value="Quality" />
        <el-option label="Warehouse" value="Warehouse" />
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
            <el-option label="DAY" value="DAY" />
            <el-option label="NIGHT" value="NIGHT" />
            <el-option label="MIDDLE" value="MIDDLE" />
            <el-option label="ROTATING" value="ROTATING" />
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

<script setup lang="ts">
import { Search, Plus, Top, Bottom } from '@element-plus/icons-vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { ref, computed, onMounted, onBeforeUnmount } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter } from 'vue-router'
import {
  getOperatorListAPI, deleteOperatorAPI,
  clockInAPI, clockOutAPI, getAttendanceListAPI,
  startTimeRecordAPI, endTimeRecordAPI, submitTimeRecordAPI,
  approveTimeRecordAPI, rejectTimeRecordAPI, getTimeRecordListAPI,
  deleteTimeRecordAPI,
  createAssignmentAPI, endAssignmentAPI, getAssignmentListAPI,
  type Operator, type Attendance, type TimeRecord, type WorkCenterAssignment,
} from '@/apis/labor'

const { t } = useI18n()
const router = useRouter()
const activeTab = ref('operators')

const operatorLoading = ref(false)
const attendanceLoading = ref(false)
const timeRecordLoading = ref(false)
const assignmentLoading = ref(false)

const allOperators = ref<Operator[]>([])
const operatorList = computed(() => {
  const keyword = operatorQuery.value.operatorCode.trim().toLowerCase()
  return allOperators.value.filter(operator => !keyword || operator.operatorCode.toLowerCase().includes(keyword))
})
const attendanceList = ref<Attendance[]>([])
const timeRecordList = ref<TimeRecord[]>([])
const assignmentList = ref<WorkCenterAssignment[]>([])

const operatorQuery = ref<{ operatorCode: string; department: string; status: Operator['status'] | '' }>({ operatorCode: '', department: '', status: '' })
const timeRecordQuery = ref<{ operatorId: string; status: TimeRecord['status'] | '' }>({ operatorId: '', status: '' })
const showAssignDialog = ref(false)
const assignSubmitting = ref(false)
const assignForm = ref({ operatorId: 0, workCenterId: '', workCenterName: '', shiftType: 'DAY' as const })
let disposed = false
let operatorRequestId = 0
let attendanceRequestId = 0
let timeRecordRequestId = 0
let assignmentRequestId = 0

const operatorStatusOptions = [
  { value: 'ACTIVE', label: 'mes.labor.operatorStatusACTIVE' },
  { value: 'INACTIVE', label: 'mes.labor.operatorStatusINACTIVE' },
  { value: 'ON_LEAVE', label: 'mes.labor.operatorStatusON_LEAVE' },
  { value: 'TERMINATED', label: 'mes.labor.operatorStatusTERMINATED' },
]
const recordStatusOptions = [
  { value: 'DRAFT', label: 'mes.labor.recordStatusDRAFT' },
  { value: 'SUBMITTED', label: 'mes.labor.recordStatusSUBMITTED' },
  { value: 'APPROVED', label: 'mes.labor.recordStatusAPPROVED' },
  { value: 'REJECTED', label: 'mes.labor.recordStatusREJECTED' },
]

function getOpStatusType(s: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' {
  const map: Record<string, 'success' | 'warning' | 'danger' | 'info' | 'primary'> = { ACTIVE: 'success', INACTIVE: 'info', ON_LEAVE: 'warning', TERMINATED: 'danger' }
  return map[s] || 'info'
}
function getSkillLevelType(s: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' {
  const map: Record<string, 'success' | 'warning' | 'danger' | 'info' | 'primary'> = { TRAINEE: 'info', JUNIOR: 'primary', MIDDLE: 'warning', SENIOR: 'danger', MASTER: 'success' }
  return map[s] || 'info'
}
function getAttStatusType(s: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' {
  const map: Record<string, 'success' | 'warning' | 'danger' | 'info' | 'primary'> = { PRESENT: 'success', LATE: 'warning', ABSENT: 'danger', HALF_DAY: 'info', OVERTIME: 'primary', VACATION: 'info', SICK: 'warning', BUSINESS_TRIP: 'primary' }
  return map[s] || 'info'
}
function getRecStatusType(s: string): 'primary' | 'success' | 'warning' | 'info' | 'danger' {
  const map: Record<string, 'success' | 'warning' | 'danger' | 'info' | 'primary'> = { DRAFT: 'info', SUBMITTED: 'primary', APPROVED: 'success', REJECTED: 'danger' }
  return map[s] || 'info'
}
function formatDT(dt: string) { return dt ? new Date(dt).toLocaleString() : '-' }

async function loadOperators() {
  if (disposed) return
  const requestId = ++operatorRequestId
  operatorLoading.value = true
  try {
    const params: { department?: string; status?: Operator['status'] } = {}
    if (operatorQuery.value.department) params.department = operatorQuery.value.department
    if (operatorQuery.value.status) params.status = operatorQuery.value.status
    const res = await getOperatorListAPI(params)
    if (!disposed && requestId === operatorRequestId) allOperators.value = res.data || []
  } catch (error: unknown) {
    if (!disposed && requestId === operatorRequestId) {
      console.error('Failed to load operators:', error)
      ElMessage.error(t('mes.labor.loadFailed'))
    }
  } finally {
    if (!disposed && requestId === operatorRequestId) operatorLoading.value = false
  }
}
async function loadAttendance() {
  if (disposed) return
  const requestId = ++attendanceRequestId
  attendanceLoading.value = true
  try {
    const res = await getAttendanceListAPI()
    if (!disposed && requestId === attendanceRequestId) attendanceList.value = res.data || []
  } catch (error: unknown) {
    if (!disposed && requestId === attendanceRequestId) {
      console.error('Failed to load attendance:', error)
      ElMessage.error(t('mes.labor.loadFailed'))
    }
  } finally {
    if (!disposed && requestId === attendanceRequestId) attendanceLoading.value = false
  }
}
async function loadTimeRecords() {
  if (disposed) return
  const requestId = ++timeRecordRequestId
  timeRecordLoading.value = true
  try {
    const params: { operatorId?: number; status?: TimeRecord['status'] } = {}
    if (timeRecordQuery.value.operatorId) {
      const operatorId = Number(timeRecordQuery.value.operatorId)
      if (Number.isSafeInteger(operatorId) && operatorId > 0) params.operatorId = operatorId
    }
    if (timeRecordQuery.value.status) params.status = timeRecordQuery.value.status
    const res = await getTimeRecordListAPI(params)
    if (!disposed && requestId === timeRecordRequestId) timeRecordList.value = res.data || []
  } catch (error: unknown) {
    if (!disposed && requestId === timeRecordRequestId) {
      console.error('Failed to load time records:', error)
      ElMessage.error(t('mes.labor.loadFailed'))
    }
  } finally {
    if (!disposed && requestId === timeRecordRequestId) timeRecordLoading.value = false
  }
}
async function loadAssignments() {
  if (disposed) return
  const requestId = ++assignmentRequestId
  assignmentLoading.value = true
  try {
    const res = await getAssignmentListAPI()
    if (!disposed && requestId === assignmentRequestId) assignmentList.value = res.data || []
  } catch (error: unknown) {
    if (!disposed && requestId === assignmentRequestId) {
      console.error('Failed to load work center assignments:', error)
      ElMessage.error(t('mes.labor.loadFailed'))
    }
  } finally {
    if (!disposed && requestId === assignmentRequestId) assignmentLoading.value = false
  }
}

function getRequiredId(id?: number): number | null {
  if (!Number.isSafeInteger(id) || !id || id <= 0) {
    ElMessage.error(t('common.operationFailed'))
    return null
  }
  return id
}

function handleFilter() { loadOperators() }
function handleCreate() { router.push({ name: 'laborForm' }) }
function handleView(row: Operator) { const id = getRequiredId(row.id); if (id) router.push({ name: 'laborDetail', query: { id } }) }
function handleEdit(row: Operator) { const id = getRequiredId(row.id); if (id) router.push({ name: 'laborForm', query: { id } }) }
async function handleDelete(row: Operator) {
  const id = getRequiredId(row.id)
  if (!id) return
  try {
    await ElMessageBox.confirm(t('mes.labor.confirmDelete'), t('common.warning'),
      { confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning' })
    await deleteOperatorAPI(id)
    ElMessage.success(t('common.deleteSuccess'))
    loadOperators()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to delete operator:', error)
      ElMessage.error(t('mes.labor.deleteFailed'))
    }
  }
}

async function handleClockIn() {
  try {
    const { value: oid } = await ElMessageBox.prompt(t('mes.labor.operatorIdPrompt'), t('mes.labor.clockIn'),
      { inputPattern: /^[1-9]\d*$/, inputErrorMessage: t('mes.labor.operatorIdInvalid') })
    const operatorId = Number(oid)
    if (!Number.isSafeInteger(operatorId) || operatorId <= 0) return
    await clockInAPI(operatorId)
    ElMessage.success(t('mes.labor.clockInSuccess'))
    loadAttendance()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to clock in operator:', error)
      ElMessage.error(t('mes.labor.clockInFailed'))
    }
  }
}
async function handleClockOut() {
  try {
    const { value: oid } = await ElMessageBox.prompt(t('mes.labor.operatorIdPrompt'), t('mes.labor.clockOut'),
      { inputPattern: /^[1-9]\d*$/, inputErrorMessage: t('mes.labor.operatorIdInvalid') })
    const operatorId = Number(oid)
    if (!Number.isSafeInteger(operatorId) || operatorId <= 0) return
    await clockOutAPI(operatorId)
    ElMessage.success(t('mes.labor.clockOutSuccess'))
    loadAttendance()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to clock out operator:', error)
      ElMessage.error(t('mes.labor.clockOutFailed'))
    }
  }
}

async function handleEndRecord(row: TimeRecord) {
  const id = getRequiredId(row.id)
  if (!id) return
  try {
    await endTimeRecordAPI(id)
    ElMessage.success(t('mes.labor.endSuccess'))
    loadTimeRecords()
  } catch (error: unknown) {
    console.error('Failed to end time record:', error)
    ElMessage.error(t('mes.labor.endRecordFailed'))
  }
}
async function handleSubmitRecord(row: TimeRecord) {
  const id = getRequiredId(row.id)
  if (!id) return
  try {
    await submitTimeRecordAPI(id)
    ElMessage.success(t('mes.labor.submitSuccess'))
    loadTimeRecords()
  } catch (error: unknown) {
    console.error('Failed to submit time record:', error)
    ElMessage.error(t('mes.labor.submitRecordFailed'))
  }
}
async function handleApproveRecord(row: TimeRecord) {
  const id = getRequiredId(row.id)
  if (!id) return
  try {
    const { value } = await ElMessageBox.prompt(t('mes.labor.approvedByPrompt'), t('mes.labor.approve'),
      { inputPattern: /.+/, inputErrorMessage: t('mes.labor.approvedByRequired') })
    await approveTimeRecordAPI(id, value)
    ElMessage.success(t('mes.labor.approveSuccess'))
    loadTimeRecords()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to approve time record:', error)
      ElMessage.error(t('mes.labor.approveFailed'))
    }
  }
}
async function handleRejectRecord(row: TimeRecord) {
  const id = getRequiredId(row.id)
  if (!id) return
  try {
    const { value } = await ElMessageBox.prompt(t('mes.labor.approvedByPrompt'), t('mes.labor.reject'),
      { inputPattern: /.+/, inputErrorMessage: t('mes.labor.approvedByRequired') })
    await rejectTimeRecordAPI(id, value)
    ElMessage.success(t('mes.labor.rejectSuccess'))
    loadTimeRecords()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to reject time record:', error)
      ElMessage.error(t('mes.labor.rejectFailed'))
    }
  }
}
async function handleDeleteRecord(row: TimeRecord) {
  const id = getRequiredId(row.id)
  if (!id) return
  try {
    await ElMessageBox.confirm(t('mes.labor.confirmDeleteRecord'), t('common.warning'),
      { confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning' })
    await deleteTimeRecordAPI(id)
    ElMessage.success(t('common.deleteSuccess'))
    loadTimeRecords()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to delete time record:', error)
      ElMessage.error(t('mes.labor.deleteRecordFailed'))
    }
  }
}

async function handleEndAssignment(row: WorkCenterAssignment) {
  const id = getRequiredId(row.id)
  if (!id) return
  try {
    await ElMessageBox.confirm(t('mes.labor.confirmEndAssignment'), t('common.warning'),
      { confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning' })
    await endAssignmentAPI(id)
    ElMessage.success(t('mes.labor.endAssignmentSuccess'))
    loadAssignments()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to end work center assignment:', error)
      ElMessage.error(t('mes.labor.endAssignmentFailed'))
    }
  }
}

async function submitAssignment() {
  if (!Number.isSafeInteger(assignForm.value.operatorId) || assignForm.value.operatorId <= 0 || !assignForm.value.workCenterId.trim()) {
    ElMessage.warning(t('mes.labor.operatorIdInvalid'))
    return
  }
  assignSubmitting.value = true
  try {
    await createAssignmentAPI(assignForm.value)
    ElMessage.success(t('mes.labor.createAssignmentSuccess'))
    showAssignDialog.value = false
    loadAssignments()
  } catch (error: unknown) {
    console.error('Failed to create work center assignment:', error)
    ElMessage.error(t('common.submitFailed'))
  } finally {
    assignSubmitting.value = false
  }
}

onMounted(() => {
  loadOperators()
  loadAttendance()
  loadTimeRecords()
  loadAssignments()
})

onBeforeUnmount(() => {
  disposed = true
  operatorRequestId += 1
  attendanceRequestId += 1
  timeRecordRequestId += 1
  assignmentRequestId += 1
})
</script>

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
