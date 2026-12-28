<script setup lang="ts">
import { useI18n } from 'vue-i18n'
import { Plus, Refresh } from '@element-plus/icons-vue'
import type { Department, Employee } from '@/apis/hrm'
import { useHrm } from './useHrm'

const { t } = useI18n()

const {
  activeTab,
  deptList,
  deptTree,
  deptLoading,
  deptDialogVisible,
  deptDialogLoading,
  isDeptEdit,
  deptFormData,
  empList,
  empLoading,
  empDialogVisible,
  empDialogLoading,
  isEmpEdit,
  selectedDeptId,
  empFormData,
  statusOptions,
  genderOptions,
  employeeStatusOptions,
  employeeTypeOptions,
  loadDepartmentTree,
  loadEmployees,
  handleAddDepartment,
  handleEditDepartment,
  handleDeleteDepartment,
  handleSubmitDepartment,
  handleAddEmployee,
  handleEditEmployee,
  handleDeleteEmployee,
  handleSubmitEmployee,
  handleDeptChange,
  getStatusType,
  getGenderLabel,
  getEmployeeStatusLabel,
  getEmployeeTypeLabel
} = useHrm()
</script>

<template>
  <div class="hrm-container">
    <el-tabs v-model="activeTab" type="border-card">
      <el-tab-pane :label="t('hrm.department')" name="department">
        <el-card class="search-card">
          <div class="toolbar">
            <el-button type="primary" :icon="Plus" @click="handleAddDepartment">{{ t('common.add') }}</el-button>
            <el-button :icon="Refresh" @click="loadDepartmentTree">{{ t('common.refresh') }}</el-button>
          </div>
        </el-card>

        <el-card class="table-card">
          <el-table v-loading="deptLoading" :data="deptTree" border stripe row-key="id" default-expand-all>
            <el-table-column prop="departmentCode" :label="t('hrm.departmentCode')" width="150" />
            <el-table-column prop="departmentName" :label="t('hrm.departmentName')" min-width="180" />
            <el-table-column prop="parentName" :label="t('hrm.parentDepartment')" width="150" />
            <el-table-column prop="level" :label="t('hrm.level')" width="80" />
            <el-table-column prop="leaderName" :label="t('hrm.leader')" width="120" />
            <el-table-column prop="phone" :label="t('hrm.phone')" width="130" />
            <el-table-column prop="email" :label="t('hrm.email')" width="180" />
            <el-table-column prop="status" :label="t('hrm.status')" width="100">
              <template #default="{ row }">
                <el-tag :type="getStatusType(row.status)">{{ row.status === 1 ? t('hrm.statusActive') : t('hrm.statusInactive') }}</el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="sort" :label="t('hrm.sortOrder')" width="80" />
            <el-table-column :label="t('common.actions')" width="150" fixed="right">
              <template #default="{ row }">
                <el-button link type="primary" size="small" @click="handleEditDepartment(row as Department)">{{ t('common.edit') }}</el-button>
                <el-button link type="danger" size="small" @click="handleDeleteDepartment(row as Department)">{{ t('common.delete') }}</el-button>
              </template>
            </el-table-column>
          </el-table>
        </el-card>

        <el-dialog v-model="deptDialogVisible" :title="isDeptEdit ? t('hrm.editDepartment') : t('hrm.addDepartment')" width="min(600px, calc(100vw - 32px))">
          <el-form v-loading="deptDialogLoading" :model="deptFormData" label-width="140px">
            <el-form-item :label="t('hrm.departmentCode')">
              <el-input v-model="deptFormData.departmentCode" :disabled="isDeptEdit" />
            </el-form-item>
            <el-form-item :label="t('hrm.departmentName')">
              <el-input v-model="deptFormData.departmentName" />
            </el-form-item>
            <el-form-item :label="t('hrm.parentDepartment')">
              <el-select v-model="deptFormData.parentId" clearable :placeholder="t('hrm.rootDepartment')">
                <el-option v-for="dept in deptList" :key="dept.id" :label="dept.departmentName" :value="dept.id!" />
              </el-select>
            </el-form-item>
            <el-form-item :label="t('hrm.level')">
              <el-input-number v-model="deptFormData.level" :min="1" :max="10" />
            </el-form-item>
            <el-form-item :label="t('hrm.leader')">
              <el-input v-model="deptFormData.leaderName" />
            </el-form-item>
            <el-form-item :label="t('hrm.phone')">
              <el-input v-model="deptFormData.phone" />
            </el-form-item>
            <el-form-item :label="t('hrm.email')">
              <el-input v-model="deptFormData.email" />
            </el-form-item>
            <el-form-item :label="t('hrm.status')">
              <el-select v-model="deptFormData.status">
                <el-option v-for="item in statusOptions" :key="item.value" :label="item.label" :value="item.value" />
              </el-select>
            </el-form-item>
            <el-form-item :label="t('hrm.sortOrder')">
              <el-input-number v-model="deptFormData.sort" :min="0" />
            </el-form-item>
            <el-form-item :label="t('hrm.remark')">
              <el-input v-model="deptFormData.remark" type="textarea" :rows="3" />
            </el-form-item>
          </el-form>
          <template #footer>
            <el-button @click="deptDialogVisible = false">{{ t('common.cancel') }}</el-button>
            <el-button type="primary" @click="handleSubmitDepartment">{{ t('common.submit') }}</el-button>
          </template>
        </el-dialog>
      </el-tab-pane>

      <el-tab-pane :label="t('hrm.employee')" name="employee">
        <el-card class="search-card">
          <el-form :inline="true" :model="{}" class="search-form">
            <el-form-item :label="t('hrm.department')">
              <el-select :model-value="selectedDeptId" @change="handleDeptChange" clearable :placeholder="t('hrm.allDepartments')">
                <el-option v-for="dept in deptList" :key="dept.id" :label="dept.departmentName" :value="dept.id!" />
              </el-select>
            </el-form-item>
            <el-form-item>
              <el-button type="primary" :icon="Refresh" @click="loadEmployees">{{ t('common.refresh') }}</el-button>
            </el-form-item>
          </el-form>
        </el-card>

        <el-card class="table-card">
          <div class="toolbar">
            <el-button type="primary" :icon="Plus" @click="handleAddEmployee">{{ t('common.add') }}</el-button>
          </div>

          <el-table v-loading="empLoading" :data="empList" border stripe>
            <el-table-column prop="employeeNo" :label="t('hrm.employeeNo')" width="120" />
            <el-table-column prop="name" :label="t('hrm.name')" width="100" />
            <el-table-column prop="gender" :label="t('hrm.gender')" width="80">
              <template #default="{ row }">
                {{ getGenderLabel(row.gender) }}
              </template>
            </el-table-column>
            <el-table-column prop="mobile" :label="t('hrm.mobile')" width="130" />
            <el-table-column prop="email" :label="t('hrm.email')" width="180" />
            <el-table-column prop="departmentName" :label="t('hrm.department')" width="120" />
            <el-table-column prop="positionName" :label="t('hrm.position')" width="120" />
            <el-table-column prop="employeeStatus" :label="t('hrm.status')" width="100">
              <template #default="{ row }">
                <el-tag :type="row.employeeStatus === 2 ? 'success' : (row.employeeStatus === 1 ? 'warning' : 'info')">
                  {{ getEmployeeStatusLabel(row.employeeStatus) }}
                </el-tag>
              </template>
            </el-table-column>
            <el-table-column prop="employeeType" :label="t('hrm.employeeType')" width="100">
              <template #default="{ row }">
                {{ getEmployeeTypeLabel(row.employeeType) }}
              </template>
            </el-table-column>
            <el-table-column prop="entryDate" :label="t('hrm.entryDate')" width="120" />
            <el-table-column :label="t('common.actions')" width="150" fixed="right">
              <template #default="{ row }">
                <el-button link type="primary" size="small" @click="handleEditEmployee(row as Employee)">{{ t('common.edit') }}</el-button>
                <el-button link type="danger" size="small" @click="handleDeleteEmployee(row as Employee)">{{ t('common.delete') }}</el-button>
              </template>
            </el-table-column>
          </el-table>
        </el-card>

        <el-dialog v-model="empDialogVisible" :title="isEmpEdit ? t('hrm.editEmployee') : t('hrm.addEmployee')" width="min(700px, calc(100vw - 32px))">
          <el-form v-loading="empDialogLoading" :model="empFormData" label-width="120px">
            <el-row :gutter="20">
              <el-col :xs="24" :md="12">
                <el-form-item :label="t('hrm.employeeNo')">
                  <el-input v-model="empFormData.employeeNo" :disabled="isEmpEdit" />
                </el-form-item>
              </el-col>
              <el-col :xs="24" :md="12">
                <el-form-item :label="t('hrm.name')">
                  <el-input v-model="empFormData.name" />
                </el-form-item>
              </el-col>
            </el-row>
            <el-row :gutter="20">
              <el-col :xs="24" :md="12">
                <el-form-item :label="t('hrm.gender')">
                  <el-select v-model="empFormData.gender">
                    <el-option v-for="item in genderOptions" :key="item.value" :label="item.label" :value="item.value" />
                  </el-select>
                </el-form-item>
              </el-col>
              <el-col :xs="24" :md="12">
                <el-form-item :label="t('hrm.birthday')">
                  <el-date-picker v-model="empFormData.birthday" type="date" value-format="YYYY-MM-DD" style="width: 100%" />
                </el-form-item>
              </el-col>
            </el-row>
            <el-row :gutter="20">
              <el-col :xs="24" :md="12">
                <el-form-item :label="t('hrm.mobile')">
                  <el-input v-model="empFormData.mobile" />
                </el-form-item>
              </el-col>
              <el-col :xs="24" :md="12">
                <el-form-item :label="t('hrm.email')">
                  <el-input v-model="empFormData.email" />
                </el-form-item>
              </el-col>
            </el-row>
            <el-row :gutter="20">
              <el-col :xs="24" :md="12">
                <el-form-item :label="t('hrm.idCard')">
                  <el-input v-model="empFormData.idCard" />
                </el-form-item>
              </el-col>
              <el-col :xs="24" :md="12">
                <el-form-item :label="t('hrm.department')">
                  <el-select v-model="empFormData.departmentId" @change="(val: number) => {
                    const dept = deptList.find(d => d.id === val)
                    if (dept) empFormData.departmentName = dept.departmentName
                  }">
                    <el-option v-for="dept in deptList" :key="dept.id" :label="dept.departmentName" :value="dept.id!" />
                  </el-select>
                </el-form-item>
              </el-col>
            </el-row>
            <el-row :gutter="20">
              <el-col :xs="24" :md="12">
                <el-form-item :label="t('hrm.position')">
                  <el-input v-model="empFormData.positionName" />
                </el-form-item>
              </el-col>
              <el-col :xs="24" :md="12">
                <el-form-item :label="t('hrm.status')">
                  <el-select v-model="empFormData.employeeStatus">
                    <el-option v-for="item in employeeStatusOptions" :key="item.value" :label="item.label" :value="item.value" />
                  </el-select>
                </el-form-item>
              </el-col>
            </el-row>
            <el-row :gutter="20">
              <el-col :xs="24" :md="12">
                <el-form-item :label="t('hrm.employeeType')">
                  <el-select v-model="empFormData.employeeType">
                    <el-option v-for="item in employeeTypeOptions" :key="item.value" :label="item.label" :value="item.value" />
                  </el-select>
                </el-form-item>
              </el-col>
              <el-col :xs="24" :md="12">
                <el-form-item :label="t('hrm.entryDate')">
                  <el-date-picker v-model="empFormData.entryDate" type="date" value-format="YYYY-MM-DD" style="width: 100%" />
                </el-form-item>
              </el-col>
            </el-row>
            <el-row :gutter="20">
              <el-col :xs="24" :md="12">
                <el-form-item :label="t('hrm.contractStart')">
                  <el-date-picker v-model="empFormData.contractStartDate" type="date" value-format="YYYY-MM-DD" style="width: 100%" />
                </el-form-item>
              </el-col>
              <el-col :xs="24" :md="12">
                <el-form-item :label="t('hrm.contractEnd')">
                  <el-date-picker v-model="empFormData.contractEndDate" type="date" value-format="YYYY-MM-DD" style="width: 100%" />
                </el-form-item>
              </el-col>
            </el-row>
            <el-row :gutter="20">
              <el-col :xs="24" :md="12">
                <el-form-item :label="t('hrm.baseSalary')">
                  <el-input-number v-model="empFormData.baseSalary" :min="0" :precision="2" style="width: 100%" />
                </el-form-item>
              </el-col>
              <el-col :xs="24" :md="12">
                <el-form-item :label="t('hrm.bankName')">
                  <el-input v-model="empFormData.bankName" />
                </el-form-item>
              </el-col>
            </el-row>
            <el-row :gutter="20">
              <el-col :xs="24" :md="12">
                <el-form-item :label="t('hrm.bankAccount')">
                  <el-input v-model="empFormData.bankAccount" />
                </el-form-item>
              </el-col>
              <el-col :xs="24" :md="12">
                <el-form-item :label="t('hrm.address')">
                  <el-input v-model="empFormData.address" />
                </el-form-item>
              </el-col>
            </el-row>
            <el-row :gutter="20">
              <el-col :xs="24" :md="12">
                <el-form-item :label="t('hrm.emergencyContact')">
                  <el-input v-model="empFormData.emergencyContact" />
                </el-form-item>
              </el-col>
              <el-col :xs="24" :md="12">
                <el-form-item :label="t('hrm.emergencyPhone')">
                  <el-input v-model="empFormData.emergencyPhone" />
                </el-form-item>
              </el-col>
            </el-row>
            <el-form-item :label="t('hrm.remark')">
              <el-input v-model="empFormData.remark" type="textarea" :rows="2" />
            </el-form-item>
          </el-form>
          <template #footer>
            <el-button @click="empDialogVisible = false">{{ t('common.cancel') }}</el-button>
            <el-button type="primary" @click="handleSubmitEmployee">{{ t('common.submit') }}</el-button>
          </template>
        </el-dialog>
      </el-tab-pane>
    </el-tabs>
  </div>
</template>

<style scoped>
.hrm-container {
  padding: 20px;
}

.search-card {
  margin-bottom: 20px;
}

.table-card {
  margin-bottom: 20px;
}

.toolbar {
  display: flex;
  gap: 10px;
  margin-bottom: 15px;
}

.search-form {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
}
</style>