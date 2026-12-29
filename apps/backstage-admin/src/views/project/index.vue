<template>
  <div class="project-container">
    <div class="header">
      <h2>{{ t('project.management') }}</h2>
      <el-button type="primary" @click="handleCreate">{{ t('project.create') }}</el-button>
    </div>

    <el-form :inline="true" :model="queryParams" class="search-form">
      <el-form-item :label="t('project.keyword')">
        <el-input v-model="queryParams.keyword" :placeholder="t('project.codeName')" clearable />
      </el-form-item>
      <el-form-item :label="t('mes.processRoute.status')">
        <el-select v-model="queryParams.status" :placeholder="t('common.selectPlaceholder')" clearable>
          <el-option :label="t('mes.processRoute.statusDraft')" value="DRAFT" />
          <el-option :label="t('mes.productionTask.statusIN_PROGRESS')" value="ACTIVE" />
          <el-option :label="t('mes.workOrder.statusPAUSED')" value="SUSPENDED" />
          <el-option :label="t('mes.equipment.maintenancePlan.statusCompleted')" value="COMPLETED" />
          <el-option :label="t('mes.productionTask.statusCANCELLED')" value="CANCELLED" />
        </el-select>
      </el-form-item>
      <el-form-item>
        <el-button type="primary" @click="handleQuery">{{ t('common.query') }}</el-button>
        <el-button @click="handleReset">{{ t('common.reset') }}</el-button>
      </el-form-item>
    </el-form>

    <el-table :data="projectList" border v-loading="loading">
      <el-table-column prop="projectCode" :label="t('project.code')" width="120" />
      <el-table-column prop="projectName" :label="t('project.name')" min-width="150" />
      <el-table-column prop="departmentName" :label="t('project.department')" width="120" />
      <el-table-column prop="managerName" :label="t('project.manager')" width="100" />
      <el-table-column prop="budgetAmount" :label="t('project.budget')" width="120" />
      <el-table-column prop="usedAmount" :label="t('project.used')" width="120" />
      <el-table-column prop="progress" :label="t('project.progress')" width="100">
        <template #default="{ row }">
          <el-progress :percentage="row.progress" :stroke-width="10" />
        </template>
      </el-table-column>
      <el-table-column prop="status" :label="t('project.status')" width="100">
        <template #default="{ row }">
          <el-tag :type="getStatusType(row.status)">{{ getStatusText(row.status) }}</el-tag>
        </template>
      </el-table-column>
      <el-table-column prop="startDate" :label="t('project.startDate')" width="120" />
      <el-table-column prop="endDate" :label="t('project.endDate')" width="120" />
      <el-table-column :label="t('project.actions')" width="200" fixed="right">
        <template #default="{ row }">
          <el-button link type="primary" @click="handleView(row as Project)">{{ t('product.view') }}</el-button>
          <el-button link type="primary" @click="handleEdit(row as Project)">{{ t('common.edit') }}</el-button>
          <el-button link type="danger" @click="handleDelete(row as Project)">{{ t('common.delete') }}</el-button>
        </template>
      </el-table-column>
    </el-table>

    <el-pagination
      v-model:current-page="queryParams.pageNum"
      v-model:page-size="queryParams.pageSize"
      :total="total"
      :page-sizes="[10, 20, 50, 100]"
      layout="total, sizes, prev, pager, next, jumper"
      @size-change="getList"
      @current-change="getList"
    />

    <el-dialog v-model="dialogVisible" :title="dialogTitle" width="min(600px, calc(100vw - 32px))">
      <el-form :model="form" :rules="rules" ref="formRef" label-width="100px">
        <el-form-item :label="t('project.code')" prop="projectCode">
          <el-input v-model="form.projectCode" :disabled="isEdit" />
        </el-form-item>
        <el-form-item :label="t('project.name')" prop="projectName">
          <el-input v-model="form.projectName" />
        </el-form-item>
        <el-form-item :label="t('project.department')" prop="departmentName">
          <el-input v-model="form.departmentName" />
        </el-form-item>
        <el-form-item :label="t('project.manager')" prop="managerName">
          <el-input v-model="form.managerName" />
        </el-form-item>
        <el-form-item :label="t('project.budget')" prop="budgetAmount">
          <el-input-number v-model="form.budgetAmount" :min="0" :precision="2" />
        </el-form-item>
        <el-form-item :label="t('project.startDate')" prop="startDate">
          <el-date-picker v-model="form.startDate" type="date" value-format="YYYY-MM-DD" />
        </el-form-item>
        <el-form-item :label="t('project.endDate')" prop="endDate">
          <el-date-picker v-model="form.endDate" type="date" value-format="YYYY-MM-DD" />
        </el-form-item>
        <el-form-item :label="t('project.description')" prop="description">
          <el-input v-model="form.description" type="textarea" :rows="3" />
        </el-form-item>
        <el-form-item :label="t('project.remark')" prop="remark">
          <el-input v-model="form.remark" type="textarea" :rows="2" />
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="dialogVisible = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" @click="submitForm">{{ t('common.confirm') }}</el-button>
      </template>
    </el-dialog>

    <el-dialog v-model="viewDialogVisible" :title="t('project.detail')" width="680px">
      <el-descriptions v-if="viewProject" :column="2" border>
        <el-descriptions-item :label="t('project.code')">{{ viewProject.projectCode }}</el-descriptions-item>
        <el-descriptions-item :label="t('project.name')">{{ viewProject.projectName }}</el-descriptions-item>
        <el-descriptions-item :label="t('project.status')">{{ getStatusText(viewProject.status) }}</el-descriptions-item>
        <el-descriptions-item :label="t('project.department')">{{ viewProject.departmentName }}</el-descriptions-item>
        <el-descriptions-item :label="t('project.manager')">{{ viewProject.managerName }}</el-descriptions-item>
        <el-descriptions-item :label="t('project.budget')">{{ viewProject.budgetAmount }} {{ viewProject.currency }}</el-descriptions-item>
        <el-descriptions-item :label="t('project.used')">{{ viewProject.usedAmount }} {{ viewProject.currency }}</el-descriptions-item>
        <el-descriptions-item :label="t('project.progress')">{{ viewProject.progress }}%</el-descriptions-item>
        <el-descriptions-item :label="t('project.startDate')">{{ viewProject.startDate }}</el-descriptions-item>
        <el-descriptions-item :label="t('project.endDate')">{{ viewProject.endDate }}</el-descriptions-item>
        <el-descriptions-item :label="t('project.creator')">{{ viewProject.creatorName }}</el-descriptions-item>
        <el-descriptions-item :label="t('project.createdAt')">{{ viewProject.createdAt }}</el-descriptions-item>
        <el-descriptions-item :label="t('project.updatedAt')">{{ viewProject.updatedAt }}</el-descriptions-item>
        <el-descriptions-item :label="t('project.description')" :span="2">{{ viewProject.description }}</el-descriptions-item>
        <el-descriptions-item :label="t('project.remark')" :span="2">{{ viewProject.remark }}</el-descriptions-item>
      </el-descriptions>
      <el-empty v-else :description="t('project.loadingDetail')" />
      <template #footer>
        <el-button @click="viewDialogVisible = false">{{ t('common.close') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<script setup lang="ts">
import { ref, reactive, computed, onMounted, onBeforeUnmount } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import type { FormInstance } from 'element-plus'
import { getProjectList, getProjectById, createProject, updateProject, deleteProject } from '@/apis/project'
import type { Project, ProjectCreateCommand, ProjectUpdateCommand } from '@/apis/project'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

const loading = ref(false)
const projectList = ref<Project[]>([])
const total = ref(0)
const dialogVisible = ref(false)
const viewDialogVisible = ref(false)
const viewProject = ref<Project>()
const dialogTitle = ref('')
const isEdit = ref(false)
const formRef = ref<FormInstance>()
let disposed = false
let listRequestId = 0
let detailRequestId = 0

const queryParams = reactive({
  pageNum: 1,
  pageSize: 10,
  keyword: '',
  status: ''
})

const form = reactive<ProjectCreateCommand & { id?: number }>({
  projectCode: '',
  projectName: '',
  description: '',
  departmentId: 0,
  departmentName: '',
  managerId: 0,
  managerName: '',
  startDate: '',
  endDate: '',
  budgetAmount: 0,
  currency: 'CNY',
  remark: ''
})

const rules = computed(() => ({
  projectCode: [{ required: true, message: t('project.codeRequired'), trigger: 'blur' }],
  projectName: [{ required: true, message: t('project.nameRequired'), trigger: 'blur' }],
  departmentName: [{ required: true, message: t('project.departmentRequired'), trigger: 'blur' }],
  managerName: [{ required: true, message: t('project.managerRequired'), trigger: 'blur' }]
}))

const getStatusType = (status: string): 'success' | 'warning' | 'danger' | 'info' | 'primary' => {
  const map: Record<string, 'success' | 'warning' | 'danger' | 'info' | 'primary'> = {
    DRAFT: 'info',
    ACTIVE: 'success',
    SUSPENDED: 'warning',
    COMPLETED: 'primary',
    CANCELLED: 'danger'
  }
  return map[status] || 'info'
}

const getStatusText = (status: string) => {
  const map: Record<string, string> = {
    DRAFT: t('project.statusDraft'),
    ACTIVE: t('project.statusActive'),
    SUSPENDED: t('project.statusSuspended'),
    COMPLETED: t('project.statusCompleted'),
    CANCELLED: t('project.statusCancelled')
  }
  return map[status] || status
}

const applyProjectListResponse = (data: Awaited<ReturnType<typeof getProjectList>>['data']) => {
  if (data.code !== 200) {
    ElMessage.error(t('project.loadFailed'))
    return
  }
  projectList.value = data.data.list
  total.value = data.data.total
}

const reportProjectListFailure = (error: unknown) => {
  console.error('Failed to load projects:', error)
  ElMessage.error(t('project.loadFailed'))
}

const getList = async () => {
  if (disposed) return
  const requestId = ++listRequestId
  loading.value = true
  try {
    const response = await getProjectList({ ...queryParams })
    if (!disposed && requestId === listRequestId) applyProjectListResponse(response.data)
  } catch (error: unknown) {
    if (!disposed && requestId === listRequestId) reportProjectListFailure(error)
  } finally {
    if (!disposed && requestId === listRequestId) loading.value = false
  }
}

const handleQuery = () => {
  queryParams.pageNum = 1
  getList()
}

const handleReset = () => {
  queryParams.keyword = ''
  queryParams.status = ''
  handleQuery()
}

const handleCreate = () => {
  dialogTitle.value = t('project.create')
  isEdit.value = false
  Object.assign(form, {
    projectCode: '',
    projectName: '',
    description: '',
    departmentId: 0,
    departmentName: '',
    managerId: 0,
    managerName: '',
    startDate: '',
    endDate: '',
    budgetAmount: 0,
    currency: 'CNY',
    remark: ''
  })
  dialogVisible.value = true
}

const handleEdit = (row: Project) => {
  dialogTitle.value = t('project.edit')
  isEdit.value = true
  Object.assign(form, {
    id: row.id,
    projectCode: row.projectCode,
    projectName: row.projectName,
    description: row.description,
    departmentId: row.departmentId,
    departmentName: row.departmentName,
    managerId: row.managerId,
    managerName: row.managerName,
    startDate: row.startDate,
    endDate: row.endDate,
    budgetAmount: row.budgetAmount,
    remark: row.remark || ''
  })
  dialogVisible.value = true
}

const isCurrentProjectDetailRequest = (requestId: number) => !disposed && requestId === detailRequestId && viewDialogVisible.value

const reportProjectDetailFailure = (error: unknown) => {
  console.error('Failed to load project detail:', error)
  viewDialogVisible.value = false
  ElMessage.error(t('project.loadDetailFailed'))
}

const handleView = async (row: Project) => {
  const requestId = ++detailRequestId
  viewProject.value = undefined
  viewDialogVisible.value = true
  try {
    const response = await getProjectById(row.id)
    if (!isCurrentProjectDetailRequest(requestId)) return
    if (response.data.code !== 200 || !response.data.data) {
      reportProjectDetailFailure(new Error('Project detail response is invalid'))
      return
    }
    viewProject.value = response.data.data
  } catch (error: unknown) {
    if (isCurrentProjectDetailRequest(requestId)) reportProjectDetailFailure(error)
  }
}

const handleDelete = async (row: Project) => {
  try {
    await ElMessageBox.confirm(t('dialog.confirmDeleteProject'), t('dialog.title'), { type: 'warning' })
    const res = await deleteProject(row.id)
    if (res.data.code === 200) {
      ElMessage.success(t('common.deleteSuccess'))
      getList()
    } else {
      ElMessage.error(t('project.deleteFailed'))
    }
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to delete project:', error)
      ElMessage.error(t('project.deleteFailed'))
    }
  }
}

const applySubmitResult = (code: string | number, successKey: string) => {
  if (code !== 200) {
    ElMessage.error(t('project.submitFailed'))
    return
  }
  ElMessage.success(t(successKey))
  dialogVisible.value = false
  getList()
}

const validateProjectForm = async () => {
  if (!formRef.value) return false
  try {
    await formRef.value.validate()
    return true
  } catch {
    return false
  }
}

const buildProjectUpdateCommand = (): ProjectUpdateCommand | null => {
  if (!form.id) return null
  return {
    id: form.id,
    projectName: form.projectName,
    description: form.description,
    departmentId: form.departmentId,
    departmentName: form.departmentName,
    managerId: form.managerId,
    managerName: form.managerName,
    startDate: form.startDate,
    endDate: form.endDate,
    budgetAmount: form.budgetAmount,
    remark: form.remark
  }
}

const saveProjectForm = async () => {
  if (isEdit.value) {
    const command = buildProjectUpdateCommand()
    if (!command) return ElMessage.error(t('project.submitFailed'))
    const response = await updateProject(command)
    applySubmitResult(response.data.code, 'common.updateSuccess')
    return
  }
  const response = await createProject(form)
  applySubmitResult(response.data.code, 'common.createSuccess')
}

const submitForm = async () => {
  if (!await validateProjectForm()) return
  try {
    await saveProjectForm()
  } catch (error: unknown) {
    console.error('Failed to save project:', error)
    ElMessage.error(t('project.submitFailed'))
  }
}

onMounted(() => {
  getList()
})

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
  detailRequestId += 1
})
</script>

<style scoped>
.project-container {
  padding: 20px;
}
.header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 20px;
}
.search-form {
  margin-bottom: 20px;
}
</style>