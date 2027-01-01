<template>
  <div class="app-container">
    <el-page-header :title="isEdit ? t('mes.productionTask.edit') : t('mes.productionTask.add')" @back="goBack">
      <template #content>
        <span class="text-lg">{{ isEdit ? t('mes.productionTask.edit') : t('mes.productionTask.add') }}</span>
      </template>
    </el-page-header>

    <el-card v-loading="loading" class="mt-4">
      <el-form ref="formRef" :model="form" :rules="rules" label-width="140px">
        <el-form-item :label="t('mes.productionTask.taskNo')" prop="taskNo">
          <el-input v-model="form.taskNo" :placeholder="t('mes.productionTask.taskNoPlaceholder')" />
        </el-form-item>
        <el-form-item :label="t('mes.productionTask.workOrderId')" prop="workOrderId">
          <el-input-number v-model="form.workOrderId" :min="1" />
        </el-form-item>
        <el-form-item :label="t('mes.productionTask.processCode')" prop="processCode">
          <el-input v-model="form.processCode" :placeholder="t('mes.productionTask.processCodePlaceholder')" />
        </el-form-item>
        <el-form-item :label="t('mes.productionTask.workstationId')" prop="workstationId">
          <el-input v-model="form.workstationId" :placeholder="t('mes.productionTask.workstationIdPlaceholder')" />
        </el-form-item>
        <el-form-item :label="t('mes.productionTask.quantity')" prop="quantity">
          <el-input-number v-model="form.quantity" :min="1" />
        </el-form-item>
        <el-form-item :label="t('mes.productionTask.operatorId')" prop="operatorId">
          <el-input v-model="form.operatorId" :placeholder="t('mes.productionTask.operatorIdPlaceholder')" />
        </el-form-item>
        <el-form-item>
          <el-button type="primary" @click="handleSubmit">{{ t('common.save') }}</el-button>
          <el-button @click="goBack">{{ t('common.cancel') }}</el-button>
        </el-form-item>
      </el-form>
    </el-card>
  </div>
</template>

<script setup lang="ts">
import { ElMessage, type FormInstance, type FormRules } from 'element-plus'
import { getErrorMessage } from '@/utils/errorBoundary'
import { ref, onMounted, onBeforeUnmount, computed } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter, useRoute } from 'vue-router'
import { 
  getTaskByIdAPI, 
  createTaskAPI, 
  updateTaskAPI,
  type CreateTaskRequest,
  type ProductionTask
} from '@/apis/productionTask'

const { t } = useI18n()
const router = useRouter()
const route = useRoute()

const formRef = ref<FormInstance>()
const loading = ref(false)
const isEdit = computed(() => !!route.query.id)
let disposed = false
let loadRequestId = 0

const form = ref<CreateTaskRequest>({
  taskNo: '',
  workOrderId: 0,
  processCode: '',
  workstationId: '',
  quantity: 1,
  operatorId: '',
})

const rules: FormRules = {
  taskNo: [
    { required: true, message: t('mes.productionTask.taskNoRequired'), trigger: 'blur' },
  ],
  workOrderId: [
    { required: true, message: t('mes.productionTask.workOrderIdRequired'), trigger: 'blur' },
  ],
  quantity: [
    { required: true, message: t('mes.productionTask.quantityRequired'), trigger: 'blur' },
  ],
}

const goBack = () => {
  router.back()
}

const toTaskForm = (task: ProductionTask): CreateTaskRequest => ({
  taskNo: task.taskNo,
  workOrderId: task.workOrderId,
  processCode: task.processCode || '',
  workstationId: task.workstationId || '',
  quantity: task.quantity,
  operatorId: task.operatorId || '',
})

const getRouteTaskId = () => {
  const routeId = Array.isArray(route.query.id) ? route.query.id[0] : route.query.id
  const id = typeof routeId === 'string' && /^\d+$/.test(routeId) ? Number(routeId) : NaN
  return Number.isSafeInteger(id) && id > 0 ? id : null
}

const loadTask = async () => {
  if (!isEdit.value) return
  const id = getRouteTaskId()
  if (!id) {
    ElMessage.error(t('mes.productionTask.loadFailed'))
    goBack()
    return
  }
  const requestId = ++loadRequestId
  loading.value = true
  try {
    const response = await getTaskByIdAPI(id)
    if (!disposed && requestId === loadRequestId && response.data) form.value = toTaskForm(response.data)
  } catch (error: unknown) {
    if (!disposed && requestId === loadRequestId) ElMessage.error(getErrorMessage(error, t('mes.productionTask.loadFailed')))
  } finally {
    if (!disposed && requestId === loadRequestId) loading.value = false
  }
}

const saveTask = async () => {
  if (isEdit.value) {
    const routeId = Array.isArray(route.query.id) ? route.query.id[0] : route.query.id
    const id = typeof routeId === 'string' && /^\d+$/.test(routeId) ? Number(routeId) : NaN
    if (!Number.isSafeInteger(id) || id <= 0) throw new Error(t('mes.productionTask.loadFailed'))
    await updateTaskAPI(id, form.value)
    return t('mes.productionTask.updateSuccess')
  }
  await createTaskAPI(form.value)
  return t('mes.productionTask.createSuccess')
}

const handleSubmit = async () => {
  if (!formRef.value) return
  await formRef.value.validate(async (valid) => {
    if (!valid) return
    loading.value = true
    try {
      ElMessage.success(await saveTask())
      router.back()
    } catch (error: unknown) {
      ElMessage.error(getErrorMessage(error, t('mes.productionTask.submitFailed')))
    } finally {
      loading.value = false
    }
  })
}

onMounted(() => {
  loadTask()
})

onBeforeUnmount(() => {
  disposed = true
  loadRequestId += 1
})
</script>

<style scoped>
.mt-4 {
  margin-top: 16px;
}
.text-lg {
  font-size: 18px;
}
</style>
