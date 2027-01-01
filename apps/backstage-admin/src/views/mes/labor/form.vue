<template>
  <div class="app-container">
    <el-form ref="formRef" :model="form" :rules="rules" label-width="120px">
      <el-card class="box-card">
        <template #header><span>{{ isEdit ? t('mes.labor.edit') : t('mes.labor.create') }}</span></template>
        <el-row :gutter="20">
          <el-col :xs="24" :sm="12" :span="12">
            <el-form-item :label="t('mes.labor.operatorCode')" prop="operatorCode">
              <el-input v-model="form.operatorCode" :disabled="isEdit" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :sm="12" :span="12">
            <el-form-item :label="t('mes.labor.operatorName')" prop="operatorName">
              <el-input v-model="form.operatorName" />
            </el-form-item>
          </el-col>
        </el-row>
        <el-row :gutter="20">
          <el-col :xs="24" :sm="12" :span="12">
            <el-form-item :label="t('mes.labor.department')" prop="department">
              <el-input v-model="form.department" />
            </el-form-item>
          </el-col>
          <el-col :xs="24" :sm="12" :span="12">
            <el-form-item :label="t('mes.labor.shiftGroup')" prop="shiftGroup">
              <el-select v-model="form.shiftGroup" style="width: 100%">
                <el-option label="A" value="A" /><el-option label="B" value="B" />
                <el-option label="C" value="C" /><el-option label="D" value="D" />
              </el-select>
            </el-form-item>
          </el-col>
        </el-row>
      </el-card>
      <div style="margin-top: 20px; text-align: center;">
        <el-button @click="handleCancel">{{ t('common.cancel') }}</el-button>
        <el-button type="primary" :loading="submitting" @click="handleSubmit">{{ t('common.confirm') }}</el-button>
      </div>
    </el-form>
  </div>
</template>

<script setup lang="ts">
import { ElMessage } from 'element-plus'
import type { FormInstance } from 'element-plus'
import { ref, computed, onMounted, onBeforeUnmount } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter, useRoute } from 'vue-router'
import { createOperatorAPI, getOperatorByIdAPI, updateOperatorAPI } from '@/apis/labor'

const { t } = useI18n()
const router = useRouter()
const route = useRoute()
const isEdit = computed(() => !!route.query.id)
const submitting = ref(false)
const formRef = ref<FormInstance>()
let disposed = false
let loadRequestId = 0
const form = ref({ operatorCode: '', operatorName: '', department: 'Production', shiftGroup: 'A' })
const rules = {
  operatorCode: [{ required: true, message: () => t('mes.labor.operatorCodeRequired'), trigger: 'blur' }],
  operatorName: [{ required: true, message: () => t('mes.labor.operatorNameRequired'), trigger: 'blur' }],
}

async function load(id: number) {
  const requestId = ++loadRequestId
  try {
    const res = await getOperatorByIdAPI(id)
    if (disposed || requestId !== loadRequestId) return
    form.value.operatorCode = res.data.operatorCode
    form.value.operatorName = res.data.operatorName
    form.value.department = res.data.department || 'Production'
    form.value.shiftGroup = res.data.shiftGroup || 'A'
  } catch (error: unknown) {
    if (!disposed && requestId === loadRequestId) {
      console.error('Failed to load operator:', error)
      ElMessage.error(t('mes.labor.loadFailed'))
    }
  }
}
function getOperatorId() {
  const routeId = Array.isArray(route.query.id) ? route.query.id[0] : route.query.id
  const id = typeof routeId === 'string' && /^\d+$/.test(routeId) ? Number(routeId) : NaN
  return Number.isSafeInteger(id) && id > 0 ? id : null
}

async function persistOperator(): Promise<boolean> {
  if (!isEdit.value) {
    await createOperatorAPI(form.value)
    ElMessage.success(t('mes.labor.createSuccess'))
    return true
  }
  const id = getOperatorId()
  if (!id) {
    ElMessage.error(t('mes.labor.loadFailed'))
    return false
  }
  await updateOperatorAPI(id, {
    operatorName: form.value.operatorName,
    department: form.value.department,
    shiftGroup: form.value.shiftGroup
  })
  ElMessage.success(t('common.updateSuccess'))
  return true
}

async function handleSubmit() {
  const valid = await formRef.value.validate().catch(() => false)
  if (!valid) return
  submitting.value = true
  try {
    if (await persistOperator()) router.push({ name: 'labor' })
  } catch (error: unknown) {
    console.error('Failed to save operator:', error)
    ElMessage.error(t('mes.labor.submitFailed'))
  } finally {
    submitting.value = false
  }
}
function handleCancel() { router.push({ name: 'labor' }) }

onMounted(() => {
  if (!isEdit.value) return
  const routeId = Array.isArray(route.query.id) ? route.query.id[0] : route.query.id
  const id = typeof routeId === 'string' && /^\d+$/.test(routeId) ? Number(routeId) : NaN
  if (!Number.isSafeInteger(id) || id <= 0) {
    ElMessage.error(t('mes.labor.loadFailed'))
    handleCancel()
    return
  }
  void load(id)
})

onBeforeUnmount(() => {
  disposed = true
  loadRequestId += 1
})
</script>
