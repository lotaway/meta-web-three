<template>
  <div class="cs-quick-reply">
    <el-card>
      <template #header>
        <div class="card-header">
          <span>{{ t('cs.dashboard.quickReply') }}</span>
          <el-button type="primary" size="small" @click="openDialog">{{ t('common.add') }}</el-button>
        </div>
      </template>
      <el-table v-loading="listLoading" :data="list" border stripe>
        <el-table-column prop="id" :label="t('common.id')" width="60" />
        <el-table-column prop="title" :label="t('cs.quickReplyManagement.title')" />
        <el-table-column prop="content" :label="t('cs.quickReplyManagement.content')" show-overflow-tooltip />
        <el-table-column prop="msgType" :label="t('cs.quickReplyManagement.type')" width="100" />
        <el-table-column prop="sort" :label="t('cs.quickReplyManagement.sort')" width="70" />
        <el-table-column prop="createTime" :label="t('cs.quickReplyManagement.createTime')" width="170" />
        <el-table-column :label="t('cs.quickReplyManagement.actions')" width="100">
          <template #default="{ row }">
            <el-button size="small" type="danger" @click="handleDelete(row.id)">{{ t('common.delete') }}</el-button>
          </template>
        </el-table-column>
      </el-table>
    </el-card>
    <el-dialog v-model="showDialog"  :title="t('cs.quickReplyManagement.addTitle')" width="min(500px, calc(100vw - 32px))">
      <el-form ref="formRef" :model="form" :rules="rules" label-width="100px">
        <el-form-item  :label="t('cs.quickReplyManagement.groupId')"><el-input v-model.number="form.groupId" type="number" /></el-form-item>
        <el-form-item  :label="t('cs.quickReplyManagement.title')"><el-input v-model="form.title" /></el-form-item>
        <el-form-item  :label="t('cs.quickReplyManagement.content')"><el-input v-model="form.content" type="textarea" :rows="4" /></el-form-item>
        <el-form-item  :label="t('cs.quickReplyManagement.type')">
          <el-select v-model="form.msgType">
            <el-option :label="t('cs.quickReplyManagement.text')" value="TEXT" />
            <el-option :label="t('cs.quickReplyManagement.image')" value="IMAGE" />
          </el-select>
        </el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="showDialog = false">{{ t('common.cancel') }}</el-button>
        <el-button type="primary"  :loading="submitLoading" @click="handleCreate">{{ t('common.confirm') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { getQuickReplyListAPI, createQuickReplyAPI, deleteQuickReplyAPI } from '@/apis/cs'
import type { QuickReply } from '@/apis/cs'
import { ElMessage, ElMessageBox, type FormInstance, type FormRules } from 'element-plus'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

const list = ref<QuickReply[]>([])
const listLoading = ref(false)
const showDialog = ref(false)
const submitLoading = ref(false)
const formRef = ref<FormInstance>()
const form = ref<QuickReply>({ id: null, groupId: null, title: '', content: '', msgType: 'TEXT', sort: 0, createTime: '' })
const rules = computed<FormRules>(() => ({
  title: [{ required: true, message: t('cs.quickReplyManagement.titleRequired'), trigger: 'blur' }],
  content: [{ required: true, message: t('cs.quickReplyManagement.contentRequired'), trigger: 'blur' }],
  msgType: [{ required: true, message: t('cs.quickReplyManagement.typeRequired'), trigger: 'change' }]
}))
let disposed = false
let loadRequestId = 0

onBeforeUnmount(() => {
  disposed = true
  loadRequestId += 1
})

const resetForm = () => {
  form.value = { id: null, groupId: null, title: '', content: '', msgType: 'TEXT', sort: 0, createTime: '' }
  formRef.value?.clearValidate()
}

const openDialog = () => {
  resetForm()
  showDialog.value = true
}

const load = async () => {
  const requestId = ++loadRequestId
  listLoading.value = true
  try {
    const res = await getQuickReplyListAPI()
    if (disposed || requestId !== loadRequestId) return
    list.value = res.data || []
  } catch (error: unknown) {
    if (disposed || requestId !== loadRequestId) return
    console.error('Failed to load quick replies:', error)
    ElMessage.error(t('cs.quickReplyManagement.loadFailed'))
  } finally {
    if (!disposed && requestId === loadRequestId) listLoading.value = false
  }
}

const handleCreate = async () => {
  if (submitLoading.value || !formRef.value) return
  try {
    await formRef.value.validate()
  } catch {
    return
  }
  const groupId = form.value.groupId
  if (groupId !== null && (!Number.isSafeInteger(groupId) || groupId <= 0)) {
    ElMessage.warning(t('cs.quickReplyManagement.invalidGroupId'))
    return
  }
  if (!Number.isSafeInteger(form.value.sort) || form.value.sort < 0) {
    ElMessage.warning(t('cs.quickReplyManagement.invalidSort'))
    return
  }
  submitLoading.value = true
  try {
    await createQuickReplyAPI(form.value)
    if (disposed) return
    ElMessage.success(t('common.createSuccess'))
    showDialog.value = false
    resetForm()
    await load()
  } catch (error: unknown) {
    console.error('Failed to create quick reply:', error)
    ElMessage.error(t('cs.quickReplyManagement.createFailed'))
  } finally {
    submitLoading.value = false
  }
}

const handleDelete = async (id: number | null) => {
  if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) {
    ElMessage.warning(t('cs.quickReplyManagement.invalidId'))
    return
  }
  try {
    await ElMessageBox.confirm(t('cs.quickReplyManagement.confirmDelete'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to confirm quick reply deletion:', error)
      ElMessage.error(t('cs.quickReplyManagement.deleteFailed'))
    }
    return
  }
  try {
    await deleteQuickReplyAPI(id)
    ElMessage.success(t('common.deleteSuccess'))
    await load()
  } catch (error: unknown) {
    console.error('Failed to delete quick reply:', error)
    ElMessage.error(t('cs.quickReplyManagement.deleteFailed'))
  }
}

onMounted(load)
</script>
