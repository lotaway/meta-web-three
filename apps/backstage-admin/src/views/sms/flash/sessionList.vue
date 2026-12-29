<script setup lang="ts">
import { computed, ref, onMounted, onBeforeUnmount } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Tickets } from '@element-plus/icons-vue'
import { getFlashSessionListAPI, flashSessionUpdateStatusByIdAPI, flashSessionDeleteByIdAPI, flashSessionCreateAPI, flashSessionUpdateByIdAPI } from '@/apis/flashSession'
import type { SmsFlashPromotionSession } from '@/types/flash'
import { formatTime } from '@/utils/datetime'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()
const list = ref<SmsFlashPromotionSession[]>([])
const listLoading = ref(false)
let listRequestId = 0
let disposed = false
const getList = async () => {
  if (disposed) return
  const requestId = ++listRequestId
  listLoading.value = true
  try {
    const res = await getFlashSessionListAPI()
    if (disposed || requestId !== listRequestId) return
    list.value = res.data
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load flash session list:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}
onMounted(() => {
  getList()
})

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
})
const defaultFlashSession: SmsFlashPromotionSession = {
  name: '',
  status: 0
}
const flashSession = ref(Object.assign({}, defaultFlashSession))
const dialogVisible = ref(false)
const isEdit = ref(false)
const dialogLoading = ref(false)
const dialogTitle = computed(() => t(isEdit.value ? 'promotion.editSession' : 'promotion.addSession'))
const handleAdd = () => {
  dialogVisible.value = true
  isEdit.value = false
  flashSession.value = Object.assign({}, defaultFlashSession)
}
const handleStatusChange = async (index: number, row: SmsFlashPromotionSession) => {
  const sessionId = row.id
  if (typeof sessionId !== 'number' || !Number.isSafeInteger(sessionId) || sessionId <= 0) {
    ElMessage.error(t('message.operationFailed'))
    await getList()
    return
  }
  try {
    await ElMessageBox.confirm(t('dialog.confirmChangeStatus'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to confirm flash session status change:', error)
      ElMessage.error(t('message.operationFailed'))
    }
    await getList()
    return
  }
  try {
    await flashSessionUpdateStatusByIdAPI(sessionId, { status: row.status })
    ElMessage.success(t('message.modifySuccess'))
  } catch (error: unknown) {
    console.error('Failed to update flash session status:', error)
    ElMessage.error(t('message.modifyFailed'))
  } finally {
    await getList()
  }
}
const handleUpdate = (_index: number, row: SmsFlashPromotionSession) => {
  if (typeof row.id !== 'number' || !Number.isSafeInteger(row.id) || row.id <= 0) {
    ElMessage.warning(t('message.operationFailed'))
    return
  }
  dialogVisible.value = true
  isEdit.value = true
  flashSession.value = Object.assign({}, row)
  if (row.startTime) {
    flashSession.value.startTime = row.startTime
  }
  if (row.endTime) {
    flashSession.value.endTime = row.endTime
  }
}
const handleDelete = async (index: number, row: SmsFlashPromotionSession) => {
  const sessionId = row.id
  if (typeof sessionId !== 'number' || !Number.isSafeInteger(sessionId) || sessionId <= 0) {
    ElMessage.error(t('message.operationFailed'))
    return
  }
  try {
    await ElMessageBox.confirm(t('dialog.confirmDeleteTimeSlot'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to confirm flash session deletion:', error)
      ElMessage.error(t('message.deleteFailed'))
    }
    return
  }
  try {
    await flashSessionDeleteByIdAPI(sessionId)
    await getList()
    ElMessage.success(t('common.deleteSuccess'))
  } catch (error: unknown) {
    console.error('Failed to delete flash session:', error)
    ElMessage.error(t('message.deleteFailed'))
  }
}

const saveFlashSession = async () => {
  if (isEdit.value) {
    const sessionId = flashSession.value.id
    if (typeof sessionId !== 'number' || !Number.isSafeInteger(sessionId) || sessionId <= 0) throw new Error(t('message.operationFailed'))
    await flashSessionUpdateByIdAPI(sessionId, flashSession.value)
    return t('message.modifySuccess')
  }
  await flashSessionCreateAPI(flashSession.value)
  return t('message.operationSuccess')
}
const handleDialogConfirm = async () => {
  if (dialogLoading.value) return
  try {
    await ElMessageBox.confirm(t('dialog.confirmAction'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to confirm flash session save:', error)
      ElMessage.error(t('message.operationFailed'))
    }
    return
  }
  dialogLoading.value = true
  try {
    ElMessage.success(await saveFlashSession())
    dialogVisible.value = false
    await getList()
  } catch (error: unknown) {
    console.error('Failed to save flash session:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    dialogLoading.value = false
  }
}
</script>

<template>
  <div class="app-container">
    <el-card shadow="never" class="operate-container">
      <el-icon class="el-icon-middle">
        <Tickets />
      </el-icon>
      <span>{{ t('role.page.dataList') }}</span>
      <el-button class="btn-add" @click="handleAdd()">{{ t('common.add') }}</el-button>
    </el-card>
    <div class="table-container">
      <el-table ref="flashSessionTable" :data="list" style="width: 100%;" v-loading="listLoading" border>
        <el-table-column :label="t('common.id')" width="100" align="center">
          <template #default="scope">{{ scope.row.id }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.sessionName')" align="center">
          <template #default="scope">{{ scope.row.name }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.dailyStartTime')" align="center">
          <template #default="scope">{{ formatTime(scope.row.startTime) }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.dailyEndTime')" align="center">
          <template #default="scope">{{ formatTime(scope.row.endTime) }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.enabled')" align="center">
          <template #default="scope">
            <el-switch @change="handleStatusChange(scope.$index, scope.row as SmsFlashPromotionSession)" :active-value="1" :inactive-value="0"
              v-model="scope.row.status">
            </el-switch>
          </template>
        </el-table-column>
        <el-table-column  :label="t('common.actions')" width="180" align="center">
          <template #default="scope">
            <el-button size="small" type="primary" link @click="handleUpdate(scope.$index, scope.row as SmsFlashPromotionSession)">{{ t('common.edit') }}
            </el-button>
            <el-button size="small" type="primary" link @click="handleDelete(scope.$index, scope.row as SmsFlashPromotionSession)">{{ t('common.delete') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>
    </div>
    <el-dialog class="responsive-dialog" :title="dialogTitle" v-model="dialogVisible" width="min(640px, calc(100vw - 32px))">
      <el-form :model="flashSession" ref="flashSessionForm" label-width="150px">
        <el-form-item  :label="t('promotion.sessionName')">
          <el-input v-model="flashSession.name" style="width: 250px"></el-input>
        </el-form-item>
        <el-form-item  :label="t('promotion.dailyStartTime')">
          <el-time-picker v-model="flashSession.startTime"  :placeholder="t('promotion.selectTime')">
          </el-time-picker>
        </el-form-item>
        <el-form-item  :label="t('promotion.dailyEndTime')">
          <el-time-picker v-model="flashSession.endTime" :placeholder="t('promotion.selectTime')">
          </el-time-picker>
        </el-form-item>
        <el-form-item  :label="t('promotion.enabled')">
          <el-radio-group v-model="flashSession.status">
            <el-radio :label="1">{{ t('promotion.enabled') }}</el-radio>
            <el-radio :label="0">{{ t('promotion.disabled') }}</el-radio>
          </el-radio-group>
        </el-form-item>
      </el-form>
      <template #footer>
        <span class="dialog-footer">
          <el-button @click="dialogVisible = false">{{ t('common.cancel') }}</el-button>
          <el-button type="primary" @click="handleDialogConfirm()">{{ t('common.confirm') }}</el-button>
        </span>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.operate-container {
  margin-top: 0;
}
@media (max-width: 768px) {
  :deep(.responsive-dialog .el-form-item) {
    display: flex;
    flex-direction: column;
    align-items: stretch;
  }

  :deep(.responsive-dialog .el-form-item__label) {
    width: 100% !important;
    text-align: left;
  }

  :deep(.responsive-dialog .el-form-item__content) {
    width: 100%;
    margin-left: 0 !important;
  }

  :deep(.responsive-dialog .el-input),
  :deep(.responsive-dialog .el-select),
  :deep(.responsive-dialog .el-input-number) {
    max-width: 100%;
  }
}
</style>
