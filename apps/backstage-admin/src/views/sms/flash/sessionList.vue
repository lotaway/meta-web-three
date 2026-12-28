<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount } from 'vue'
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
const handleUpdate = (index: number, row: SmsFlashPromotionSession) => {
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
  try {
    ElMessage.success(await saveFlashSession())
    dialogVisible.value = false
    await getList()
  } catch (error: unknown) {
    console.error('Failed to save flash session:', error)
    ElMessage.error(t('message.operationFailed'))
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
        <el-table-column label="秒杀时间段名称" align="center">
          <template #default="scope">{{ scope.row.name }}</template>
        </el-table-column>
        <el-table-column label="每日开始时间" align="center">
          <template #default="scope">{{ formatTime(scope.row.startTime) }}</template>
        </el-table-column>
        <el-table-column label="每日结束时间" align="center">
          <template #default="scope">{{ formatTime(scope.row.endTime) }}</template>
        </el-table-column>
        <el-table-column label="启用" align="center">
          <template #default="scope">
            <el-switch @change="handleStatusChange(scope.$index, scope.row as SmsFlashPromotionSession)" :active-value="1" :inactive-value="0"
              v-model="scope.row.status">
            </el-switch>
          </template>
        </el-table-column>
        <el-table-column label="操作" width="180" align="center">
          <template #default="scope">
            <el-button size="small" type="primary" link @click="handleUpdate(scope.$index, scope.row as SmsFlashPromotionSession)">{{ t('common.edit') }}
            </el-button>
            <el-button size="small" type="primary" link @click="handleDelete(scope.$index, scope.row as SmsFlashPromotionSession)">{{ t('common.delete') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>
    </div>
    <el-dialog title="添加时间段" v-model="dialogVisible" width="40%">
      <el-form :model="flashSession" ref="flashSessionForm" label-width="150px">
        <el-form-item label="秒杀时间段名称：">
          <el-input v-model="flashSession.name" style="width: 250px"></el-input>
        </el-form-item>
        <el-form-item label="每日开始时间：">
          <el-time-picker v-model="flashSession.startTime" placeholder="请选择时间">
          </el-time-picker>
        </el-form-item>
        <el-form-item label="每日结束时间：">
          <el-time-picker v-model="flashSession.endTime" placeholder="请选择时间">
          </el-time-picker>
        </el-form-item>
        <el-form-item label="是否启用">
          <el-radio-group v-model="flashSession.status">
            <el-radio :label="1">启用</el-radio>
            <el-radio :label="0">不启用</el-radio>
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
</style>
