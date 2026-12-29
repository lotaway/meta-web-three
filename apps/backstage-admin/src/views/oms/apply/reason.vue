<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Tickets } from '@element-plus/icons-vue'
import { getReturnReasonListAPI, returnReasonDeleteByIdsAPI, returnReasonUpdateStatusAPI, returnReasonCreateAPI, getReturnReasonByIdAPI, returnReasonUpdateAPI } from '@/apis/returnReason'
import { formatDateTime } from '@/utils/datetime'
import type { PageParam } from '@/types/common'
import type { OmsOrderReturnReason } from '@/types/returnReason'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

const listQuery = ref<PageParam>({
  pageNum: 1,
  pageSize: 10
})
const list = ref<OmsOrderReturnReason[]>([])
const total = ref(0)
const multipleSelection = ref<OmsOrderReturnReason[]>([])
const listLoading = ref(true)
let disposed = false
let listRequestId = 0
onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
})
const getList = async () => {
  const requestId = ++listRequestId
  listLoading.value = true
  try {
    const res = await getReturnReasonListAPI(listQuery.value)
    if (disposed || requestId !== listRequestId) return
    list.value = res.data.list
    total.value = res.data.total
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load return reasons:', error)
    ElMessage.error(t('oms.returnReasonManagement.loadFailed'))
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}

onMounted(() => {
  getList()
})

const defaultReturnReason: OmsOrderReturnReason = {
  name: '',
  sort: 0,
  status: 1,
}
const dialogVisible = ref(false)
const dialogLoading = ref(false)
const returnReason = ref(Object.assign({}, defaultReturnReason))
const operateReasonId = ref<number>()
const dialogTitle = computed(() => t(operateReasonId.value ? 'oms.returnReasonManagement.editTitle' : 'oms.returnReasonManagement.addTitle'))
const operateType = ref<number>()
const operateOptions = computed(() => [{ label: t('common.delete'), value: 1 }])

const handleAdd = () => {
  dialogVisible.value = true
  operateReasonId.value = undefined
  returnReason.value = Object.assign({}, defaultReturnReason)
}

const finishReasonOperate = (message: string) => {
  dialogVisible.value = false
  operateReasonId.value = undefined
  ElMessage.success(message)
  void getList()
}

const validateReturnReason = () => {
  if (returnReason.value.name.trim() && Number.isSafeInteger(returnReason.value.sort) && returnReason.value.sort >= 0) return true
  ElMessage.warning(t('oms.returnReasonManagement.invalidForm'))
  return false
}

const saveReturnReason = async () => {
  if (operateReasonId.value) {
    await returnReasonUpdateAPI(operateReasonId.value, returnReason.value)
    finishReasonOperate(t('oms.returnReasonManagement.updateSuccess'))
    return
  }
  await returnReasonCreateAPI(returnReason.value)
  finishReasonOperate(t('oms.returnReasonManagement.createSuccess'))
}

const handleConfirm = async () => {
  if (dialogLoading.value || !validateReturnReason()) return
  dialogLoading.value = true
  try {
    await saveReturnReason()
  } catch (error: unknown) {
    console.error('Failed to save return reason:', error)
    ElMessage.error(t('oms.returnReasonManagement.saveFailed'))
  } finally {
    dialogLoading.value = false
  }
}

const handleUpdate = async (_index: number, row: OmsOrderReturnReason) => {
  const id = row.id
  if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) {
    ElMessage.warning(t('oms.returnReasonManagement.invalidId'))
    return
  }
  try {
    const res = await getReturnReasonByIdAPI(id)
    if (disposed) return
    operateReasonId.value = id
    returnReason.value = res.data
    dialogVisible.value = true
  } catch (error: unknown) {
    console.error('Failed to load return reason:', error)
    ElMessage.error(t('oms.returnReasonManagement.loadDetailsFailed'))
  }
}

const handleDelete = async (_index: number, row: OmsOrderReturnReason) => {
  const id = row.id
  if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) {
    ElMessage.warning(t('oms.returnReasonManagement.invalidId'))
    return
  }
  await deleteReasonMethod([id])
}

const handleSelectionChange = (val: OmsOrderReturnReason[]) => {
  multipleSelection.value = val
}

const handleStatusChange = async (_index: number, row: OmsOrderReturnReason) => {
  const id = row.id
  if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) {
    ElMessage.warning(t('oms.returnReasonManagement.invalidId'))
    return
  }
  const nextStatus = row.status
  try {
    await returnReasonUpdateStatusAPI({ ids: String(id), status: nextStatus })
    ElMessage.success(t('oms.returnReasonManagement.statusUpdated'))
  } catch (error: unknown) {
    row.status = nextStatus === 1 ? 0 : 1
    console.error('Failed to update return reason status:', error)
    ElMessage.error(t('oms.returnReasonManagement.statusUpdateFailed'))
  }
}

const handleBatchOperate = () => {
  if (multipleSelection.value.length < 1) {
    ElMessage.warning(t('oms.returnReasonManagement.selectItems'))
    return
  }
  if (operateType.value !== 1) {
    ElMessage.warning(t('oms.returnReasonManagement.selectOperation'))
    return
  }
  const ids = multipleSelection.value.flatMap(item => {
    const id = item.id
    return typeof id === 'number' && Number.isSafeInteger(id) && id > 0 ? [id] : []
  })
  if (ids.length !== multipleSelection.value.length) {
    ElMessage.warning(t('oms.returnReasonManagement.invalidId'))
    return
  }
  void deleteReasonMethod(ids)
}

const handleSizeChange = (val: number) => {
  listQuery.value.pageNum = 1
  listQuery.value.pageSize = val
  getList()
}

const handleCurrentChange = (val: number) => {
  listQuery.value.pageNum = val
  getList()
}

const deleteReasonMethod = async (ids: number[]) => {
  if (!ids.length || ids.some(id => !Number.isSafeInteger(id) || id <= 0)) return
  try {
    await ElMessageBox.confirm(t('dialog.confirmDelete'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await returnReasonDeleteByIdsAPI({ ids: ids.join(',') })
    ElMessage.success(t('oms.returnReasonManagement.deleteSuccess'))
    listQuery.value.pageNum = 1
    await getList()
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to delete return reasons:', error)
    ElMessage.error(t('oms.returnReasonManagement.deleteFailed'))
  }
}
</script>

<template>
  <div class="app-container">
    <el-card class="operate-container" shadow="never">
      <el-icon class="el-icon-middle">
        <Tickets />
      </el-icon>
      <span>{{ t('role.page.dataList') }}</span>
      <el-button @click="handleAdd" class="btn-add">{{ t('common.add') }}</el-button>
    </el-card>
    <div class="table-container">
      <el-table ref="returnReasonTable" :data="list" style="width: 100%;" @selection-change="handleSelectionChange"
        v-loading="listLoading" border>
        <el-table-column type="selection" width="60" align="center"></el-table-column>
        <el-table-column :label="t('common.id')" width="80" align="center">
          <template v-slot="scope">{{ scope.row.id }}</template>
        </el-table-column>
        <el-table-column  :label="t('oms.returnReasonManagement.reasonType')" align="center">
          <template v-slot="scope">{{ scope.row.name }}</template>
        </el-table-column>
        <el-table-column  :label="t('oms.returnReasonManagement.sort')" width="100" align="center">
          <template v-slot="scope">{{ scope.row.sort }}</template>
        </el-table-column>
        <el-table-column  :label="t('oms.returnReasonManagement.enabled')" align="center">
          <template v-slot="scope">
            <el-switch v-model="scope.row.status" @change="handleStatusChange(scope.$index, scope.row as OmsOrderReturnReason)"
              :active-value="1" :inactive-value="0">
            </el-switch>
          </template>
        </el-table-column>
        <el-table-column  :label="t('oms.returnReasonManagement.createdAt')" width="180" align="center">
          <template v-slot="scope">{{ formatDateTime(scope.row.createTime) }}</template>
        </el-table-column>
        <el-table-column  :label="t('oms.returnReasonManagement.actions')" width="160" align="center">
          <template v-slot="scope">
            <el-button size="small" @click="handleUpdate(scope.$index, scope.row as OmsOrderReturnReason)">{{ t('common.edit') }}</el-button>
            <el-button size="small" @click="handleDelete(scope.$index, scope.row as OmsOrderReturnReason)">{{ t('common.delete') }}</el-button>
          </template>
        </el-table-column>
      </el-table>
    </div>
    <div class="batch-operate-container">
      <el-select v-model="operateType"  :placeholder="t('oms.returnReasonManagement.batchOperation')">
        <el-option v-for="item in operateOptions" :key="item.value" :label="item.label" :value="item.value">
        </el-option>
      </el-select>
      <el-button style="margin-left: 20px" class="search-button" @click="handleBatchOperate" type="primary">
        {{ t('common.confirm') }}
      </el-button>
    </div>
    <div class="pagination-container">
      <el-pagination background @size-change="handleSizeChange" @current-change="handleCurrentChange"
        layout="total, sizes,prev, pager, next,jumper" v-model:current-page="listQuery.pageNum"
        :page-size="listQuery.pageSize" :page-sizes="[5, 10, 15]" :total="total">
      </el-pagination>
    </div>
    <el-dialog class="responsive-dialog" :title="dialogTitle" v-model="dialogVisible" width="min(640px, calc(100vw - 32px))">
      <el-form :model="returnReason" ref="reasonForm" label-width="150px">
        <el-form-item  :label="t('oms.returnReasonManagement.reasonType')">
          <el-input v-model="returnReason.name" class="input-width"></el-input>
        </el-form-item>
        <el-form-item  :label="t('oms.returnReasonManagement.sort')">
          <el-input v-model="returnReason.sort" class="input-width"></el-input>
        </el-form-item>
        <el-form-item  :label="t('oms.returnReasonManagement.enabled')">
          <el-switch v-model="returnReason.status" :active-value="1" :inactive-value="0"></el-switch>
        </el-form-item>
      </el-form>
      <template v-slot:footer>
        <span class="dialog-footer">
          <el-button @click="dialogVisible = false">{{ t('common.cancel') }}</el-button>
          <el-button type="primary" :loading="dialogLoading" @click="handleConfirm">{{ t('common.confirm') }}</el-button>
        </span>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.input-width {
  width: 80%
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
