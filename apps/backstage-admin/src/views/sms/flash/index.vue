<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Search, Tickets } from '@element-plus/icons-vue'
import { getFlashListAPI, flashUpdateStatusByIdAPI, flashDeleteByIdAPI, flashCreateAPI, flashUpdateByIdAPI } from '@/apis/flash'
import { formatDate } from '@/utils/datetime'
import type { SmsFlashPromotion } from '@/types/flash'
import type { PageParam } from '@/types/common'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

const router = useRouter()

const listQuery = ref<PageParam>({
  pageNum: 1,
  pageSize: 10,
  keyword: ''
})
const list = ref<SmsFlashPromotion[]>([])
const total = ref<number>(0)
const listLoading = ref(false)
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
    const res = await getFlashListAPI(listQuery.value)
    if (disposed || requestId !== listRequestId) return
    list.value = res.data.list
    total.value = res.data.total
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load flash sale list:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}

onMounted(() => {
  getList()
})

const defaultSmsFlashPromotion: SmsFlashPromotion = {
  title: '',
  status: 0
}
const flashPromotion = ref(Object.assign({}, defaultSmsFlashPromotion))
const dialogVisible = ref(false)
const isEdit = ref(false)
const dialogLoading = ref(false)
const dialogTitle = computed(() => t(isEdit.value ? 'promotion.editActivity' : 'promotion.addActivity'))

const handleResetSearch = () => {
  listQuery.value = { pageNum: 1, pageSize: 10, keyword: '' }
  void getList()
}

const handleSearchList = () => {
  listQuery.value.pageNum = 1
  getList()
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

const handleAdd = () => {
  dialogVisible.value = true
  isEdit.value = false
  flashPromotion.value = Object.assign({}, defaultSmsFlashPromotion)
}

const handleShowSessionList = () => {
  router.push({ path: '/sms/flashSession' })
}

const handleStatusChange = async (_index: number, row: SmsFlashPromotion) => {
  const id = row.id
  if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) {
    ElMessage.warning(t('message.operationFailed'))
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
      console.error('Failed to confirm flash activity status change:', error)
      ElMessage.error(t('message.operationFailed'))
    }
    await getList()
    return
  }
  try {
    await flashUpdateStatusByIdAPI(id, { status: row.status })
    ElMessage.success(t('message.modifySuccess'))
  } catch (error: unknown) {
    console.error('Failed to update flash activity status:', error)
    ElMessage.error(t('message.modifyFailed'))
  } finally {
    await getList()
  }
}

const handleDelete = async (_index: number, row: SmsFlashPromotion) => {
  const id = row.id
  if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) {
    ElMessage.warning(t('message.operationFailed'))
    return
  }
  try {
    await ElMessageBox.confirm(t('dialog.confirmDeleteActivity'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to confirm flash activity deletion:', error)
      ElMessage.error(t('message.deleteFailed'))
    }
    return
  }
  try {
    await flashDeleteByIdAPI(id)
    ElMessage.success(t('common.deleteSuccess'))
    await getList()
  } catch (error: unknown) {
    console.error('Failed to delete flash activity:', error)
    ElMessage.error(t('message.deleteFailed'))
  }
}

const handleUpdate = (_index: number, row: SmsFlashPromotion) => {
  if (typeof row.id !== 'number' || !Number.isSafeInteger(row.id) || row.id <= 0) {
    ElMessage.warning(t('message.operationFailed'))
    return
  }
  dialogVisible.value = true
  isEdit.value = true
  flashPromotion.value = Object.assign({}, row)
}

const saveFlashPromotion = async () => {
  const title = flashPromotion.value.title.trim()
  const startTime = new Date(flashPromotion.value.startDate || '').getTime()
  const endTime = new Date(flashPromotion.value.endDate || '').getTime()
  if (!title) throw new Error(t('promotion.activityTitleRequired'))
  if (!Number.isFinite(startTime) || !Number.isFinite(endTime) || endTime < startTime) {
    throw new Error(t('promotion.invalidActivityDateRange'))
  }
  if (isEdit.value) {
    const id = flashPromotion.value.id
    if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) {
      throw new Error(t('message.operationFailed'))
    }
    await flashUpdateByIdAPI(id, { ...flashPromotion.value, title })
    return t('message.modifySuccess')
  }
  await flashCreateAPI({ ...flashPromotion.value, title })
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
      console.error('Failed to confirm flash activity save:', error)
      ElMessage.error(t('message.operationFailed'))
    }
    return
  }
  dialogLoading.value = true
  try {
    ElMessage.success(await saveFlashPromotion())
    dialogVisible.value = false
    await getList()
  } catch (error: unknown) {
    console.error('Failed to save flash activity:', error)
    ElMessage.error(error instanceof Error ? error.message : t('message.operationFailed'))
  } finally {
    dialogLoading.value = false
  }
}

const handleSelectSession = (_index: number, row: SmsFlashPromotion) => {
  if (typeof row.id !== 'number' || !Number.isSafeInteger(row.id) || row.id <= 0) {
    ElMessage.warning(t('message.operationFailed'))
    return
  }
  router.push({ path: '/sms/selectSession', query: { flashPromotionId: row.id } })
}

const formatActiveStatus = (row: SmsFlashPromotion) => {
  const now = Date.now()
  const start = new Date(row.startDate || '').getTime()
  const end = new Date(row.endDate || '').getTime()
  if (!Number.isFinite(start) || !Number.isFinite(end)) return t('promotion.activityNotStarted')
  if (now >= start && now <= end) return t('promotion.activityRunning')
  if (now > end) return t('promotion.activityEnded')
  return t('promotion.activityNotStarted')
}
</script>

<template>
  <div class="app-container">
    <el-card class="filter-container" shadow="never">
      <div>
        <el-icon class="el-icon-middle">
          <Search />
        </el-icon>
        <span>{{ t('role.page.filterSearch') }}</span>
        <el-button style="float:right" type="primary" @click="handleSearchList()">
          {{ t('role.page.querySearch') }}
        </el-button>
        <el-button style="float:right;margin-right: 15px" @click="handleResetSearch()">
          {{ t('common.reset') }}
        </el-button>
      </div>
      <div style="margin-top: 15px">
        <el-form :inline="true" :model="listQuery" label-width="140px">
          <el-form-item :label="t('groupBuying.activityName')">
            <el-input v-model="listQuery.keyword" class="input-width" :placeholder="t('groupBuying.activityName')" clearable></el-input>
          </el-form-item>
        </el-form>
      </div>
    </el-card>
    <el-card class="operate-container" shadow="never">
      <el-icon class="el-icon-middle">
        <Tickets />
      </el-icon>
      <span>{{ t('role.page.dataList') }}</span>
      <el-button class="btn-add" @click="handleAdd()" style="margin-left: 20px">{{ t('promotion.addActivity') }}</el-button>
      <el-button class="btn-add" @click="handleShowSessionList()">{{ t('promotion.seckillSlots') }}</el-button>
    </el-card>
    <div class="table-container">
      <el-table ref="flashTable" :data="list" style="width: 100%;" v-loading="listLoading" border>
        <el-table-column type="selection" width="60" align="center"></el-table-column>
        <el-table-column :label="t('common.id')" width="100" align="center">
          <template #default="scope">{{ scope.row.id }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.activityTitle')" align="center">
          <template #default="scope">{{ scope.row.title }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.activityStatus')" width="140" align="center">
          <template #default="scope">{{ formatActiveStatus(scope.row as SmsFlashPromotion) }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.startTime')" width="140" align="center">
          <template #default="scope">{{ formatDate(scope.row.startDate) }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.endTime')" width="140" align="center">
          <template #default="scope">{{ formatDate(scope.row.endDate) }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.onOff')" width="200" align="center">
          <template #default="scope">
            <el-switch @change="handleStatusChange(scope.$index, scope.row as SmsFlashPromotion)" :active-value="1" :inactive-value="0"
              v-model="scope.row.status">
            </el-switch>
          </template>
        </el-table-column>
        <el-table-column  :label="t('common.actions')" width="180" align="center">
          <template #default="scope">
            <el-button size="small" type="primary" link @click="handleSelectSession(scope.$index, scope.row as SmsFlashPromotion)">{{ t('promotion.setProducts') }}
            </el-button>
            <el-button size="small" type="primary" link @click="handleUpdate(scope.$index, scope.row as SmsFlashPromotion)">
              {{ t('common.edit') }}
            </el-button>
            <el-button size="small" type="primary" link @click="handleDelete(scope.$index, scope.row as SmsFlashPromotion)">{{ t('common.delete') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>
    </div>
    <div class="pagination-container">
      <el-pagination background @size-change="handleSizeChange" @current-change="handleCurrentChange"
        layout="total, sizes,prev, pager, next,jumper" v-model:current-page="listQuery.pageNum"
        :page-size="listQuery.pageSize" :page-sizes="[5, 10, 15]" :total="total">
      </el-pagination>
    </div>
    <el-dialog class="responsive-dialog" :title="dialogTitle" v-model="dialogVisible" width="min(640px, calc(100vw - 32px))">
      <el-form :model="flashPromotion" ref="SmsFlashPromotionForm" label-width="150px">
        <el-form-item  :label="t('promotion.activityTitle')">
          <el-input v-model="flashPromotion.title" style="width: 250px"></el-input>
        </el-form-item>
        <el-form-item  :label="t('promotion.startTime')">
          <el-date-picker v-model="flashPromotion.startDate" type="date"  :placeholder="t('promotion.selectTime')">
          </el-date-picker>
        </el-form-item>
        <el-form-item  :label="t('promotion.endTime')">
          <el-date-picker v-model="flashPromotion.endDate" type="date" :placeholder="t('promotion.selectTime')">
          </el-date-picker>
        </el-form-item>
        <el-form-item  :label="t('promotion.onOff')">
          <el-radio-group v-model="flashPromotion.status">
            <el-radio :label="1">{{ t('promotion.online') }}</el-radio>
            <el-radio :label="0">{{ t('promotion.offline') }}</el-radio>
          </el-radio-group>
        </el-form-item>
      </el-form>
      <template #footer>
        <span class="dialog-footer">
          <el-button @click="dialogVisible = false">{{ t('common.cancel') }}</el-button>
          <el-button type="primary" :loading="dialogLoading" @click="handleDialogConfirm()">{{ t('common.confirm') }}</el-button>
        </span>
      </template>
    </el-dialog>
  </div>
</template>


<style scoped>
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
