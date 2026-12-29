<script setup lang="ts">
import { computed, ref, onMounted, onBeforeUnmount } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Search, Tickets } from '@element-plus/icons-vue'
import { getHomeAdvertiseListAPI, homeAdvertiseUpdateStatusAPI, deleteHomeAdvertiseAPI } from '@/apis/homeAdvertise'
import { formatDateTime } from '@/utils/datetime'
import type { HomeAdvertiseQueryParam, SmsHomeAdvertise } from '@/types/homeAdvertist'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

const router = useRouter()

const listQuery = ref<HomeAdvertiseQueryParam>({
  pageNum: 1,
  pageSize: 10
})
const typeOptions = computed(() => [
  { label: t('homeAdvertisePage.pcCarousel'), value: 0 },
  { label: t('homeAdvertisePage.appCarousel'), value: 1 }
])
const list = ref<SmsHomeAdvertise[]>([])
const total = ref(0)
const listLoading = ref(false)
let disposed = false
let listRequestId = 0
const applyAdvertiseListResponse = (data: Awaited<ReturnType<typeof getHomeAdvertiseListAPI>>['data']) => {
  list.value = data.list
  total.value = data.total
  multipleSelection.value = []
}

const getList = async () => {
  if (disposed) return
  const requestId = ++listRequestId
  listLoading.value = true
  try {
    const response = await getHomeAdvertiseListAPI({ ...listQuery.value })
    if (!disposed && requestId === listRequestId) applyAdvertiseListResponse(response.data)
  } catch (error: unknown) {
    if (!disposed && requestId === listRequestId) {
      console.error('Failed to load home advertisements:', error)
      ElMessage.error(t('message.operationFailed'))
    }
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

const multipleSelection = ref<SmsHomeAdvertise[]>([])
const operates = computed(() => [{ label: t('common.delete'), value: 0 }])
const operateType = ref()

const handleResetSearch = () => {
  listQuery.value = { pageNum: 1, pageSize: 10 }
  getList()
}

const handleSearchList = () => {
  listQuery.value.pageNum = 1
  getList()
}

const handleSelectionChange = (val: SmsHomeAdvertise[]) => {
  multipleSelection.value = val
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

const handleUpdateStatus = async (index: number, row: SmsHomeAdvertise) => {
  if (!row.id || !Number.isSafeInteger(row.id) || row.id <= 0 || row.status === undefined) return
  try {
    await ElMessageBox.confirm(t('dialog.confirmChangeOnlineStatus'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await homeAdvertiseUpdateStatusAPI({ id: row.id, status: row.status })
    await getList()
    ElMessage.success({ type: 'success', message: t('promotion.updateSuccess') })
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to update home advertisement status:', error)
      ElMessage.error(t('message.operationFailed'))
      await getList()
    }
  }
}

const deleteHomeAdvertise = async (ids: number[]) => {
  if (!ids.length) return
  try {
    await ElMessageBox.confirm(t('dialog.confirmDeleteAd'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await deleteHomeAdvertiseAPI({ ids: ids.join(',') })
    await getList()
    ElMessage.success({ type: 'success', message: t('promotion.deleteSuccess') })
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to delete home advertisements:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  }
}

const handleDelete = async (index: number, row: SmsHomeAdvertise) => {
  if (row.id && Number.isSafeInteger(row.id) && row.id > 0) await deleteHomeAdvertise([row.id])
}

const handleBatchOperate = async () => {
  if (multipleSelection.value.length < 1) {
    ElMessage.warning({ message: t('promotion.selectRecord'), duration: 1000 })
    return
  }
  if (operateType.value === 0) {
    const ids = multipleSelection.value.flatMap(item => typeof item.id === 'number' && Number.isSafeInteger(item.id) && item.id > 0 ? [item.id] : [])
    if (!ids.length) {
      ElMessage.warning({ message: t('promotion.selectRecord'), duration: 1000 })
      return
    }
    await deleteHomeAdvertise(ids)
  } else {
    ElMessage.warning({ message: t('promotion.selectBatchOperation'), duration: 1000 })
  }
}

const handleAdd = () => {
  router.push({ path: '/sms/addAdvertise' })
}

const handleUpdate = (index: number, row: SmsHomeAdvertise) => {
  if (row.id && Number.isSafeInteger(row.id) && row.id > 0) {
    router.push({ path: '/sms/updateAdvertise', query: { id: row.id } })
  }
}

const formatType = (type: number) => {
  if (type === 1) {
    return t('homeAdvertisePage.appCarousel')
  } else {
    return t('homeAdvertisePage.pcCarousel')
  }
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
      <div style="margin-top: 25px">
        <el-form :inline="true" :model="listQuery" label-width="140px">
          <el-form-item :label="t('promotion.adName')">
            <el-input v-model="listQuery.name" class="input-width" :placeholder="t('promotion.adNamePlain')"></el-input>
          </el-form-item>
          <el-form-item :label="t('promotion.adPosition')">
            <el-select v-model="listQuery.type" :placeholder="t('product.all')" clearable class="input-width">
              <el-option v-for="item in typeOptions" :key="item.value" :label="item.label" :value="item.value">
              </el-option>
            </el-select>
          </el-form-item>
          <el-form-item :label="t('promotion.expireTime')">
            <el-date-picker class="input-width" v-model="listQuery.endTime" value-format="yyyy-MM-dd" type="date"
              :placeholder="t('oms.order.list.createTimePlaceholder')">
            </el-date-picker>
          </el-form-item>
        </el-form>
      </div>
    </el-card>
    <el-card class="operate-container" shadow="never">
      <el-icon class="el-icon-middle">
        <Tickets />
      </el-icon>
      <span>{{ t('role.page.dataList') }}</span>
      <el-button class="btn-add" @click="handleAdd()">{{ t('promotion.addAd') }}</el-button>
    </el-card>
    <div class="table-container">
      <el-table ref="homeAdvertiseTable" :data="list" style="width: 100%" @selection-change="handleSelectionChange"
        v-loading="listLoading" border>
        <el-table-column type="selection" width="60" align="center"></el-table-column>
        <el-table-column :label="t('common.id')" width="100" align="center">
          <template #default="scope">{{ scope.row.id }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.adNamePlain')" align="center">
          <template #default="scope">{{ scope.row.name }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.adPosition')" width="120" align="center">
          <template #default="scope">{{ formatType(scope.row.type) }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.adImage')" width="180" align="center">
          <template #default="scope"><img style="height: 80px;width: 150px;" :src="scope.row.pic" :alt="scope.row.name || t('imageAlt.advertisement')"></template>
        </el-table-column>
        <el-table-column  :label="t('promotion.timeRange')" width="240" align="center">
          <template #default="scope">
            <p>{{ t('mes.productionTask.startTime') }}{{ formatDateTime(scope.row.startTime) }}</p>
            <p>{{ t('promotion.expireTime') }}{{ formatDateTime(scope.row.endTime) }}</p>
          </template>
        </el-table-column>
        <el-table-column  :label="t('promotion.onOff')" width="100" align="center">
          <template #default="scope">
            <el-switch @change="handleUpdateStatus(scope.$index, scope.row)" :active-value="1" :inactive-value="0"
              v-model="scope.row.status">
            </el-switch>
          </template>
        </el-table-column>
        <el-table-column  :label="t('promotion.clickCount')" width="100" align="center">
          <template #default="scope">{{ scope.row.clickCount }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.generatedOrders')" width="100" align="center">
          <template #default="scope">{{ scope.row.orderCount }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.actions')" width="120" align="center">
          <template #default="scope">
            <el-button size="small" type="primary" link @click="handleUpdate(scope.$index, scope.row)">{{ t('common.edit') }}
            </el-button>
            <el-button size="small" type="primary" link @click="handleDelete(scope.$index, scope.row)">{{ t('common.delete') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>
    </div>
    <div class="batch-operate-container">
      <el-select v-model="operateType"  :placeholder="t('promotion.batchOperation')">
        <el-option v-for="item in operates" :key="item.value" :label="item.label" :value="item.value">
        </el-option>
      </el-select>
      <el-button style="margin-left: 20px" class="search-button" @click="handleBatchOperate()" type="primary">
        {{ t('common.confirm') }}
      </el-button>
    </div>
    <div class="pagination-container">
      <el-pagination background @size-change="handleSizeChange" @current-change="handleCurrentChange"
        layout="total, sizes,prev, pager, next,jumper" :page-size="listQuery.pageSize" :page-sizes="[5, 10, 15]"
        v-model:current-page="listQuery.pageNum" :total="total">
      </el-pagination>
    </div>
  </div>
</template>

<style scoped>
.input-width {
  width: 203px;
}
</style>
