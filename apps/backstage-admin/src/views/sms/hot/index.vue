<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Search, Tickets } from '@element-plus/icons-vue'
import {
  getHomeRecommendProductListAPI,
  homeRecommendProductUpdateRecommendStatusAPI,
  homeRecommendProductDeleteByIdsAPI,
  homeRecommendProductCreateAPI,
  homeRecommendProductUpdateSortByIdAPI
} from '@/apis/recommendProduct'
import { getProductListAPI } from '@/apis/product'
import type { RecommendProductQueryParam, SmsHomeRecommendProduct } from '@/types/recommendProduct'
import type { PmsProduct } from '@/types/product'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

const isValidId = (id: unknown): id is number =>
  typeof id === 'number' && Number.isSafeInteger(id) && id > 0

const isDismissed = (error: unknown) => error === 'cancel' || error === 'close'

const listQuery = ref<RecommendProductQueryParam>({ pageNum: 1, pageSize: 10 })
const recommendOptions = computed(() => [
  { label: t('promotion.notRecommended'), value: 0 },
  { label: t('promotion.recommended'), value: 1 }
])
const operates = computed(() => [
  { label: t('promotion.setRecommended'), value: 0 },
  { label: t('promotion.cancelRecommendation'), value: 1 },
  { label: t('common.delete'), value: 2 }
])
const list = ref<SmsHomeRecommendProduct[]>([])
const total = ref(0)
const listLoading = ref(false)
const multipleSelection = ref<SmsHomeRecommendProduct[]>([])
const operateType = ref<number>()
const dialogData = ref({
  list: [] as PmsProduct[],
  total: 0,
  multipleSelection: [] as PmsProduct[],
  listQuery: { keyword: '', pageNum: 1, pageSize: 5 }
})
const selectDialogVisible = ref(false)
const dialogListLoading = ref(false)
const dialogSubmitLoading = ref(false)
const sortDialogVisible = ref(false)
const sortLoading = ref(false)
const sortDialogData = ref<{ sort: number; id: number | null }>({ sort: 0, id: null })

let disposed = false
let listRequestId = 0
let dialogRequestId = 0

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
  dialogRequestId += 1
})

const getList = async () => {
  const requestId = ++listRequestId
  const params = { ...listQuery.value }
  listLoading.value = true
  try {
    const response = await getHomeRecommendProductListAPI(params)
    if (disposed || requestId !== listRequestId) return
    list.value = response.data.list ?? []
    total.value = response.data.total ?? 0
    multipleSelection.value = []
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load hot products:', error)
    ElMessage.error(t('promotion.loadFailed'))
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}

const getDialogList = async () => {
  const requestId = ++dialogRequestId
  const params = { ...dialogData.value.listQuery }
  dialogListLoading.value = true
  try {
    const response = await getProductListAPI(params)
    if (disposed || requestId !== dialogRequestId) return
    dialogData.value.list = response.data.list ?? []
    dialogData.value.total = response.data.total ?? 0
  } catch (error: unknown) {
    if (disposed || requestId !== dialogRequestId) return
    console.error('Failed to load product options:', error)
    ElMessage.error(t('promotion.loadFailed'))
  } finally {
    if (!disposed && requestId === dialogRequestId) dialogListLoading.value = false
  }
}

const handleResetSearch = () => {
  listQuery.value = { pageNum: 1, pageSize: 10 }
  getList()
}

const handleSearchList = () => {
  listQuery.value.pageNum = 1
  getList()
}

const handleSelectionChange = (rows: SmsHomeRecommendProduct[]) => {
  multipleSelection.value = rows
}

const handleSizeChange = (size: number) => {
  listQuery.value.pageNum = 1
  listQuery.value.pageSize = size
  getList()
}

const handleCurrentChange = (page: number) => {
  listQuery.value.pageNum = page
  getList()
}

const handleRecommendStatusChange = async (row: SmsHomeRecommendProduct, status: number) => {
  if (!isValidId(row.id) || (status !== 0 && status !== 1)) {
    await getList()
    return
  }
  await updateRecommendStatus([row.id], status)
}

const handleDelete = (row: SmsHomeRecommendProduct) => {
  if (!isValidId(row.id)) {
    ElMessage.warning(t('promotion.selectRecord'))
    return
  }
  return deleteRecommendedProducts([row.id])
}

const batchOperateHandlers: Record<number, (ids: number[]) => Promise<void>> = {
  0: ids => updateRecommendStatus(ids, 1),
  1: ids => updateRecommendStatus(ids, 0),
  2: ids => deleteRecommendedProducts(ids)
}

const handleBatchOperate = async () => {
  const ids = multipleSelection.value.flatMap(item => isValidId(item.id) ? [item.id] : [])
  if (!ids.length) {
    ElMessage.warning(t('promotion.selectRecord'))
    return
  }
  const handler = batchOperateHandlers[operateType.value ?? -1]
  if (!handler) {
    ElMessage.warning(t('promotion.selectBatchOperation'))
    return
  }
  await handler(ids)
}

const handleSelectProduct = () => {
  dialogData.value.listQuery.keyword = ''
  dialogData.value.listQuery.pageNum = 1
  dialogData.value.multipleSelection = []
  selectDialogVisible.value = true
  getDialogList()
}

const handleSelectSearch = () => {
  dialogData.value.listQuery.pageNum = 1
  getDialogList()
}

const handleDialogSizeChange = (size: number) => {
  dialogData.value.listQuery.pageNum = 1
  dialogData.value.listQuery.pageSize = size
  getDialogList()
}

const handleDialogCurrentChange = (page: number) => {
  dialogData.value.listQuery.pageNum = page
  getDialogList()
}

const handleDialogSelectionChange = (rows: PmsProduct[]) => {
  dialogData.value.multipleSelection = rows
}

const buildSelectedProducts = (): SmsHomeRecommendProduct[] =>
  dialogData.value.multipleSelection.flatMap(item =>
    isValidId(item.id) ? [{ productId: item.id, productName: item.name }] : []
  )

const handleSelectDialogConfirm = async () => {
  if (dialogSubmitLoading.value) return
  const products = buildSelectedProducts()
  if (!products.length) {
    ElMessage.warning(t('promotion.selectRecord'))
    return
  }
  dialogSubmitLoading.value = true
  try {
    await ElMessageBox.confirm(t('dialog.confirmAdd'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await homeRecommendProductCreateAPI(products)
    if (disposed) return
    selectDialogVisible.value = false
    dialogData.value.multipleSelection = []
    await getList()
    ElMessage.success(t('promotion.addSuccess'))
  } catch (error: unknown) {
    if (disposed || isDismissed(error)) return
    console.error('Failed to add hot products:', error)
    ElMessage.error(t('promotion.addFailed'))
  } finally {
    if (!disposed) dialogSubmitLoading.value = false
  }
}

const handleEditSort = (row: SmsHomeRecommendProduct) => {
  if (!isValidId(row.id)) return
  sortDialogData.value = { id: row.id, sort: Number.isFinite(row.sort) ? row.sort ?? 0 : 0 }
  sortDialogVisible.value = true
}

const handleUpdateSort = async () => {
  const { id, sort } = sortDialogData.value
  if (!isValidId(id) || !Number.isSafeInteger(sort) || sort < 0 || sortLoading.value) return
  sortLoading.value = true
  try {
    await ElMessageBox.confirm(t('dialog.confirmChangeSort'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await homeRecommendProductUpdateSortByIdAPI({ id, sort })
    if (disposed) return
    sortDialogVisible.value = false
    await getList()
    ElMessage.success(t('promotion.updateSuccess'))
  } catch (error: unknown) {
    if (disposed || isDismissed(error)) return
    console.error('Failed to update hot product order:', error)
    ElMessage.error(t('promotion.updateFailed'))
  } finally {
    if (!disposed) sortLoading.value = false
  }
}

const updateRecommendStatus = async (ids: number[], status: number) => {
  const validIds = ids.filter(isValidId)
  if (!validIds.length || (status !== 0 && status !== 1)) return
  try {
    await ElMessageBox.confirm(t('dialog.confirmChangeRecommend'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await homeRecommendProductUpdateRecommendStatusAPI({ ids: validIds.join(','), recommendStatus: status })
    if (disposed) return
    ElMessage.success(t('promotion.updateSuccess'))
  } catch (error: unknown) {
    if (disposed) return
    if (!isDismissed(error)) {
      console.error('Failed to update hot product recommendation:', error)
      ElMessage.error(t('promotion.updateFailed'))
    }
  }
  await getList()
}

const deleteRecommendedProducts = async (ids: number[]) => {
  const validIds = ids.filter(isValidId)
  if (!validIds.length) return
  try {
    await ElMessageBox.confirm(t('dialog.confirmDeleteRecommend'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await homeRecommendProductDeleteByIdsAPI({ ids: validIds.join(',') })
    if (disposed) return
    ElMessage.success(t('promotion.deleteSuccess'))
    await getList()
  } catch (error: unknown) {
    if (disposed || isDismissed(error)) return
    console.error('Failed to delete hot products:', error)
    ElMessage.error(t('promotion.deleteFailed'))
  }
}

const formatRecommendStatus = (status: number | undefined) =>
  status === 1 ? t('promotion.recommended') : t('promotion.notRecommended')

onMounted(getList)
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
          <el-form-item :label="t('product.productName')">
            <el-input v-model="listQuery.productName" class="input-width" :placeholder="t('product.productName')"></el-input>
          </el-form-item>
          <el-form-item :label="t('promotion.recommendStatus')">
            <el-select v-model="listQuery.recommendStatus" :placeholder="t('product.all')" clearable class="input-width"
              style="width: 140px;">
              <el-option v-for="item in recommendOptions" :key="item.value" :label="item.label" :value="item.value">
              </el-option>
            </el-select>
          </el-form-item>
        </el-form>
      </div>
    </el-card>
    <el-card class="operate-container" shadow="never">
      <el-icon class="el-icon-middle">
        <Tickets />
      </el-icon>
      <span>{{ t('role.page.dataList') }}</span>
      <el-button class="btn-add" @click="handleSelectProduct()">{{ t('promotion.selectProduct') }}</el-button>
    </el-card>
    <div class="table-container">
      <el-table ref="newProductTable" :data="list" style="width: 100%;" @selection-change="handleSelectionChange"
        v-loading="listLoading" border>
        <el-table-column type="selection" width="60" align="center"></el-table-column>
        <el-table-column :label="t('common.id')" width="120" align="center">
          <template #default="scope">{{ scope.row.id }}</template>
        </el-table-column>
        <el-table-column :label="t('product.productName')" align="center">
          <template #default="scope">{{ scope.row.productName }}</template>
        </el-table-column>
        <el-table-column :label="t('promotion.recommendStatus')" width="200" align="center">
          <template #default="scope">
            <el-switch @change="handleRecommendStatusChange(scope.row as SmsHomeRecommendProduct, Number($event))" :active-value="1"
              :inactive-value="0" v-model="scope.row.recommendStatus">
            </el-switch>
          </template>
        </el-table-column>
        <el-table-column :label="t('promotion.sort')" width="160" align="center">
          <template #default="scope">{{ scope.row.sort }}</template>
        </el-table-column>
        <el-table-column :label="t('promotion.status')" width="160" align="center">
          <template #default="scope">{{ formatRecommendStatus(scope.row.recommendStatus) }}</template>
        </el-table-column>
        <el-table-column :label="t('common.operations')" width="180" align="center">
          <template #default="scope">
            <el-button size="small" type="primary" link @click="handleEditSort(scope.row as SmsHomeRecommendProduct)">{{ t('promotion.setSort') }}
            </el-button>
            <el-button size="small" type="primary" link @click="handleDelete(scope.row as SmsHomeRecommendProduct)">{{ t('common.delete') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>
    </div>
    <div class="batch-operate-container">
      <el-select v-model="operateType" :placeholder="t('promotion.batchOperation')">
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
    <el-dialog class="responsive-dialog" v-model="selectDialogVisible" :title="t('promotion.selectProduct')" width="min(960px, calc(100vw - 32px))">
      <el-input v-model="dialogData.listQuery.keyword" style="width: 250px;margin-bottom: 20px" :placeholder="t('promotion.productNameSearch')">
        <template #append>
          <el-button :icon="Search" @click="handleSelectSearch()"></el-button>
        </template>
      </el-input>
      <el-table :data="dialogData.list" @selection-change="handleDialogSelectionChange" v-loading="dialogListLoading" border>
        <el-table-column type="selection" width="60" align="center"></el-table-column>
        <el-table-column :label="t('product.productName')" align="center">
          <template #default="scope">{{ scope.row.name }}</template>
        </el-table-column>
        <el-table-column :label="t('product.productSn')" width="160" align="center">
          <template #default="scope">NO.{{ scope.row.productSn }}</template>
        </el-table-column>
        <el-table-column :label="t('product.price')" width="120" align="center">
          <template #default="scope">￥{{ scope.row.price }}</template>
        </el-table-column>
      </el-table>
      <div class="pagination-container">
        <el-pagination background @size-change="handleDialogSizeChange" @current-change="handleDialogCurrentChange"
          layout="prev, pager, next" v-model:current-page="dialogData.listQuery.pageNum"
          :page-size="dialogData.listQuery.pageSize" :page-sizes="[5, 10, 15]" :total="dialogData.total">
        </el-pagination>
      </div>
      <div style="clear: both;"></div>
      <template #footer>
        <div>
          <el-button @click="selectDialogVisible = false">{{ t('common.cancel') }}</el-button>
          <el-button type="primary" :loading="dialogSubmitLoading" @click="handleSelectDialogConfirm()">{{ t('common.confirm') }}</el-button>
        </div>
      </template>
    </el-dialog>
    <el-dialog class="responsive-dialog" v-model="sortDialogVisible" :title="t('promotion.setSort')" width="min(640px, calc(100vw - 32px))">
      <el-form :model="sortDialogData" label-width="150px">
        <el-form-item :label="t('promotion.sort')">
          <el-input v-model.number="sortDialogData.sort" style="width: 200px"></el-input>
        </el-form-item>
      </el-form>
      <template #footer>
        <span>
          <el-button @click="sortDialogVisible = false" size="small">{{ t('common.cancel') }}</el-button>
          <el-button type="primary" :loading="sortLoading" @click="handleUpdateSort" size="small">{{ t('common.confirm') }}</el-button>
        </span>
      </template>
    </el-dialog>
  </div>
</template>

<style>@media (max-width: 768px) {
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
