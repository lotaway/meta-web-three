<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref } from 'vue'
import { useRoute } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import { getFlashProductRelationListAPI, flashProductRelationCreateAPI, flashProductRelationDeleteByIdAPI, flashProductRelationUpdateByIdAPI } from '@/apis/flashProductRelation'
import { getProductListAPI } from '@/apis/product'
import type { FlashProductQueryParam, SmsFlashPromotionProductRelation } from '@/types/flash'
import type { PmsProduct, ProductQueryParam } from '@/types/product'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()
const route = useRoute()
const listQuery = ref<FlashProductQueryParam>({
  pageNum: 1,
  pageSize: 10
})
const list = ref<SmsFlashPromotionProductRelation[]>([])
const total = ref<number>(0)
const listLoading = ref(false)
const dialogListLoading = ref(false)
const submitLoading = ref(false)
let disposed = false
let listRequestId = 0
let dialogRequestId = 0
const getRouteIds = () => {
  const flashPromotionId = Number(route.query.flashPromotionId)
  const flashPromotionSessionId = Number(route.query.flashPromotionSessionId)
  if (!Number.isSafeInteger(flashPromotionId) || flashPromotionId <= 0 || !Number.isSafeInteger(flashPromotionSessionId) || flashPromotionSessionId <= 0) return null
  return { flashPromotionId, flashPromotionSessionId }
}
onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
  dialogRequestId += 1
})
const applyFlashRelationList = (response: Awaited<ReturnType<typeof getFlashProductRelationListAPI>>) => {
  list.value = response.data.list
  total.value = response.data.total
}

const reportFlashRelationLoadFailure = (error: unknown) => {
  console.error('Failed to load flash product relations:', error)
  ElMessage.error(t('promotion.loadFailed'))
}

const getList = async () => {
  const ids = getRouteIds()
  if (!ids) return ElMessage.warning(t('promotion.invalidActivityId'))
  const requestId = ++listRequestId
  listLoading.value = true
  try {
    const response = await getFlashProductRelationListAPI({ ...listQuery.value, ...ids })
    if (!disposed && requestId === listRequestId) applyFlashRelationList(response)
  } catch (error: unknown) {
    if (!disposed && requestId === listRequestId) reportFlashRelationLoadFailure(error)
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}
onMounted(() => {
  const ids = getRouteIds()
  if (!ids) {
    ElMessage.error(t('promotion.invalidActivityId'))
    return
  }
  listQuery.value.flashPromotionId = ids.flashPromotionId
  listQuery.value.flashPromotionSessionId = ids.flashPromotionSessionId
  void getList()
})
const editDialogVisible = ref(false)
const flashProductRelation = ref<SmsFlashPromotionProductRelation>()
const dialogData = ref<{
  list: PmsProduct[]
  total: number
  multipleSelection: PmsProduct[]
  listQuery: ProductQueryParam
}>({
  list: [],
  total: 0,
  multipleSelection: [],
  listQuery: {
    keyword: '',
    pageNum: 1,
    pageSize: 5
  }
})
const selectDialogVisible = ref(false)
const handleSizeChange = (val: number) => {
  listQuery.value.pageNum = 1
  listQuery.value.pageSize = val
  getList()
}
const handleCurrentChange = (val: number) => {
  listQuery.value.pageNum = val
  getList()
}
const handleSelectProduct = () => {
  if (!getRouteIds()) {
    ElMessage.warning(t('promotion.invalidActivityId'))
    return
  }
  dialogData.value.multipleSelection = []
  dialogData.value.listQuery.pageNum = 1
  selectDialogVisible.value = true
  void getDialogList()
}
const handleUpdate = (_index: number, row: SmsFlashPromotionProductRelation) => {
  if (typeof row.id !== 'number' || !Number.isSafeInteger(row.id) || row.id <= 0 || !row.product) {
    ElMessage.warning(t('promotion.invalidProductRelationId'))
    return
  }
  flashProductRelation.value = Object.assign({}, row)
  editDialogVisible.value = true
}
const confirmFlashRelationDelete = () => ElMessageBox.confirm(
  t('dialog.confirmDeleteProduct'),
  t('dialog.title'),
  { confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning' }
)

const reportFlashRelationDeleteFailure = (error: unknown) => {
  console.error('Failed to delete flash product relation:', error)
  ElMessage.error(t('promotion.deleteFailed'))
}

const deleteFlashRelation = async (id: number) => {
  await flashProductRelationDeleteByIdAPI(id)
  ElMessage.success(t('common.deleteSuccess'))
  await getList()
}

const handleDelete = async (_index: number, row: SmsFlashPromotionProductRelation) => {
  if (typeof row.id !== 'number' || !Number.isSafeInteger(row.id) || row.id <= 0) {
    return ElMessage.warning(t('promotion.invalidProductRelationId'))
  }
  try {
    await confirmFlashRelationDelete()
    await deleteFlashRelation(row.id)
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') reportFlashRelationDeleteFailure(error)
  }
}
const handleSelectSearch = () => {
  getDialogList()
}
const handleDialogSizeChange = (val: number) => {
  dialogData.value.listQuery.pageNum = 1
  dialogData.value.listQuery.pageSize = val
  getDialogList()
}
const handleDialogCurrentChange = (val: number) => {
  dialogData.value.listQuery.pageNum = val
  getDialogList()
}
const handleDialogSelectionChange = (val: PmsProduct[]) => {
  dialogData.value.multipleSelection = val
}
const buildSelectProducts = () => {
  const ids = getRouteIds()
  if (!ids) return []
  return dialogData.value.multipleSelection.flatMap(item => {
    const productId = item.id
    return typeof productId === 'number' && Number.isSafeInteger(productId) && productId > 0
      ? [{ productId, ...ids }]
      : []
  })
}

const confirmAddProducts = () => ElMessageBox.confirm(t('dialog.confirmAdd'), t('dialog.title'), {
  confirmButtonText: t('common.confirm'),
  cancelButtonText: t('common.cancel'),
  type: 'warning'
})

const validateSelectedProducts = () => {
  if (!dialogData.value.multipleSelection.length) {
    ElMessage.warning(t('message.selectOneRecord'))
    return null
  }
  const payload = buildSelectProducts()
  if (payload.length === dialogData.value.multipleSelection.length) return payload
  ElMessage.warning(t('promotion.invalidProductId'))
  return null
}

const reportFlashRelationAddFailure = (error: unknown) => {
  console.error('Failed to add flash product relations:', error)
  ElMessage.error(t('promotion.addFailed'))
}

const saveSelectedProducts = async (payload: ReturnType<typeof buildSelectProducts>) => {
  await flashProductRelationCreateAPI(payload)
  if (disposed) return
  selectDialogVisible.value = false
  dialogData.value.multipleSelection = []
  await getList()
  ElMessage.success(t('promotion.addSuccess'))
}

const handleSelectDialogConfirm = async () => {
  if (submitLoading.value) return
  const payload = validateSelectedProducts()
  if (!payload) return
  submitLoading.value = true
  try {
    await confirmAddProducts()
    await saveSelectedProducts(payload)
  } catch (error: unknown) {
    if (!disposed && error !== 'cancel' && error !== 'close') reportFlashRelationAddFailure(error)
  } finally {
    if (!disposed) submitLoading.value = false
  }
}
const validateFlashPrice = (price: number, maximum: number) =>
  Number.isFinite(price) && price > 0 && price <= maximum

const validateFlashQuantity = (count: number, stock: number) =>
  Number.isSafeInteger(count) && count > 0 && count <= stock

const validateFlashLimitAndSort = (limit: number, count: number, sort: number) =>
  Number.isSafeInteger(limit) && limit > 0 && limit <= count &&
  Number.isSafeInteger(sort) && sort >= 0

const getFlashRelationValidationError = (
  price: number,
  count: number,
  limit: number,
  sort: number,
  product: PmsProduct
) => {
  if (!validateFlashPrice(price, product.price)) return 'promotion.invalidFlashPrice'
  if (!validateFlashQuantity(count, product.stock)) return 'promotion.invalidFlashQuantity'
  if (!validateFlashLimitAndSort(limit, count, sort)) return 'promotion.invalidPurchaseLimitOrSort'
  return null
}

const buildFlashRelationUpdate = () => {
  const relation = flashProductRelation.value
  if (!relation || typeof relation.id !== 'number' || !Number.isSafeInteger(relation.id) ||
      relation.id <= 0 || !relation.product) {
    ElMessage.warning(t('promotion.invalidProductRelationId'))
    return null
  }
  const price = Number(relation.flashPromotionPrice)
  const count = Number(relation.flashPromotionCount)
  const limit = Number(relation.flashPromotionLimit)
  const sort = Number(relation.sort ?? 0)
  const errorKey = getFlashRelationValidationError(price, count, limit, sort, relation.product)
  if (errorKey) {
    ElMessage.warning(t(errorKey))
    return null
  }
  return { id: relation.id, payload: { ...relation, flashPromotionPrice: price, flashPromotionCount: count, flashPromotionLimit: limit, sort } }
}

type FlashRelationUpdate = Exclude<ReturnType<typeof buildFlashRelationUpdate>, null>

const confirmFlashRelationUpdate = () => ElMessageBox.confirm(
  t('dialog.confirmAction'),
  t('dialog.title'),
  { confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning' }
)

const reportFlashRelationUpdateFailure = (error: unknown) => {
  console.error('Failed to update flash product relation:', error)
  ElMessage.error(t('promotion.updateFailed'))
}

const saveFlashRelationUpdate = async (update: FlashRelationUpdate) => {
  await flashProductRelationUpdateByIdAPI(update.id, update.payload)
  editDialogVisible.value = false
  await getList()
  ElMessage.success(t('promotion.updateSuccess'))
}

const handleEditDialogConfirm = async () => {
  if (submitLoading.value) return
  const update = buildFlashRelationUpdate()
  if (!update) return
  submitLoading.value = true
  try {
    await confirmFlashRelationUpdate()
    await saveFlashRelationUpdate(update)
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') reportFlashRelationUpdateFailure(error)
  } finally {
    submitLoading.value = false
  }
}
const getDialogList = async () => {
  if (disposed) return
  const requestId = ++dialogRequestId
  dialogListLoading.value = true
  try {
    const res = await getProductListAPI(dialogData.value.listQuery)
    if (disposed || requestId !== dialogRequestId) return
    dialogData.value.list = res.data.list
    dialogData.value.total = res.data.total
  } catch (error: unknown) {
    if (disposed || requestId !== dialogRequestId) return
    console.error('Failed to load product selection list:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    if (!disposed && requestId === dialogRequestId) dialogListLoading.value = false
  }
}
</script>

<template>
  <div class="app-container">
    <el-card class="operate-container" shadow="never">
      <i class="el-icon-tickets"></i>
      <span>{{ t('role.page.dataList') }}</span>
      <el-button class="btn-add" @click="handleSelectProduct()" style="margin-left: 20px">{{ t('common.add') }}</el-button>
    </el-card>
    <div class="table-container">
      <el-table ref="productRelationTable" :data="list" style="width: 100%;" v-loading="listLoading" border>
        <el-table-column :label="t('common.id')" width="100" align="center">
          <template #default="scope">{{ scope.row.id }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.productName')" align="center">
          <template #default="scope">{{ scope.row.product.name }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.productCode')" width="140" align="center">
          <template #default="scope">NO.{{ scope.row.product.productSn }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.productPrice')" width="100" align="center">
          <template #default="scope">￥{{ scope.row.product.price }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.remainingQuantity')" width="100" align="center">
          <template #default="scope">{{ scope.row.product.stock }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.flashPrice')" width="100" align="center">
          <template #default="scope">
            <p v-if="scope.row.flashPromotionPrice !== null">
              ￥{{ scope.row.flashPromotionPrice }}
            </p>
          </template>
        </el-table-column>
        <el-table-column  :label="t('promotion.flashQuantity')" width="100" align="center">
          <template #default="scope">{{ scope.row.flashPromotionCount }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.purchaseLimit')" width="100" align="center">
          <template #default="scope">{{ scope.row.flashPromotionLimit }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.sort')" width="100" align="center">
          <template #default="scope">{{ scope.row.sort }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.actions')" width="100" align="center">
          <template #default="scope">
            <el-button size="small" type="primary" link @click="handleUpdate(scope.$index, scope.row as SmsFlashPromotionProductRelation)">{{ t('common.edit') }}
            </el-button>
            <el-button size="small" type="primary" link @click="handleDelete(scope.$index, scope.row as SmsFlashPromotionProductRelation)">{{ t('common.delete') }}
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
    <el-dialog class="responsive-dialog"  :title="t('promotion.selectProduct')" v-model="selectDialogVisible" width="min(960px, calc(100vw - 32px))">
      <el-input v-model="dialogData.listQuery.keyword" style="width: 250px;margin-bottom: 20px" size="small"
         :placeholder="t('promotion.productNameSearch')">
        <template #append>
          <el-button icon="el-icon-search" @click="handleSelectSearch()"></el-button>
        </template>
      </el-input>
      <el-table v-loading="dialogListLoading" :data="dialogData.list" @selection-change="handleDialogSelectionChange" border>
        <el-table-column type="selection" width="60" align="center"></el-table-column>
        <el-table-column  :label="t('promotion.productName')" align="center">
          <template #default="scope">{{ scope.row.name }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.productCode')" width="160" align="center">
          <template #default="scope">NO.{{ scope.row.productSn }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.productPrice')" width="120" align="center">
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
          <el-button size="small" @click="selectDialogVisible = false">{{ t('common.cancel') }}</el-button>
          <el-button size="small" type="primary"  :loading="submitLoading" @click="handleSelectDialogConfirm()">{{ t('common.confirm') }}</el-button>
        </div>
      </template>
    </el-dialog>
    <el-dialog class="responsive-dialog"  :title="t('promotion.editFlashProduct')" v-model="editDialogVisible" width="min(640px, calc(100vw - 32px))">
      <el-form :model="flashProductRelation" ref="flashProductRelationForm" label-width="150px"
        v-if="flashProductRelation?.product">
        <el-form-item  :label="t('promotion.productName')">
          <span>{{ flashProductRelation.product.name }}</span>
        </el-form-item>
        <el-form-item  :label="t('promotion.productCode')">
          <span>NO.{{ flashProductRelation.product.productSn }}</span>
        </el-form-item>
        <el-form-item  :label="t('promotion.productPrice')">
          <span>￥{{ flashProductRelation.product.price }}</span>
        </el-form-item>
        <el-form-item  :label="t('promotion.flashPrice')">
          <el-input v-model="flashProductRelation.flashPromotionPrice" class="input-width">
            <template #prepend>￥</template>
          </el-input>
        </el-form-item>
        <el-form-item  :label="t('promotion.remainingQuantity')">
          <span>{{ flashProductRelation.product.stock }}</span>
        </el-form-item>
        <el-form-item  :label="t('promotion.flashQuantity')">
          <el-input v-model="flashProductRelation.flashPromotionCount" class="input-width"></el-input>
        </el-form-item>
        <el-form-item  :label="t('promotion.purchaseLimit')">
          <el-input v-model="flashProductRelation.flashPromotionLimit" class="input-width"></el-input>
        </el-form-item>
        <el-form-item  :label="t('promotion.sort')">
          <el-input v-model="flashProductRelation.sort" class="input-width"></el-input>
        </el-form-item>
      </el-form>
      <template #footer>
        <span class="dialog-footer">
          <el-button @click="editDialogVisible = false" size="small">{{ t('common.cancel') }}</el-button>
          <el-button type="primary"  :loading="submitLoading" @click="handleEditDialogConfirm()" size="small">{{ t('common.confirm') }}</el-button>
        </span>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.operate-container {
  margin-top: 0;
}

.input-width {
  width: 200px;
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
