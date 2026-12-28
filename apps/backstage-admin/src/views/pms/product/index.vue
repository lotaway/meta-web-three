<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount, reactive, watch } from 'vue'
import { useRouter, useRoute } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import {
  getProductListAPI,
  productUpdateDeleteStatusAPI,
  productUpdateNewStatusAPI,
  productUpdateRecommendStatusAPI,
  productUpdatePublishStatusAPI
} from '@/apis/product'
import { getSkuListByPidAPI, skuUpdateByPidAPI } from '@/apis/skuStock'
import { getProductAttributeListAPI } from '@/apis/productAttr'
import { getBrandListAPI } from '@/apis/brand'
import { getProductCategoryListWithChildrenAPI } from '@/apis/productCate'
import { Search, Tickets, Edit } from '@element-plus/icons-vue'
import type { PmsProduct, ProductQueryParam } from '@/types/product'
import type { ElCascaderDataVo, ElSelectDataVo } from '@/types/common'
import type { PmsSkuStock } from '@/types/skuStock'
import type { PmsProductAttribute } from '@/types/productAttr'
import { MESSAGE_DURATION_SHORT, DEFAULT_PAGE_SIZE, PAGE_SIZE_OPTIONS } from '@/constants'
import { t } from '@/locales'

const router = useRouter()
const route = useRoute()

const listQuery = ref<ProductQueryParam>({
  pageNum: 1,
  pageSize: DEFAULT_PAGE_SIZE
})
const list = ref<PmsProduct[]>([])
const total = ref(0)
let disposed = false
let listRequestId = 0
let brandRequestId = 0
let categoryRequestId = 0
let skuRequestId = 0
let skuSearchRequestId = 0
const listLoading = ref(true)
const getList = async () => {
  if (disposed) return
  const requestId = ++listRequestId
  const params = { ...listQuery.value }
  listLoading.value = true
  try {
    const response = await getProductListAPI(params)
    if (!disposed && requestId === listRequestId) {
      list.value = response.data.list
      total.value = response.data.total
      selectedProducts.value = []
    }
  } catch (error: unknown) {
    if (!disposed && requestId === listRequestId) {
      console.error('Failed to load products:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}
const brandOptions = ref<ElSelectDataVo[]>([])
const getBrandList = async () => {
  const requestId = ++brandRequestId
  try {
    const res = await getBrandListAPI({ pageNum: 1, pageSize: 100 })
    if (!disposed && requestId === brandRequestId) {
      brandOptions.value = res.data.list
        .filter((item): item is typeof item & { id: number } => Number.isSafeInteger(item.id) && Number(item.id) > 0)
        .map(item => ({ label: item.name, value: item.id }))
    }
  } catch (error: unknown) {
    if (!disposed && requestId === brandRequestId) {
      console.error('Failed to load product brands:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  }
}
const productCateOptions = ref<ElCascaderDataVo[]>([])
const selectProductCateValue = ref([])
const getProductCateList = async () => {
  const requestId = ++categoryRequestId
  try {
    const res = await getProductCategoryListWithChildrenAPI()
    if (disposed || requestId !== categoryRequestId) return
    productCateOptions.value = res.data.flatMap(item => {
      const id = item.id
      if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) return []
      const children = item.children?.flatMap(child => {
        const childId = child.id
        return typeof childId === 'number' && Number.isSafeInteger(childId) && childId > 0
          ? [{ label: child.name, value: childId }]
          : []
      })
      return [{ label: item.name, value: id, children }]
    })
  } catch (error: unknown) {
    if (!disposed && requestId === categoryRequestId) {
      console.error('Failed to load product categories:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  }
}
const publishStatusOptions = ref([
  { value: 1, label: t('product.onSale') },
  { value: 0, label: t('product.offSale') }
])
const verifyStatusOptions = ref([
  { value: 1, label: t('product.verifyPassed') },
  { value: 0, label: t('product.notVerified') }
])

watch(selectProductCateValue, (newValue) => {
  if (newValue != null && newValue.length == 2) {
    listQuery.value.productCategoryId = newValue[1]
  } else {
    listQuery.value.productCategoryId = undefined
  }
}, { immediate: true })

onMounted(() => {
  const brandId = Number(route.query.brandId)
  if (Number.isSafeInteger(brandId) && brandId > 0) listQuery.value.brandId = brandId
  getList()
  getBrandList()
  getProductCateList()
})

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
  brandRequestId += 1
  categoryRequestId += 1
  skuRequestId += 1
  skuSearchRequestId += 1
})

const operates = ref([
  { label: t('product.productOnSale'), value: 'publishOn' },
  { label: t('product.productOffSale'), value: 'publishOff' },
  { label: t('product.setRecommend'), value: 'recommendOn' },
  { label: t('product.cancelRecommend'), value: 'recommendOff' },
  { label: t('product.setNew'), value: 'newOn' },
  { label: t('product.cancelNew'), value: 'newOff' },
  { label: t('product.moveToRecycleBin'), value: 'recycle' }
])
const operateType = ref<string>()
const multipleSelection = ref<PmsProduct[]>([])

const editSkuInfo = reactive({
  dialogVisible: false,
  productId: 0,
  productSn: '',
  productAttributeCategoryId: 0,
  stockList: [] as PmsSkuStock[],
  productAttr: [] as PmsProductAttribute[],
  keyword: undefined
})

const getProductSkuSp = (row: PmsSkuStock, index: number) => {
  if (!row.spData) return ''
  try {
    const parsed: unknown = JSON.parse(row.spData)
    if (!Array.isArray(parsed)) return ''
    const item: unknown = parsed[index]
    if (typeof item !== 'object' || item === null || !('value' in item)) return ''
    return typeof item.value === 'string' || typeof item.value === 'number' ? String(item.value) : ''
  } catch (error: unknown) {
    console.error('Failed to parse product SKU attributes:', error)
    return ''
  }
}

const handleShowSkuEditDialog = async (index: number, row: PmsProduct) => {
  const productId = row.id
  if (!Number.isSafeInteger(productId) || !productId || productId <= 0) {
    ElMessage.error(t('message.operationFailed'))
    return
  }
  const requestId = ++skuRequestId
  skuSearchRequestId += 1
  editSkuInfo.dialogVisible = true
  editSkuInfo.productId = productId
  editSkuInfo.productSn = row.productSn
  editSkuInfo.productAttributeCategoryId = row.productAttributeCategoryId || 0
  editSkuInfo.keyword = undefined
  editSkuInfo.stockList = []
  editSkuInfo.productAttr = []
  try {
    const resp = await getSkuListByPidAPI(productId, { keyword: undefined })
    if (disposed || requestId !== skuRequestId || editSkuInfo.productId !== productId) return
    editSkuInfo.stockList = resp.data
    if (row.productAttributeCategoryId) {
      const res2 = await getProductAttributeListAPI(row.productAttributeCategoryId, { pageNum: 1, pageSize: 10, type: 0 })
      if (disposed || requestId !== skuRequestId || editSkuInfo.productId !== productId) return
      editSkuInfo.productAttr = res2.data.list
    }
  } catch (error: unknown) {
    if (!disposed && requestId === skuRequestId) {
      console.error('Failed to load product SKU editor:', error)
      ElMessage.error(t('message.operationFailed'))
      editSkuInfo.dialogVisible = false
    }
  }
}

const handleSearchEditSku = async () => {
  const productId = editSkuInfo.productId
  if (!Number.isSafeInteger(productId) || productId <= 0) return
  const requestId = ++skuSearchRequestId
  try {
    const response = await getSkuListByPidAPI(productId, { keyword: editSkuInfo.keyword })
    if (!disposed && requestId === skuSearchRequestId && productId === editSkuInfo.productId) {
      editSkuInfo.stockList = response.data
    }
  } catch (error: unknown) {
    if (!disposed && requestId === skuSearchRequestId) {
      console.error('Failed to search product SKUs:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  }
}

const showOperationMessage = (message: string, type: 'warning' | 'success') => {
  ElMessage({ message, type, duration: MESSAGE_DURATION_SHORT })
}

const handleEditSkuConfirm = async () => {
  if (!editSkuInfo.stockList.length) {
    showOperationMessage(t('message.noSkuInfo'), 'warning')
    return
  }
  if (!Number.isSafeInteger(editSkuInfo.productId) || editSkuInfo.productId <= 0) {
    ElMessage.error(t('message.operationFailed'))
    return
  }
  try {
    await ElMessageBox.confirm(t('message.confirmModify'), t('common.warning'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await skuUpdateByPidAPI(editSkuInfo.productId, editSkuInfo.stockList)
    showOperationMessage(t('message.modifySuccess'), 'success')
    editSkuInfo.dialogVisible = false
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to update product SKUs:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  }
}

const handleSearchList = () => {
  listQuery.value.pageNum = 1
  getList()
}

const handleAddProduct = () => {
  router.push({ path: '/pms/addProduct' })
}

const batchOperationHandlers: Record<string, (ids: number[]) => Promise<void>> = {
  publishOn: ids => updatePublishStatus(1, ids),
  publishOff: ids => updatePublishStatus(0, ids),
  recommendOn: ids => updateRecommendStatus(1, ids),
  recommendOff: ids => updateRecommendStatus(0, ids),
  newOn: ids => updateNewStatus(1, ids),
  newOff: ids => updateNewStatus(0, ids),
  recycle: ids => updateDeleteStatus(1, ids)
}

const confirmBatchOperation = () => ElMessageBox.confirm(t('message.confirmBatchOperation'), t('common.warning'), {
  confirmButtonText: t('common.confirm'),
  cancelButtonText: t('common.cancel'),
  type: 'warning'
})

const getProductIds = (products: PmsProduct[]) => products.flatMap(product =>
  typeof product.id === 'number' && Number.isSafeInteger(product.id) && product.id > 0 ? [product.id] : []
)

const getSelectedProductIds = () => multipleSelection.value.flatMap(item =>
  typeof item.id === 'number' && Number.isSafeInteger(item.id) && item.id > 0 ? [item.id] : []
)

const executeBatchOperation = async (ids: number[]) => {
  const handler = batchOperationHandlers[operateType.value]
  if (handler) await handler(ids)
}

const handleBatchOperate = async () => {
  if (!operateType.value) return showOperationMessage(t('message.selectOperationType'), 'warning')
  if (!multipleSelection.value.length) return showOperationMessage(t('message.selectOperateProduct'), 'warning')
  try {
    await confirmBatchOperation()
  } catch {
    return
  }
  const ids = getSelectedProductIds()
  if (!ids.length) {
    showOperationMessage(t('message.selectOperateProduct'), 'warning')
    return
  }
  await executeBatchOperation(ids)
  await getList()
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

const handleSelectionChange = (val: PmsProduct[]) => {
  multipleSelection.value = val
}

const handlePublishStatusChange = async (index: number, row: PmsProduct) => {
  const ids = getProductIds([row])
  if (ids.length && row.publishStatus !== undefined) await updatePublishStatus(row.publishStatus, ids)
}

const handleNewStatusChange = async (index: number, row: PmsProduct) => {
  const ids = getProductIds([row])
  if (ids.length && row.newStatus !== undefined) await updateNewStatus(row.newStatus, ids)
}

const handleRecommendStatusChange = async (index: number, row: PmsProduct) => {
  const ids = getProductIds([row])
  if (ids.length && row.recommandStatus !== undefined) await updateRecommendStatus(row.recommandStatus, ids)
}

const handleResetSearch = () => {
  selectProductCateValue.value = []
  listQuery.value = { pageNum: 1, pageSize: DEFAULT_PAGE_SIZE }
}

const handleDelete = async (index: number, row: PmsProduct) => {
  const ids = getProductIds([row])
  if (!ids.length) {
    ElMessage.error(t('message.operationFailed'))
    return
  }
  await updateDeleteStatus(1, ids)
  await getList()
}

const handleUpdateProduct = (index: number, row: PmsProduct) => {
  const ids = getProductIds([row])
  if (ids.length) router.push({ path: '/pms/updateProduct', query: { id: ids[0] } })
}

const updatePublishStatus = async (publishStatus: number, ids: number[]) => {
  if (!ids.length) return
  try {
    await productUpdatePublishStatusAPI({ ids: ids.join(','), publishStatus })
    ElMessage({ message: t('message.modifySuccess'), type: 'success', duration: MESSAGE_DURATION_SHORT })
  } catch (error: unknown) {
    console.error('Failed to update product publish status:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const updateNewStatus = async (newStatus: number, ids: number[]) => {
  if (!ids.length) return
  try {
    await productUpdateNewStatusAPI({ ids: ids.join(','), newStatus })
    ElMessage({ message: t('message.modifySuccess'), type: 'success', duration: MESSAGE_DURATION_SHORT })
  } catch (error: unknown) {
    console.error('Failed to update product new status:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const updateRecommendStatus = async (recommendStatus: number, ids: number[]) => {
  if (!ids.length) return
  try {
    await productUpdateRecommendStatusAPI({ ids: ids.join(','), recommendStatus })
    ElMessage({ message: t('message.modifySuccess'), type: 'success', duration: MESSAGE_DURATION_SHORT })
  } catch (error: unknown) {
    console.error('Failed to update product recommendation status:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const updateDeleteStatus = async (deleteStatus: number, ids: number[]) => {
  if (!ids.length) return
  try {
    await productUpdateDeleteStatusAPI({ ids: ids.join(','), deleteStatus })
    ElMessage({ message: t('message.deleteSuccess'), type: 'success', duration: MESSAGE_DURATION_SHORT })
  } catch (error: unknown) {
    console.error('Failed to update product delete status:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const verifyStatusFilter = (value: number) => {
  if (value === 1) {
    return t('product.verifyPassed')
  } else {
    return t('product.notVerified')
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
        <span>{{ t('product.filterSearch') }}</span>
        <el-button style="float: right" @click="handleSearchList()" type="primary">
          {{ t('product.queryResult') }}
        </el-button>
        <el-button style="float: right;margin-right: 15px" @click="handleResetSearch()">
          {{ t('product.reset') }}
        </el-button>
      </div>
      <div style="margin-top: 20px">
        <el-form :inline="true" :model="listQuery" label-width="140px">
          <el-form-item :label="t('product.productName') + '：'">
            <el-input style="width: 203px" v-model="listQuery.keyword" :placeholder="t('product.productName')"></el-input>
          </el-form-item>
          <el-form-item :label="t('product.productSn') + '：'">
            <el-input style="width: 203px" v-model="listQuery.productSn" :placeholder="t('product.productSn')"></el-input>
          </el-form-item>
          <el-form-item :label="t('product.productCategory') + '：'">
            <el-cascader clearable v-model="selectProductCateValue" :options="productCateOptions">
            </el-cascader>
          </el-form-item>
          <el-form-item :label="t('product.brand') + '：'">
            <el-select v-model="listQuery.brandId" :placeholder="t('product.selectBrand')" clearable style="width: 203px;">
              <el-option v-for="item in brandOptions" :key="item.value" :label="item.label" :value="item.value">
              </el-option>
            </el-select>
          </el-form-item>
          <el-form-item :label="t('product.onSale') + '：'">
            <el-select v-model="listQuery.publishStatus" :placeholder="t('product.all')" clearable style="width: 203px;">
              <el-option v-for="item in publishStatusOptions" :key="item.value" :label="item.label" :value="item.value">
              </el-option>
            </el-select>
          </el-form-item>
          <el-form-item :label="t('product.verifyStatus') + '：'">
            <el-select v-model="listQuery.verifyStatus" :placeholder="t('product.all')" clearable style="width: 203px;">
              <el-option v-for="item in verifyStatusOptions" :key="item.value" :label="item.label" :value="item.value">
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
      <span>{{ t('product.dataList') }}</span>
      <el-button class="btn-add" @click="handleAddProduct()">
        {{ t('common.add') }}
      </el-button>
    </el-card>
    <div class="table-container">
      <el-table ref="productTable" :data="list" style="width: 100%" @selection-change="handleSelectionChange"
        v-loading="listLoading" border>
        <el-table-column type="selection" width="60" align="center"></el-table-column>
        <el-table-column :label="t('common.id')" width="100" align="center">
          <template #default="scope">{{ scope.row.id }}</template>
        </el-table-column>
        <el-table-column :label="t('product.productImage')" width="120" align="center">
          <template #default="scope"><img style="height: 80px" :src="scope.row.pic" :alt="scope.row.name"></template>
        </el-table-column>
        <el-table-column :label="t('product.productName')" align="center">
          <template #default="scope">
            <p>{{ scope.row.name }}</p>
            <p>{{ t('product.brand') }}：{{ scope.row.brandName }}</p>
          </template>
        </el-table-column>
        <el-table-column :label="t('product.priceSn')" width="120" align="center">
          <template #default="scope">
            <p>{{ t('product.price') }}：￥{{ scope.row.price }}</p>
            <p>{{ t('product.sn') }}：{{ scope.row.productSn }}</p>
          </template>
        </el-table-column>
        <el-table-column :label="t('product.tag')" width="140" align="center">
          <template #default="scope">
            <p style="margin: 6px 0px;">{{ t('product.onSale') }}：
              <el-switch @change="handlePublishStatusChange(scope.$index, scope.row as PmsProduct)" :active-value="1"
                :inactive-value="0" v-model="scope.row.publishStatus">
              </el-switch>
            </p>
            <p style="margin: 6px 0px;">{{ t('product.new') }}：
              <el-switch @change="handleNewStatusChange(scope.$index, scope.row as PmsProduct)" :active-value="1" :inactive-value="0"
                v-model="scope.row.newStatus">
              </el-switch>
            </p>
            <p style="margin: 6px 0px;">{{ t('product.recommended') }}：
              <el-switch @change="handleRecommendStatusChange(scope.$index, scope.row as PmsProduct)" :active-value="1"
                :inactive-value="0" v-model="scope.row.recommandStatus">
              </el-switch>
            </p>
          </template>
        </el-table-column>
        <el-table-column :label="t('product.sort')" width="100" align="center">
          <template #default="scope">{{ scope.row.sort }}</template>
        </el-table-column>
        <el-table-column :label="t('product.skuStock')" width="100" align="center">
          <template #default="scope">
            <el-button type="primary" :icon="Edit" size="large"
              @click="handleShowSkuEditDialog(scope.$index, scope.row as PmsProduct)" circle></el-button>
          </template>
        </el-table-column>
        <el-table-column :label="t('product.sales')" width="100" align="center">
          <template #default="scope">{{ scope.row.sale }}</template>
        </el-table-column>
        <el-table-column :label="t('product.verifyStatus')" width="100" align="center">
          <template #default="scope">
            <p>{{ verifyStatusFilter(scope.row.verifyStatus) }}</p>
          </template>
        </el-table-column>
        <el-table-column :label="t('product.operation')" width="160" align="center">
          <template #default="scope">
            <p>
              <el-button size="small" @click="handleUpdateProduct(scope.$index, scope.row as PmsProduct)">
                {{ t('common.edit') }}
              </el-button>
            </p>
            <p>
              <el-button size="small" type="danger" @click="handleDelete(scope.$index, scope.row as PmsProduct)">
                {{ t('common.delete') }}
              </el-button>
            </p>
          </template>
        </el-table-column>
      </el-table>
    </div>
    <div class="batch-operate-container">
      <el-select v-model="operateType" :placeholder="t('product.batchOperate')">
        <el-option v-for="item in operates" :key="item.value" :label="item.label" :value="item.value">
        </el-option>
      </el-select>
      <el-button style="margin-left: 20px" class="search-button" @click="handleBatchOperate()" type="primary">
        {{ t('common.confirm') }}
      </el-button>
    </div>
    <div class="pagination-container">
      <el-pagination background @size-change="handleSizeChange" @current-change="handleCurrentChange"
        layout="total, sizes,prev, pager, next,jumper" :page-size="listQuery.pageSize" :page-sizes="PAGE_SIZE_OPTIONS"
        v-model:current-page="listQuery.pageNum" :total="total">
      </el-pagination>
    </div>
    <el-dialog :title="t('dialog.editProductInfo')" v-model="editSkuInfo.dialogVisible" width="40%">
      <span>{{ t('dialog.productSn') }}：</span>
      <span>{{ editSkuInfo.productSn }}</span>
      <el-input :placeholder="t('dialog.searchBySkuCode')" v-model="editSkuInfo.keyword" style="width: 60%;margin-left: 20px">
        <template #append>
          <el-button :icon="Search" @click="handleSearchEditSku"></el-button>
        </template>
      </el-input>
      <el-table style="width: 100%;margin-top: 20px" :data="editSkuInfo.stockList" border>
        <el-table-column :label="t('dialog.skuCode')" align="center">
          <template #default="scope">
            <el-input v-model="scope.row.skuCode"></el-input>
          </template>
        </el-table-column>
        <el-table-column v-for="(item, index) in editSkuInfo.productAttr" :label="item.name" :key="item.id"
          align="center">
          <template #default="scope">
            {{ getProductSkuSp(scope.row, index) }}
          </template>
        </el-table-column>
        <el-table-column :label="t('dialog.salePrice')" width="80" align="center">
          <template #default="scope">
            <el-input v-model="scope.row.price"></el-input>
          </template>
        </el-table-column>
        <el-table-column :label="t('dialog.productStock')" width="80" align="center">
          <template #default="scope">
            <el-input v-model="scope.row.stock"></el-input>
          </template>
        </el-table-column>
        <el-table-column :label="t('dialog.lowStockWarning')" width="100" align="center">
          <template #default="scope">
            <el-input v-model="scope.row.lowStock"></el-input>
          </template>
        </el-table-column>
      </el-table>
      <template #footer>
        <span class="dialog-footer">
          <el-button @click="editSkuInfo.dialogVisible = false">{{ t('common.cancel') }}</el-button>
          <el-button type="primary" @click="handleEditSkuConfirm">{{ t('common.confirm') }}</el-button>
        </span>
      </template>
    </el-dialog>
  </div>
</template>
