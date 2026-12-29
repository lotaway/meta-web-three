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
import type { PmsProduct, ProductQueryParam } from '@/types/product'
import type { ElCascaderDataVo, ElSelectDataVo } from '@/types/common'
import type { PmsSkuStock } from '@/types/skuStock'
import type { PmsProductAttribute } from '@/types/productAttr'
import { MESSAGE_DURATION_SHORT, DEFAULT_PAGE_SIZE } from '@/constants'
import { t } from '@/locales'

export const useProductManagement = () => {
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
      multipleSelection.value = []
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
  if (newValue != null && newValue.length === 2) {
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

const handleShowSkuEditDialog = async (row: PmsProduct) => {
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

const executeBatchOperation = async (type: string, ids: number[]) => {
  const handler = batchOperationHandlers[type]
  if (handler) await handler(ids)
}

const handleBatchOperate = async () => {
  const type = operateType.value
  if (!type) return showOperationMessage(t('message.selectOperationType'), 'warning')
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
  await executeBatchOperation(type, ids)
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

const handlePublishStatusChange = async (row: PmsProduct) => {
  const ids = getProductIds([row])
  if (ids.length && row.publishStatus !== undefined) await updatePublishStatus(row.publishStatus, ids)
}

const handleNewStatusChange = async (row: PmsProduct) => {
  const ids = getProductIds([row])
  if (ids.length && row.newStatus !== undefined) await updateNewStatus(row.newStatus, ids)
}

const handleRecommendStatusChange = async (row: PmsProduct) => {
  const ids = getProductIds([row])
  if (ids.length && row.recommandStatus !== undefined) await updateRecommendStatus(row.recommandStatus, ids)
}

const handleResetSearch = () => {
  selectProductCateValue.value = []
  listQuery.value = { pageNum: 1, pageSize: DEFAULT_PAGE_SIZE }
}

const handleDelete = async (row: PmsProduct) => {
  const ids = getProductIds([row])
  if (!ids.length) {
    ElMessage.error(t('message.operationFailed'))
    return
  }
  await updateDeleteStatus(1, ids)
  await getList()
}

const handleUpdateProduct = (row: PmsProduct) => {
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

  return {
    listQuery,
    list,
    total,
    listLoading,
    brandOptions,
    productCateOptions,
    selectProductCateValue,
    publishStatusOptions,
    verifyStatusOptions,
    operates,
    operateType,
    multipleSelection,
    editSkuInfo,
    getProductSkuSp,
    handleShowSkuEditDialog,
    handleSearchEditSku,
    handleEditSkuConfirm,
    handleSearchList,
    handleAddProduct,
    handleBatchOperate,
    handleSizeChange,
    handleCurrentChange,
    handleSelectionChange,
    handlePublishStatusChange,
    handleNewStatusChange,
    handleRecommendStatusChange,
    handleResetSearch,
    handleDelete,
    handleUpdateProduct,
    verifyStatusFilter
  }

}
