import { ref, onMounted, onBeforeUnmount, reactive, watch, type Ref } from 'vue'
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

type DisposedRef = Ref<boolean>
type ProductCategoryNode = {
  id?: unknown
  name: string
  children?: Array<{ id?: unknown; name: string }>
}

function getPositiveId(value: unknown) {
  return typeof value === 'number' && Number.isSafeInteger(value) && value > 0 ? value : null
}

function toProductCategoryOption(item: ProductCategoryNode): ElCascaderDataVo[] {
  const id = getPositiveId(item.id)
  if (id === null) return []
  const children = item.children?.flatMap(child => {
    const childId = getPositiveId(child.id)
    return childId === null ? [] : [{ label: child.name, value: childId }]
  })
  return [{ label: item.name, value: id, children }]
}

function useProductListState() {
  const listQuery = ref<ProductQueryParam>({ pageNum: 1, pageSize: DEFAULT_PAGE_SIZE })
  const list = ref<PmsProduct[]>([])
  const total = ref(0)
  const listLoading = ref(true)
  const multipleSelection = ref<PmsProduct[]>([])
  return { listQuery, list, total, listLoading, multipleSelection }
}

type ProductListState = ReturnType<typeof useProductListState>

function applyProductList(state: ProductListState, response: Awaited<ReturnType<typeof getProductListAPI>>) {
  state.list.value = response.data.list
  state.total.value = response.data.total
  state.multipleSelection.value = []
}

function reportProductListFailure(error: unknown) {
  console.error('Failed to load products:', error)
  ElMessage.error(t('message.operationFailed'))
}

function useProductListLoader(disposed: DisposedRef, state: ProductListState) {
  let requestId = 0
  const getList = async () => {
    if (disposed.value) return
    const currentRequestId = ++requestId
    state.listLoading.value = true
    try {
      const response = await getProductListAPI({ ...state.listQuery.value })
      if (!disposed.value && currentRequestId === requestId) applyProductList(state, response)
    } catch (error: unknown) {
      if (!disposed.value && currentRequestId === requestId) reportProductListFailure(error)
    } finally {
      if (!disposed.value && currentRequestId === requestId) state.listLoading.value = false
    }
  }
  return getList
}

function useProductListController(disposed: DisposedRef) {
  const state = useProductListState()
  const getList = useProductListLoader(disposed, state)
  const handleSearchList = () => { state.listQuery.value.pageNum = 1; void getList() }
  const handleSizeChange = (value: number) => {
    state.listQuery.value.pageNum = 1
    state.listQuery.value.pageSize = value
    void getList()
  }
  const handleCurrentChange = (value: number) => {
    state.listQuery.value.pageNum = value
    void getList()
  }
  const handleSelectionChange = (value: PmsProduct[]) => { state.multipleSelection.value = value }
  return { ...state, getList, handleSearchList, handleSizeChange, handleCurrentChange, handleSelectionChange }
}

function useProductFilterState() {
  const brandOptions = ref<ElSelectDataVo[]>([])
  const productCateOptions = ref<ElCascaderDataVo[]>([])
  const selectProductCateValue = ref<number[]>([])
  const publishStatusOptions = ref([
    { value: 1, label: t('product.onSale') },
    { value: 0, label: t('product.offSale') }
  ])
  const verifyStatusOptions = ref([
    { value: 1, label: t('product.verifyPassed') },
    { value: 0, label: t('product.notVerified') }
  ])
  return { brandOptions, productCateOptions, selectProductCateValue, publishStatusOptions, verifyStatusOptions }
}

type ProductFilterState = ReturnType<typeof useProductFilterState>

function reportProductFilterFailure(error: unknown, message: string) {
  console.error(message, error)
  ElMessage.error(t('message.operationFailed'))
}

function useBrandOptionsLoader(disposed: DisposedRef, state: ProductFilterState) {
  let requestId = 0
  const getBrandList = async () => {
    const currentRequestId = ++requestId
    try {
      const response = await getBrandListAPI({ pageNum: 1, pageSize: 100 })
      if (!disposed.value && currentRequestId === requestId) {
        state.brandOptions.value = response.data.list.flatMap(item => {
          const id = getPositiveId(item.id)
          return id === null ? [] : [{ label: item.name, value: id }]
        })
      }
    } catch (error: unknown) {
      if (!disposed.value && currentRequestId === requestId) reportProductFilterFailure(error, 'Failed to load product brands:')
    }
  }
  return getBrandList
}

function useCategoryOptionsLoader(disposed: DisposedRef, state: ProductFilterState) {
  let requestId = 0
  const getProductCateList = async () => {
    const currentRequestId = ++requestId
    try {
      const response = await getProductCategoryListWithChildrenAPI()
      if (!disposed.value && currentRequestId === requestId) {
        state.productCateOptions.value = response.data.flatMap(toProductCategoryOption)
      }
    } catch (error: unknown) {
      if (!disposed.value && currentRequestId === requestId) reportProductFilterFailure(error, 'Failed to load product categories:')
    }
  }
  return getProductCateList
}

function useProductFilterLoader(disposed: DisposedRef, state: ProductFilterState) {
  return {
    getBrandList: useBrandOptionsLoader(disposed, state),
    getProductCateList: useCategoryOptionsLoader(disposed, state)
  }
}

function useProductFilterController(disposed: DisposedRef, listQuery: Ref<ProductQueryParam>) {
  const state = useProductFilterState()
  const loaders = useProductFilterLoader(disposed, state)
  watch(state.selectProductCateValue, value => {
    listQuery.value.productCategoryId = value.length === 2 ? value[1] : undefined
  }, { immediate: true })
  const handleResetSearch = () => {
    state.selectProductCateValue.value = []
    listQuery.value = { pageNum: 1, pageSize: DEFAULT_PAGE_SIZE }
  }
  return { ...state, ...loaders, handleResetSearch }
}

function useProductSkuState() {
  const editSkuInfo = reactive({
    dialogVisible: false,
    productId: 0,
    productSn: '',
    productAttributeCategoryId: 0,
    stockList: [] as PmsSkuStock[],
    productAttr: [] as PmsProductAttribute[],
    keyword: undefined as string | undefined
  })
  return { editSkuInfo }
}

type ProductSkuState = ReturnType<typeof useProductSkuState>

function getProductSkuSp(row: PmsSkuStock, index: number) {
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

function isCurrentSkuRequest(disposed: DisposedRef, state: ProductSkuState, productId: number, requestId: number, currentRequestId: Ref<number>) {
  return !disposed.value && requestId === currentRequestId.value && state.editSkuInfo.productId === productId
}

function resetSkuEditor(state: ProductSkuState, row: PmsProduct, productId: number) {
  Object.assign(state.editSkuInfo, {
    dialogVisible: true,
    productId,
    productSn: row.productSn,
    productAttributeCategoryId: row.productAttributeCategoryId || 0,
    keyword: undefined,
    stockList: [],
    productAttr: []
  })
}

async function loadSkuAttributes(disposed: DisposedRef, state: ProductSkuState, row: PmsProduct, productId: number, requestId: number, currentRequestId: Ref<number>) {
  if (!row.productAttributeCategoryId) return
  const response = await getProductAttributeListAPI(row.productAttributeCategoryId, { pageNum: 1, pageSize: 10, type: 0 })
  if (isCurrentSkuRequest(disposed, state, productId, requestId, currentRequestId)) state.editSkuInfo.productAttr = response.data.list
}

function reportSkuLoadFailure(error: unknown, state: ProductSkuState) {
  console.error('Failed to load product SKU editor:', error)
  ElMessage.error(t('message.operationFailed'))
  state.editSkuInfo.dialogVisible = false
}

async function loadSkuEditor(disposed: DisposedRef, state: ProductSkuState, row: PmsProduct, productId: number, requestId: number, currentRequestId: Ref<number>) {
  try {
    const response = await getSkuListByPidAPI(productId, { keyword: undefined })
    if (!isCurrentSkuRequest(disposed, state, productId, requestId, currentRequestId)) return
    state.editSkuInfo.stockList = response.data
    await loadSkuAttributes(disposed, state, row, productId, requestId, currentRequestId)
  } catch (error: unknown) {
    if (isCurrentSkuRequest(disposed, state, productId, requestId, currentRequestId)) reportSkuLoadFailure(error, state)
  }
}

function showOperationMessage(message: string, type: 'warning' | 'success') {
  ElMessage({ message, type, duration: MESSAGE_DURATION_SHORT })
}

function useSkuEditorOpen(
  disposed: DisposedRef,
  state: ProductSkuState,
  skuRequestIdRef: Ref<number>,
  skuSearchRequestIdRef: Ref<number>
) {
  return async (row: PmsProduct) => {
    const productId = getPositiveId(row.id)
    if (productId === null) return ElMessage.error(t('message.operationFailed'))
    const requestId = ++skuRequestIdRef.value
    skuSearchRequestIdRef.value += 1
    resetSkuEditor(state, row, productId)
    await loadSkuEditor(disposed, state, row, productId, requestId, skuRequestIdRef)
  }
}

function useSkuSearch(disposed: DisposedRef, state: ProductSkuState, requestIdRef: Ref<number>) {
  return async () => {
    const productId = state.editSkuInfo.productId
    if (!Number.isSafeInteger(productId) || productId <= 0) return
    const requestId = ++requestIdRef.value
    try {
      const response = await getSkuListByPidAPI(productId, { keyword: state.editSkuInfo.keyword })
      if (!disposed.value && requestId === requestIdRef.value && productId === state.editSkuInfo.productId) state.editSkuInfo.stockList = response.data
    } catch (error: unknown) {
      if (!disposed.value && requestId === requestIdRef.value) reportSkuSearchFailure(error)
    }
  }
}

function reportSkuSearchFailure(error: unknown) {
  console.error('Failed to search product SKUs:', error)
  ElMessage.error(t('message.operationFailed'))
}

function validateSkuEditor(state: ProductSkuState) {
  if (!state.editSkuInfo.stockList.length) {
    showOperationMessage(t('message.noSkuInfo'), 'warning')
    return false
  }
  if (!Number.isSafeInteger(state.editSkuInfo.productId) || state.editSkuInfo.productId <= 0) {
    ElMessage.error(t('message.operationFailed'))
    return false
  }
  return true
}

async function saveSkuEditor(state: ProductSkuState) {
  await skuUpdateByPidAPI(state.editSkuInfo.productId, state.editSkuInfo.stockList)
  showOperationMessage(t('message.modifySuccess'), 'success')
  state.editSkuInfo.dialogVisible = false
}

function reportSkuSaveFailure(error: unknown) {
  if (error === 'cancel' || error === 'close') return
  console.error('Failed to update product SKUs:', error)
  ElMessage.error(t('message.operationFailed'))
}

function useSkuSave(state: ProductSkuState) {
  return async () => {
    if (!validateSkuEditor(state)) return
    try {
      await ElMessageBox.confirm(t('message.confirmModify'), t('common.warning'), {
        confirmButtonText: t('common.confirm'),
        cancelButtonText: t('common.cancel'),
        type: 'warning'
      })
      await saveSkuEditor(state)
    } catch (error: unknown) {
      reportSkuSaveFailure(error)
    }
  }
}

function useProductSkuController(disposed: DisposedRef) {
  const state = useProductSkuState()
  const skuRequestIdRef = ref(0)
  const skuSearchRequestIdRef = ref(0)
  const handleShowSkuEditDialog = useSkuEditorOpen(disposed, state, skuRequestIdRef, skuSearchRequestIdRef)
  const handleSearchEditSku = useSkuSearch(disposed, state, skuSearchRequestIdRef)
  const handleEditSkuConfirm = useSkuSave(state)
  return { ...state, getProductSkuSp, handleShowSkuEditDialog, handleSearchEditSku, handleEditSkuConfirm }
}

function getProductIds(products: PmsProduct[]) {
  return products.flatMap(product => {
    const id = getPositiveId(product.id)
    return id === null ? [] : [id]
  })
}

function showProductOperationFailure(error: unknown) {
  console.error('Failed to update product status:', error)
  ElMessage.error(t('message.operationFailed'))
}

async function runProductStatusUpdate(ids: number[], action: () => Promise<unknown>, successKey: string): Promise<boolean> {
  if (!ids.length) return false
  try {
    await action()
    ElMessage({ message: t(successKey), type: 'success', duration: MESSAGE_DURATION_SHORT })
    return true
  } catch (error: unknown) {
    showProductOperationFailure(error)
    return false
  }
}

type ProductListController = ReturnType<typeof useProductListController>

function useProductStatusActions() {
  const updatePublishStatus = (status: number, ids: number[]) =>
    runProductStatusUpdate(ids, () => productUpdatePublishStatusAPI({ ids: ids.join(','), publishStatus: status }), 'message.modifySuccess')
  const updateNewStatus = (status: number, ids: number[]) =>
    runProductStatusUpdate(ids, () => productUpdateNewStatusAPI({ ids: ids.join(','), newStatus: status }), 'message.modifySuccess')
  const updateRecommendStatus = (status: number, ids: number[]) =>
    runProductStatusUpdate(ids, () => productUpdateRecommendStatusAPI({ ids: ids.join(','), recommendStatus: status }), 'message.modifySuccess')
  const updateDeleteStatus = (status: number, ids: number[]) =>
    runProductStatusUpdate(ids, () => productUpdateDeleteStatusAPI({ ids: ids.join(','), deleteStatus: status }), 'message.deleteSuccess')
  return { updatePublishStatus, updateNewStatus, updateRecommendStatus, updateDeleteStatus }
}

type ProductStatusActions = ReturnType<typeof useProductStatusActions>

function createBatchOperationHandlers(actions: ProductStatusActions) {
  return {
    publishOn: (ids: number[]) => actions.updatePublishStatus(1, ids),
    publishOff: (ids: number[]) => actions.updatePublishStatus(0, ids),
    recommendOn: (ids: number[]) => actions.updateRecommendStatus(1, ids),
    recommendOff: (ids: number[]) => actions.updateRecommendStatus(0, ids),
    newOn: (ids: number[]) => actions.updateNewStatus(1, ids),
    newOff: (ids: number[]) => actions.updateNewStatus(0, ids),
    recycle: (ids: number[]) => actions.updateDeleteStatus(1, ids)
  }
}

async function confirmProductBatchOperation() {
  await ElMessageBox.confirm(t('message.confirmBatchOperation'), t('common.warning'), {
    confirmButtonText: t('common.confirm'),
    cancelButtonText: t('common.cancel'),
    type: 'warning'
  })
}

function useProductBatchState() {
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
  return { operates, operateType }
}

function useProductBatchHandler(
  list: ProductListController,
  operateType: Ref<string | undefined>,
  handlers: ReturnType<typeof createBatchOperationHandlers>
) {
  return async () => {
    if (!operateType.value) return showOperationMessage(t('message.selectOperationType'), 'warning')
    if (!list.multipleSelection.value.length) return showOperationMessage(t('message.selectOperateProduct'), 'warning')
    try {
      await confirmProductBatchOperation()
    } catch {
      return
    }
    const ids = getProductIds(list.multipleSelection.value)
    if (!ids.length) return showOperationMessage(t('message.selectOperateProduct'), 'warning')
    const action = handlers[operateType.value as keyof typeof handlers]
    if (action && await action(ids)) await list.getList()
  }
}

function useProductBatchActions(list: ProductListController, actions: ProductStatusActions) {
  const state = useProductBatchState()
  const handlers = createBatchOperationHandlers(actions)
  const handleBatchOperate = useProductBatchHandler(list, state.operateType, handlers)
  return { ...state, handleBatchOperate }
}

function useProductRowStatusActions(actions: ProductStatusActions) {
  const handlePublishStatusChange = async (row: PmsProduct) => {
    const ids = getProductIds([row])
    if (ids.length && row.publishStatus !== undefined) await actions.updatePublishStatus(row.publishStatus, ids)
  }
  const handleNewStatusChange = async (row: PmsProduct) => {
    const ids = getProductIds([row])
    if (ids.length && row.newStatus !== undefined) await actions.updateNewStatus(row.newStatus, ids)
  }
  const handleRecommendStatusChange = async (row: PmsProduct) => {
    const ids = getProductIds([row])
    if (ids.length && row.recommandStatus !== undefined) await actions.updateRecommendStatus(row.recommandStatus, ids)
  }
  return { handlePublishStatusChange, handleNewStatusChange, handleRecommendStatusChange }
}

function useProductRowNavigationActions(router: ReturnType<typeof useRouter>, list: ProductListController, actions: ProductStatusActions) {
  const handleDelete = async (row: PmsProduct) => {
    const ids = getProductIds([row])
    if (!ids.length) return ElMessage.error(t('message.operationFailed'))
    if (await actions.updateDeleteStatus(1, ids)) await list.getList()
  }
  const handleUpdateProduct = (row: PmsProduct) => {
    const ids = getProductIds([row])
    if (ids.length) router.push({ path: '/pms/updateProduct', query: { id: ids[0] } })
  }
  const handleAddProduct = () => router.push({ path: '/pms/addProduct' })
  const verifyStatusFilter = (value: number) => value === 1 ? t('product.verifyPassed') : t('product.notVerified')
  return { handleDelete, handleUpdateProduct, handleAddProduct, verifyStatusFilter }
}

function useProductRowActions(router: ReturnType<typeof useRouter>, list: ProductListController, actions: ProductStatusActions) {
  return {
    ...useProductRowStatusActions(actions),
    ...useProductRowNavigationActions(router, list, actions)
  }
}

function useProductOperations(router: ReturnType<typeof useRouter>, list: ProductListController) {
  const statusActions = useProductStatusActions()
  return {
    ...statusActions,
    ...useProductBatchActions(list, statusActions),
    ...useProductRowActions(router, list, statusActions)
  }
}

export const useProductManagement = () => {
  const router = useRouter()
  const route = useRoute()
  const disposed = ref(false)
  onBeforeUnmount(() => { disposed.value = true })
  const list = useProductListController(disposed)
  const filters = useProductFilterController(disposed, list.listQuery)
  const sku = useProductSkuController(disposed)
  const operations = useProductOperations(router, list)
  onMounted(() => {
    const brandId = Number(route.query.brandId)
    if (Number.isSafeInteger(brandId) && brandId > 0) list.listQuery.value.brandId = brandId
    void list.getList()
    void filters.getBrandList()
    void filters.getProductCateList()
  })
  return { ...list, ...filters, ...sku, ...operations }
}
