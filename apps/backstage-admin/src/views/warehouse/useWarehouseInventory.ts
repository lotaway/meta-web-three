import { ref, type Ref } from 'vue'
import { ElMessage } from 'element-plus'
import { getInventoryListAPI, type InventoryDTO } from '@/apis/warehouse'
import { DEFAULT_PAGE_SIZE } from '@/constants'
import { t } from '@/locales'

type Disposed = Ref<boolean>

function createInventoryState() {
  return {
    inventoryQuery: ref({ pageNum: 1, pageSize: DEFAULT_PAGE_SIZE, warehouseId: undefined as number | undefined, productName: '', skuCode: '' }),
    inventoryList: ref<InventoryDTO[]>([]),
    inventoryTotal: ref(0),
    inventoryLoading: ref(false)
  }
}

type InventoryState = ReturnType<typeof createInventoryState>

async function loadInventoryList(state: InventoryState, requestId: number, currentRequestId: () => number, disposed: Disposed) {
  if (disposed.value) return
  state.inventoryLoading.value = true
  try {
    const response = await getInventoryListAPI({ ...state.inventoryQuery.value })
    if (!disposed.value && requestId === currentRequestId()) {
      state.inventoryList.value = response.data.list
      state.inventoryTotal.value = response.data.total
    }
  } catch (error: unknown) {
    if (!disposed.value && requestId === currentRequestId()) {
      console.error('Failed to load inventory:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  } finally {
    if (!disposed.value && requestId === currentRequestId()) state.inventoryLoading.value = false
  }
}

function useInventoryLoader(state: InventoryState, disposed: Disposed) {
  let requestId = 0
  const getInventoryList = () => loadInventoryList(state, ++requestId, () => requestId, disposed)
  return { getInventoryList }
}

function createInventoryQueryActions(state: InventoryState, getInventoryList: () => Promise<void>) {
  const handleInventorySearch = () => {
    state.inventoryQuery.value.pageNum = 1
    return getInventoryList()
  }
  const handleInventoryReset = () => {
    state.inventoryQuery.value = { pageNum: 1, pageSize: DEFAULT_PAGE_SIZE, warehouseId: undefined, productName: '', skuCode: '' }
    return getInventoryList()
  }
  const handleInventorySizeChange = (value: number) => {
    state.inventoryQuery.value.pageSize = value
    return getInventoryList()
  }
  const handleInventoryCurrentChange = (value: number) => {
    state.inventoryQuery.value.pageNum = value
    return getInventoryList()
  }
  return { handleInventorySearch, handleInventoryReset, handleInventorySizeChange, handleInventoryCurrentChange }
}

export function useWarehouseInventory(disposed: Disposed) {
  const state = createInventoryState()
  const loader = useInventoryLoader(state, disposed)
  return { ...state, ...loader, ...createInventoryQueryActions(state, loader.getInventoryList) }
}
